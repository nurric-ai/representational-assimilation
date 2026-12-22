# ==============================================================================
# RA-20: Multi-Teacher Knowledge-Space Triangulation (0 Student Backprop)
#
# Core Thesis:
#   4 completely different pretrained architectures (ResNet-20, VGG-11,
#   MobileNetV2, ShuffleNetV2) learn the SAME underlying world geometry up to
#   orthogonal rotations. Aligning all 4 into ONE canonical "Knowledge Space"
#   via Generalized Orthogonal Procrustes Analysis (0 backprop) and averaging
#   them cancels architecture-specific noise and triangulates a cleaner target
#   than any single teacher alone.
#
# Strict Controls (3 seeds, 4-fold OOF, 0 copied weights, 0 student backprop):
#   - Each of the 4 teachers individually (matched target rank D_K)
#   - 4-Teacher Procrustes Consensus (aligned average in Knowledge Space)
#   - 4-Teacher Unaligned Average (ablation: proves alignment is essential)
#   - Shuffled Consensus (permuted images)
#   - Direct Random-Feature Baseline (0 teachers)
# ==============================================================================
import os, gc, math, time, json, zipfile
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from pathlib import Path
from IPython.display import display, Image as IPyImage

os.environ["TOKENIZERS_PARALLELISM"] = "false"

try:
    from datasets import load_dataset
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "datasets"])
    from datasets import load_dataset

t0_global = time.time()
def log(msg):
    print(f"[{time.time() - t0_global:6.1f}s] {msg}", flush=True)

# ------------------------------------------------------------------------------
# 1. Config & Environment
# ------------------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path("/kaggle/working/RA20_run") if Path("/kaggle/working").exists() else Path("./RA20_run")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS        = [201, 202, 203]
N_CAL        = 2048
N_VAL        = 512
N_TEST       = 2000
N_FOLDS      = 4
GRID         = 8       # 8x8 spatial token grid (64 tokens/image)
D_SPATIAL    = 32      # canonical knowledge-space dim per spatial token
D_GLOBAL     = 64      # canonical knowledge-space dim for penultimate state
RF_DIM_S1    = 256     # Stage-1 random-feature width (per 8x8 patch)
RF_DIM_S2    = 384     # Stage-2 3x3-mixed random-feature width
RIDGE_ALPHAS = [1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]

TEACHER_SPECS = [
    ("ResNet20",     "cifar10_resnet20"),
    ("VGG11",        "cifar10_vgg11_bn"),
    ("MobileNetV2",  "cifar10_mobilenetv2_x1_0"),
    ("ShuffleNetV2", "cifar10_shufflenetv2_x1_0"),
]
CLASSES = ["plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]

log(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) | PyTorch {torch.__version__}")

# ------------------------------------------------------------------------------
# 2. Fast CIFAR-10 Load via Hugging Face CDN (Standard Teacher Normalization)
# ------------------------------------------------------------------------------
log("Loading CIFAR-10 via Hugging Face CDN (uoft-cs/cifar10)...")
ds = load_dataset("uoft-cs/cifar10")

CIFAR_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
CIFAR_STD  = torch.tensor([0.2023, 0.1994, 0.2010]).view(1, 3, 1, 1)

def load_split(split, n_items, seed):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(split), size=n_items, replace=False)
    imgs = np.stack([np.asarray(split[int(i)]["img"], dtype=np.uint8) for i in idx], axis=0)
    lbls = np.array([int(split[int(i)]["label"]) for i in idx], dtype=np.int64)
    x01  = torch.from_numpy(imgs).permute(0, 3, 1, 2).float().div_(255.0)
    x_norm = (x01 - CIFAR_MEAN) / CIFAR_STD
    return x_norm, x01, torch.from_numpy(lbls)

cal_x,  cal_x01,  cal_y  = load_split(ds["train"], N_CAL + N_VAL, seed=2001)
val_x,  val_x01,  val_y  = cal_x[N_CAL:], cal_x01[N_CAL:], cal_y[N_CAL:]
cal_x,  cal_x01,  cal_y  = cal_x[:N_CAL], cal_x01[:N_CAL], cal_y[:N_CAL]
test_x, test_x01, test_y = load_split(ds["test"], N_TEST, seed=2002)
del ds
gc.collect()
log(f"Splits ready: cal={N_CAL}, val={N_VAL}, test={N_TEST}")

# ------------------------------------------------------------------------------
# 3. Extract Spatial (8x8) & Penultimate Representations from 4 Distinct Teachers
# ------------------------------------------------------------------------------
def get_teacher_hooks(model, short_name):
    """Returns (spatial_module, last_linear_module) for each architecture family."""
    last_lin = [m for m in model.modules() if isinstance(m, nn.Linear)][-1]
    if short_name == "ResNet20":
        spatial_mod = model.layer3
    elif short_name == "VGG11":
        spatial_mod = model.features
    elif short_name == "MobileNetV2":
        spatial_mod = model.features
    elif short_name == "ShuffleNetV2":
        spatial_mod = model.stage4
    else:
        raise ValueError(short_name)
    return spatial_mod, last_lin

@torch.no_grad()
def extract_teacher_features(short_name, hub_name):
    model = torch.hub.load("chenyaofo/pytorch-cifar-models", hub_name, pretrained=True, trust_repo=True)
    model = model.to(DEVICE).eval()
    n_params = sum(p.numel() for p in model.parameters())

    spatial_mod, last_lin = get_teacher_hooks(model, short_name)
    buf = {}
    h1 = spatial_mod.register_forward_hook(lambda m, i, o: buf.__setitem__("sp", o))
    h2 = last_lin.register_forward_pre_hook(lambda m, i: buf.__setitem__("pen", i[0]))

    def run_split(x_all):
        sp_list, pen_list, logit_list = [], [], []
        for i in range(0, len(x_all), 128):
            xb = x_all[i:i+128].to(DEVICE)
            logits = model(xb)
            sp = buf["sp"].float()
            if sp.shape[-1] != GRID or sp.shape[-2] != GRID:
                sp = F.adaptive_avg_pool2d(sp, (GRID, GRID))
            # (B, C, 8, 8) -> (B, 64, C)
            sp_list.append(sp.flatten(2).transpose(1, 2).cpu())
            pen_list.append(buf["pen"].float().cpu())
            logit_list.append(logits.float().cpu())
        return torch.cat(sp_list, 0), torch.cat(pen_list, 0), torch.cat(logit_list, 0)

    cal_sp,  cal_pen,  cal_log  = run_split(cal_x)
    val_sp,  val_pen,  val_log  = run_split(val_x)
    test_sp, test_pen, test_log = run_split(test_x)

    acc = (test_log.argmax(dim=1) == test_y).float().mean().item() * 100.0
    h1.remove(); h2.remove()
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    log(f"  Teacher {short_name:<12} ({n_params:>9,} params) | Test Top-1 = {acc:.2f}% | sp={cal_sp.shape[-1]}d, pen={cal_pen.shape[-1]}d")
    return {
        "name": short_name, "params": n_params, "acc": acc,
        "cal_sp": cal_sp, "val_sp": val_sp, "test_sp": test_sp,
        "cal_pen": cal_pen, "val_pen": val_pen, "test_pen": test_pen,
        "cal_log": cal_log, "val_log": val_log, "test_log": test_log,
    }

log("Extracting representations from 4 distinct pretrained architectures...")
teachers = [extract_teacher_features(sn, hn) for sn, hn in TEACHER_SPECS]

# ------------------------------------------------------------------------------
# 4. Unwhitened PCA Projection + Generalized Orthogonal Procrustes (0 Backprop!)
# ------------------------------------------------------------------------------
def fit_unwhitened_pca(X_cal, X_val, X_test, k):
    # X_cal: (N, ..., C) -> flatten leading dims
    C = X_cal.shape[-1]
    flat = X_cal.reshape(-1, C).to(DEVICE, dtype=torch.float64)
    mu = flat.mean(dim=0, keepdim=True)
    Xc = flat - mu
    cov = (Xc.T @ Xc) / max(len(Xc) - 1, 1)
    _, evecs = torch.linalg.eigh(cov)
    proj = evecs[:, -k:].flip(1).float()
    mu_f = mu.float()

    def apply(T):
        Z = (T.to(DEVICE) - mu_f) @ proj
        return Z

    Z_cal = apply(X_cal)
    rms = Z_cal.pow(2).mean().sqrt().clamp(min=1e-5)
    return (Z_cal / rms).cpu(), (apply(X_val) / rms).cpu(), (apply(X_test) / rms).cpu()

def orthogonal_procrustes(A, B):
    """Exact closed-form Q = argmin ||A Q - B||_F s.t. Q^T Q = I (0 backprop)."""
    M = A.double().T @ B.double()
    U, _, Vt = torch.linalg.svd(M, full_matrices=False)
    return (U @ Vt).float()

def generalized_procrustes_consensus(Z_cal_list, Z_val_list, Z_test_list, n_iters=6):
    """
    Aligns M teacher spaces into ONE shared canonical Knowledge Space via GPA.
    Returns aligned per-teacher spaces, consensus average, and before/after pairwise R2.
    """
    M = len(Z_cal_list)
    D = Z_cal_list[0].shape[-1]
    cal_flat  = [z.reshape(-1, D).to(DEVICE) for z in Z_cal_list]
    val_flat  = [z.reshape(-1, D).to(DEVICE) for z in Z_val_list]
    test_flat = [z.reshape(-1, D).to(DEVICE) for z in Z_test_list]

    # Measure pairwise held-out cosine/R2 BEFORE alignment
    def pairwise_cos(mats):
        mat = np.zeros((M, M))
        for i in range(M):
            for j in range(M):
                mat[i, j] = F.cosine_similarity(mats[i], mats[j], dim=-1).mean().item()
        return mat

    sim_before = pairwise_cos(val_flat)

    # GPA loop (closed-form SVD, 0 backprop)
    consensus = cal_flat[0].clone()
    Qs = [torch.eye(D, device=DEVICE) for _ in range(M)]
    for _ in range(n_iters):
        aligned_sum = torch.zeros_like(consensus)
        for m in range(M):
            Q = orthogonal_procrustes(cal_flat[m], consensus)
            Qs[m] = Q
            aligned_sum += cal_flat[m] @ Q
        consensus = aligned_sum / M
        consensus = consensus / consensus.pow(2).mean().sqrt().clamp(min=1e-5)

    aligned_cal  = [(cal_flat[m]  @ Qs[m]).reshape(Z_cal_list[m].shape).cpu()  for m in range(M)]
    aligned_val  = [(val_flat[m]  @ Qs[m]).reshape(Z_val_list[m].shape).cpu()  for m in range(M)]
    aligned_test = [(test_flat[m] @ Qs[m]).reshape(Z_test_list[m].shape).cpu() for m in range(M)]

    sim_after = pairwise_cos([z.reshape(-1, D).to(DEVICE) for z in aligned_val])

    cons_cal  = sum(aligned_cal)  / M
    cons_val  = sum(aligned_val)  / M
    cons_test = sum(aligned_test) / M

    # Re-normalize consensus to unit RMS (exact same scale as individual teachers)
    rms = cons_cal.pow(2).mean().sqrt().clamp(min=1e-5)
    return (
        aligned_cal, aligned_val, aligned_test,
        cons_cal / rms, cons_val / rms, cons_test / rms,
        sim_before, sim_after
    )

log("Building Canonical Knowledge Space via Generalized Orthogonal Procrustes (0 backprop)...")
sp_cals, sp_vals, sp_tests = [], [], []
pen_cals, pen_vals, pen_tests = [], [], []

for td in teachers:
    zc, zv, zt = fit_unwhitened_pca(td["cal_sp"], td["val_sp"], td["test_sp"], D_SPATIAL)
    sp_cals.append(zc); sp_vals.append(zv); sp_tests.append(zt)
    pc, pv, pt = fit_unwhitened_pca(td["cal_pen"], td["val_pen"], td["test_pen"], D_GLOBAL)
    pen_cals.append(pc); pen_vals.append(pv); pen_tests.append(pt)

(_, _, _, cons_sp_cal, cons_sp_val, cons_sp_test, sp_sim_before, sp_sim_after) = (
    generalized_procrustes_consensus(sp_cals, sp_vals, sp_tests)
)
(_, _, _, cons_pen_cal, cons_pen_val, cons_pen_test, pen_sim_before, pen_sim_after) = (
    generalized_procrustes_consensus(pen_cals, pen_vals, pen_tests)
)

off_diag = ~np.eye(len(teachers), dtype=bool)
log(f"  Spatial (8x8) cross-teacher cosine:     BEFORE Procrustes = {sp_sim_before[off_diag].mean():.3f} -> AFTER = {sp_sim_after[off_diag].mean():.3f}")
log(f"  Penultimate   cross-teacher cosine:     BEFORE Procrustes = {pen_sim_before[off_diag].mean():.3f} -> AFTER = {pen_sim_after[off_diag].mean():.3f}")

# Unaligned average ablation (same 4 teachers, NO Procrustes rotation!)
unaligned_sp_cal  = sum(sp_cals)  / len(teachers)
unaligned_sp_val  = sum(sp_vals)  / len(teachers)
unaligned_pen_cal = sum(pen_cals) / len(teachers)
unaligned_pen_val = sum(pen_vals) / len(teachers)
unaligned_sp_cal  = unaligned_sp_cal  / unaligned_sp_cal.pow(2).mean().sqrt().clamp(min=1e-5)
unaligned_sp_val  = unaligned_sp_val  / unaligned_sp_val.pow(2).mean().sqrt().clamp(min=1e-5)
unaligned_pen_cal = unaligned_pen_cal / unaligned_pen_cal.pow(2).mean().sqrt().clamp(min=1e-5)
unaligned_pen_val = unaligned_pen_val / unaligned_pen_val.pow(2).mean().sqrt().clamp(min=1e-5)

# Ensemble teacher accuracy (reference ceiling)
ens_logits_test = sum(td["test_log"] for td in teachers) / len(teachers)
ens_acc = (ens_logits_test.argmax(dim=1) == test_y).float().mean().item() * 100.0
log(f"  4-Teacher Logit Ensemble Test Top-1 = {ens_acc:.2f}% (all teachers deleted after feature extraction)")

# ------------------------------------------------------------------------------
# 5. Spatial Patch-Mixer Student (0 Copied Weights, 0 Student Backprop!)
# ------------------------------------------------------------------------------
def extract_overlapping_8x8_patches(x):
    # x: (N, 3, 32, 32) -> unfold 6x6 patches with stride 4, padding 1 -> 8x8 = 64 patches of dim 108
    patches = F.unfold(x, kernel_size=6, padding=1, stride=4)  # (N, 108, 64)
    return patches.transpose(1, 2).contiguous()                # (N, 64, 108)

def mix_3x3_tokens(tokens):
    # tokens: (N, 64, D) -> (N, D, 8, 8) -> unfold 3x3 -> (N, 64, 9*D)
    N, _, D = tokens.shape
    grid = tokens.transpose(1, 2).reshape(N, D, GRID, GRID)
    unfolded = F.unfold(grid, kernel_size=3, padding=1, stride=1)  # (N, 9*D, 64)
    return unfolded.transpose(1, 2).contiguous()

def solve_ridge_gpu(X_tr, Y_tr, X_va, Y_va, alphas=RIDGE_ALPHAS):
    Xtr = X_tr.to(DEVICE, dtype=torch.float64)
    Ytr = Y_tr.to(DEVICE, dtype=torch.float64)
    Xva = X_va.to(DEVICE, dtype=torch.float64)
    Yva = Y_va.to(DEVICE, dtype=torch.float64)

    ones_tr = torch.ones(Xtr.shape[0], 1, device=DEVICE, dtype=torch.float64)
    ones_va = torch.ones(Xva.shape[0], 1, device=DEVICE, dtype=torch.float64)
    Xtr1 = torch.cat([Xtr, ones_tr], dim=1)
    Xva1 = torch.cat([Xva, ones_va], dim=1)

    XtX = Xtr1.T @ Xtr1
    XtY = Xtr1.T @ Ytr
    eye = torch.eye(XtX.shape[0], device=DEVICE, dtype=torch.float64)
    eye[-1, -1] = 0.0

    y_var = (Yva - Yva.mean(dim=0, keepdim=True)).pow(2).sum().item() + 1e-12
    best_r2, best_W = -1e9, None
    for a in alphas:
        W = torch.linalg.solve(XtX + a * eye, XtY)
        sse = (Yva - Xva1 @ W).pow(2).sum().item()
        r2 = 1.0 - sse / y_var
        if r2 > best_r2:
            best_r2, best_W = r2, W
    return best_W.float(), best_r2

def apply_linear(X, W):
    X_d = X.to(DEVICE, dtype=torch.float32)
    return (X_d @ W[:-1] + W[-1]).cpu()

def fit_classifier_head(Z_cal, y_cal, Z_val, y_val, Z_test, y_test):
    Y_cal_oh = F.one_hot(y_cal, num_classes=10).float()
    Y_val_oh = F.one_hot(y_val, num_classes=10).float()
    W_cls, _ = solve_ridge_gpu(Z_cal, Y_cal_oh, Z_val, Y_val_oh)
    preds = apply_linear(Z_test, W_cls).argmax(dim=1)
    acc = (preds == y_test).float().mean().item() * 100.0
    return acc, preds

def run_patch_mixer_student(seed, target_sp_cal, target_sp_val, target_pen_cal, target_pen_val, shuffle=False):
    """
    2-stage Spatial Patch-Mixer trained with 0 student backprop (exact 4-fold OOF).
    Stage 1: 6x6 overlapping patches -> RF(256) -> ridge -> 8x8 spatial target (32-d)
    Stage 2: 3x3 token mixing -> RF(384) -> spatial mean+std pool -> ridge -> global target (64-d)
    Head:    linear ridge on [Stage-1 pooled, Stage-2 predicted global] -> 10 CIFAR-10 classes
    """
    g = torch.Generator().manual_seed(seed)

    if shuffle:
        perm_c = torch.randperm(N_CAL, generator=g)
        perm_v = torch.randperm(N_VAL, generator=g)
        t_sp_c, t_sp_v = target_sp_cal[perm_c], target_sp_val[perm_v]
        t_pn_c, t_pn_v = target_pen_cal[perm_c], target_pen_val[perm_v]
    else:
        t_sp_c, t_sp_v = target_sp_cal, target_sp_val
        t_pn_c, t_pn_v = target_pen_cal, target_pen_val

    # Random frozen Stage-1 patch projection
    P_cal  = extract_overlapping_8x8_patches(cal_x)   # (N_CAL, 64, 108)
    P_val  = extract_overlapping_8x8_patches(val_x)
    P_test = extract_overlapping_8x8_patches(test_x)

    W1_rf = torch.randn(108, RF_DIM_S1, generator=g) / math.sqrt(108)
    b1_rf = torch.randn(RF_DIM_S1, generator=g) * 0.2

    def rf1(P):
        return F.gelu(P @ W1_rf + b1_rf)

    F1_cal, F1_val, F1_test = rf1(P_cal), rf1(P_val), rf1(P_test)

    # Exact image-level 4-fold OOF for Stage 1 so Stage 2 never overfits Stage-1 residuals
    oof_s1 = torch.zeros(N_CAL, GRID * GRID, D_SPATIAL)
    fold_size = N_CAL // N_FOLDS
    for f in range(N_FOLDS):
        va_idx = slice(f * fold_size, (f + 1) * fold_size)
        mask = torch.ones(N_CAL, dtype=torch.bool); mask[va_idx] = False
        W_f, _ = solve_ridge_gpu(
            F1_cal[mask].reshape(-1, RF_DIM_S1), t_sp_c[mask].reshape(-1, D_SPATIAL),
            F1_cal[va_idx].reshape(-1, RF_DIM_S1), t_sp_c[va_idx].reshape(-1, D_SPATIAL)
        )
        oof_s1[va_idx] = apply_linear(F1_cal[va_idx].reshape(-1, RF_DIM_S1), W_f).reshape(-1, GRID * GRID, D_SPATIAL)

    W_s1_full, r2_s1 = solve_ridge_gpu(
        F1_cal.reshape(-1, RF_DIM_S1), t_sp_c.reshape(-1, D_SPATIAL),
        F1_val.reshape(-1, RF_DIM_S1), t_sp_v.reshape(-1, D_SPATIAL)
    )
    val_s1  = apply_linear(F1_val.reshape(-1, RF_DIM_S1),  W_s1_full).reshape(-1, GRID * GRID, D_SPATIAL)
    test_s1 = apply_linear(F1_test.reshape(-1, RF_DIM_S1), W_s1_full).reshape(-1, GRID * GRID, D_SPATIAL)

    # Stage 2: 3x3 token mixer on Stage-1 spatial states -> global mean+max pool -> ridge to penultimate
    W2_rf = torch.randn(9 * D_SPATIAL, RF_DIM_S2, generator=g) / math.sqrt(9 * D_SPATIAL)
    b2_rf = torch.randn(RF_DIM_S2, generator=g) * 0.2

    def stage2_feat(S1):
        M = mix_3x3_tokens(S1)                        # (N, 64, 9*32)
        H = F.gelu(M @ W2_rf + b2_rf)                 # (N, 64, 384)
        return torch.cat([H.mean(dim=1), H.amax(dim=1)], dim=-1)  # (N, 768)

    F2_cal, F2_val, F2_test = stage2_feat(oof_s1), stage2_feat(val_s1), stage2_feat(test_s1)

    # Exact 4-fold OOF for Stage 2
    oof_s2 = torch.zeros(N_CAL, D_GLOBAL)
    for f in range(N_FOLDS):
        va_idx = slice(f * fold_size, (f + 1) * fold_size)
        mask = torch.ones(N_CAL, dtype=torch.bool); mask[va_idx] = False
        W_f, _ = solve_ridge_gpu(F2_cal[mask], t_pn_c[mask], F2_cal[va_idx], t_pn_c[va_idx])
        oof_s2[va_idx] = apply_linear(F2_cal[va_idx], W_f)

    W_s2_full, r2_s2 = solve_ridge_gpu(F2_cal, t_pn_c, F2_val, t_pn_v)
    val_s2  = apply_linear(F2_val,  W_s2_full)
    test_s2 = apply_linear(F2_test, W_s2_full)

    # Final classifier on [Stage-1 spatial pooled, Stage-2 predicted penultimate]
    Z_cal  = torch.cat([oof_s1.mean(1),  oof_s2],  dim=-1)
    Z_val  = torch.cat([val_s1.mean(1),  val_s2],  dim=-1)
    Z_test = torch.cat([test_s1.mean(1), test_s2], dim=-1)

    acc, preds = fit_classifier_head(Z_cal, cal_y, Z_val, val_y, Z_test, test_y)
    return acc, r2_s1, r2_s2, preds, test_s1

def run_rf_direct_baseline(seed):
    g = torch.Generator().manual_seed(seed)
    P_cal  = extract_overlapping_8x8_patches(cal_x)
    P_val  = extract_overlapping_8x8_patches(val_x)
    P_test = extract_overlapping_8x8_patches(test_x)
    W_rf = torch.randn(108, RF_DIM_S2, generator=g) / math.sqrt(108)
    b_rf = torch.randn(RF_DIM_S2, generator=g) * 0.2
    def pool(P):
        H = F.gelu(P @ W_rf + b_rf)
        return torch.cat([H.mean(dim=1), H.amax(dim=1)], dim=-1)
    acc, preds = fit_classifier_head(pool(P_cal), cal_y, pool(P_val), val_y, pool(P_test), test_y)
    return acc, preds

# ------------------------------------------------------------------------------
# 6. Run All 8 Arms Across 3 Seeds (0 Student Backprop!)
# ------------------------------------------------------------------------------
ARM_DEFS = [
    ("rf_direct_no_teacher",   None,              None,              None,               None,               False),
    ("shuffled_consensus",     cons_sp_cal,       cons_sp_val,       cons_pen_cal,       cons_pen_val,       True),
    ("unaligned_4teacher_avg", unaligned_sp_cal,  unaligned_sp_val,  unaligned_pen_cal,  unaligned_pen_val,  False),
    ("single_ResNet20",        sp_cals[0],        sp_vals[0],        pen_cals[0],        pen_vals[0],        False),
    ("single_VGG11",           sp_cals[1],        sp_vals[1],        pen_cals[1],        pen_vals[1],        False),
    ("single_MobileNetV2",     sp_cals[2],        sp_vals[2],        pen_cals[2],        pen_vals[2],        False),
    ("single_ShuffleNetV2",    sp_cals[3],        sp_vals[3],        pen_cals[3],        pen_vals[3],        False),
    ("ra20_4teacher_consensus",cons_sp_cal,       cons_sp_val,       cons_pen_cal,       cons_pen_val,       False),
]

summary = {}
vis_preds_cons, vis_s1_cons = None, None
vis_preds_rf = None

log(f"Running 8 arms x {len(SEEDS)} seeds (0 copied weights, 0 student backprop)...")
for arm_name, sp_c, sp_v, pn_c, pn_v, shuf in ARM_DEFS:
    accs, r2_1s, r2_2s = [], [], []
    for s in SEEDS:
        if arm_name == "rf_direct_no_teacher":
            acc, preds = run_rf_direct_baseline(s)
            r1, r2 = 0.0, 0.0
            if s == SEEDS[0]:
                vis_preds_rf = preds
        else:
            acc, r1, r2, preds, t_s1 = run_patch_mixer_student(s, sp_c, sp_v, pn_c, pn_v, shuffle=shuf)
            if arm_name == "ra20_4teacher_consensus" and s == SEEDS[0]:
                vis_preds_cons, vis_s1_cons = preds, t_s1
        accs.append(acc); r2_1s.append(r1); r2_2s.append(r2)

    summary[arm_name] = {
        "acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)),
        "r2_s1": float(np.mean(r2_1s)), "r2_s2": float(np.mean(r2_2s)),
        "per_seed": [round(a, 2) for a in accs],
    }
    log(f"  {arm_name:<25} | Acc = {np.mean(accs):5.2f} ± {np.std(accs):.2f}% | S1 R2={np.mean(r2_1s):.3f} | S2 R2={np.mean(r2_2s):.3f}")

# Compute exact gain vs best single teacher & unaligned average
best_single_name = max(
    ["single_ResNet20", "single_VGG11", "single_MobileNetV2", "single_ShuffleNetV2"],
    key=lambda k: summary[k]["acc_mean"]
)
gain_vs_best_single = summary["ra20_4teacher_consensus"]["acc_mean"] - summary[best_single_name]["acc_mean"]
gain_vs_unaligned   = summary["ra20_4teacher_consensus"]["acc_mean"] - summary["unaligned_4teacher_avg"]["acc_mean"]

# ------------------------------------------------------------------------------
# 7. Summary Report
# ------------------------------------------------------------------------------
print("\n" + "=" * 94)
print("RA-20 REPORT: MULTI-TEACHER KNOWLEDGE-SPACE TRIANGULATION (0 COPIED WEIGHTS | 0 BACKPROP)")
print("=" * 94)
print("Teachers: " + ", ".join(f"{t['name']} ({t['acc']:.1f}%)" for t in teachers) + f" | Ensemble: {ens_acc:.1f}%")
print(f"Cross-Teacher Cosine Alignment (Val): Spatial {sp_sim_before[off_diag].mean():.3f} -> {sp_sim_after[off_diag].mean():.3f} | "
      f"Penultimate {pen_sim_before[off_diag].mean():.3f} -> {pen_sim_after[off_diag].mean():.3f}")
print("-" * 94)
print(f"{'Student Arm (0 Backprop)':<26} | {'Test Top-1 (%)':>15} | {'Stage-1 R2':>10} | {'Stage-2 R2':>10} | {'3-Seed Accs'}")
print("-" * 94)
for arm_name, *_ in ARM_DEFS:
    s = summary[arm_name]
    print(f"{arm_name:<26} | {s['acc_mean']:6.2f} ± {s['acc_std']:4.2f}% | {s['r2_s1']:10.3f} | {s['r2_s2']:10.3f} | {s['per_seed']}")
print("-" * 94)
print(f"4-Teacher Consensus vs Best Single Teacher ({best_single_name}): {gain_vs_best_single:+.2f}%")
print(f"4-Teacher Consensus vs Unaligned 4-Teacher Avg:                  {gain_vs_unaligned:+.2f}%")
print("=" * 94)

# ------------------------------------------------------------------------------
# 8. Visual Diagnostic Plot (Alignment Heatmaps + Bar Chart + Spatial Energy Maps)
# ------------------------------------------------------------------------------
fig = plt.figure(figsize=(18, 13.5), dpi=130)
gs = fig.add_gridspec(3, 1, height_ratios=[1.15, 0.85, 0.55], hspace=0.35)

# Row 1: Before/After Procrustes Heatmaps + Accuracy Bar Chart
gs_top = gs[0].subgridspec(1, 3, width_ratios=[1.0, 1.0, 1.9], wspace=0.25)
t_names = [t["name"] for t in teachers]

for idx_h, (mat, ttl) in enumerate([(pen_sim_before, "Penultimate Cosine\nBEFORE Procrustes"),
                                    (pen_sim_after,  "Penultimate Cosine\nAFTER Procrustes (0 BP)")]):
    ax = fig.add_subplot(gs_top[0, idx_h])
    im = ax.imshow(mat, vmin=-0.2, vmax=1.0, cmap="viridis")
    ax.set_xticks(range(4)); ax.set_xticklabels(t_names, rotation=30, ha="right", fontsize=8.5)
    ax.set_yticks(range(4)); ax.set_yticklabels(t_names, fontsize=8.5)
    ax.set_title(ttl, fontsize=10, fontweight="bold")
    for r in range(4):
        for c in range(4):
            ax.text(c, r, f"{mat[r, c]:.2f}", ha="center", va="center",
                    color="white" if mat[r, c] < 0.6 else "black", fontsize=8.5, fontweight="bold")

ax_bar = fig.add_subplot(gs_top[0, 2])
arm_keys = [a[0] for a in ARM_DEFS]
labels = ["RF Direct\n(No Teacher)", "Shuffled\nConsensus", "Unaligned\n4-T Avg",
          "ResNet20\nOnly", "VGG11\nOnly", "MobileNet\nOnly", "ShuffleNet\nOnly", "4-Teacher\nConsensus"]
means = [summary[k]["acc_mean"] for k in arm_keys]
stds  = [summary[k]["acc_std"]  for k in arm_keys]
colors = ["#5c677d", "#e63946", "#f4a261", "#4895ef", "#4cc9f0", "#4361ee", "#3f37c9", "#06d6a0"]

bars = ax_bar.bar(labels, means, yerr=stds, capsize=3, color=colors, edgecolor="#222", linewidth=0.7)
for b, m in zip(bars, means):
    ax_bar.text(b.get_x() + b.get_width()/2, m + 1.2, f"{m:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
ax_bar.set_ylim(0, max(means) + 12)
ax_bar.set_ylabel("Held-Out CIFAR-10 Top-1 Acc (%)")
ax_bar.set_title("0-Backprop Student Accuracy: Single Teachers vs Procrustes 4-Teacher Consensus", fontsize=10.5, fontweight="bold")
ax_bar.grid(axis="y", alpha=0.25)

# Row 2 & 3: 8 Sample Test Images + Consensus vs Student 8x8 Spatial Energy Maps
N_SHOW = 8
gs_img = gs[1].subgridspec(1, N_SHOW, wspace=0.12)
gs_map = gs[2].subgridspec(1, N_SHOW, wspace=0.12)

for i in range(N_SHOW):
    gt = CLASSES[int(test_y[i])]
    p_rf = CLASSES[int(vis_preds_rf[i])]
    p_ra = CLASSES[int(vis_preds_cons[i])]
    ok = (p_ra == gt)

    ax_i = fig.add_subplot(gs_img[0, i])
    ax_i.imshow(test_x01[i].permute(1, 2, 0).numpy(), interpolation="nearest")
    ax_i.set_xticks([]); ax_i.set_yticks([])
    ax_i.set_title(f"GT: {gt}\nRF:{p_rf} | RA:{p_ra}", fontsize=8.5,
                   color=("#048a5b" if ok else "#c1121f"), fontweight="bold")

    # Side-by-side 8x8 energy: 4-Teacher Consensus (left) vs 0-BP Student (right)
    t_map = cons_sp_test[i].norm(dim=-1).reshape(GRID, GRID).numpy()
    s_map = vis_s1_cons[i].norm(dim=-1).reshape(GRID, GRID).numpy()
    t_map = (t_map - t_map.min()) / (t_map.max() - t_map.min() + 1e-6)
    s_map = (s_map - s_map.min()) / (s_map.max() - s_map.min() + 1e-6)
    sep = np.ones((GRID, 1)) * 0.5
    combo = np.concatenate([t_map, sep, s_map], axis=1)

    ax_m = fig.add_subplot(gs_map[0, i])
    ax_m.imshow(combo, cmap="viridis", interpolation="nearest")
    ax_m.set_xticks([]); ax_m.set_yticks([])
    ax_m.set_title("4-T Consensus | Student\n(8×8 norm)", fontsize=7.5)

fig.suptitle("RA-20: Multi-Teacher Triangulation in Canonical Knowledge Space (0 Copied Weights, 0 Student Backprop)",
             fontsize=13.5, fontweight="bold", y=0.992)
report_path = OUT_DIR / "ra20_report.png"
fig.savefig(report_path, bbox_inches="tight")
plt.close(fig)

with open(OUT_DIR / "ra20_metrics.json", "w") as f:
    json.dump({
        "teachers": [{"name": t["name"], "params": t["params"], "acc": round(t["acc"], 2)} for t in teachers],
        "ensemble_acc": round(ens_acc, 2),
        "spatial_cosine_before": float(sp_sim_before[off_diag].mean()),
        "spatial_cosine_after": float(sp_sim_after[off_diag].mean()),
        "penultimate_cosine_before": float(pen_sim_before[off_diag].mean()),
        "penultimate_cosine_after": float(pen_sim_after[off_diag].mean()),
        "summary": summary,
        "gain_vs_best_single": round(gain_vs_best_single, 2),
        "gain_vs_unaligned_avg": round(gain_vs_unaligned, 2),
    }, f, indent=2)

zip_path = OUT_DIR / "RA20-results.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    zf.write(report_path, arcname="ra20_report.png")
    zf.write(OUT_DIR / "ra20_metrics.json", arcname="ra20_metrics.json")

log(f"Saved report & ZIP to {zip_path}")
display(IPyImage(filename=str(report_path)))