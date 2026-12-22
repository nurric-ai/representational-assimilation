# ==============================================================================
# RA-19: Zero-Global-Backprop (O(1) Depth VRAM) Block-Local RA on Diffusion
#        + v-Prediction Sharpness Fix
# Teacher: google/ddpm-cifar10-32 (35.7M CNN U-Net, frozen)
# Student: TinyDiT-2x2 (2.79M Transformer, 0 convs, 0 copied weights, teacher-free)
#
# Core Test: Can we train a brand-new Transformer generative model ONE BLOCK AT
# A TIME (zero gradient ever crossing a block boundary -> O(1) depth VRAM and
# 1/L optimizer RAM) to match teacher spatial states, and still generate sharp
# 32x32 images via v-prediction?
# ==============================================================================
import os, gc, math, time, copy, json, zipfile
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from pathlib import Path
from IPython.display import display, Image as IPyImage

os.environ["TOKENIZERS_PARALLELISM"] = "false"

try:
    from diffusers import UNet2DModel, DDIMScheduler
    from datasets import load_dataset
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "diffusers", "datasets", "accelerate"])
    from diffusers import UNet2DModel, DDIMScheduler
    from datasets import load_dataset

t0_global = time.time()
def log(msg):
    print(f"[{time.time() - t0_global:6.1f}s] {msg}", flush=True)

# ------------------------------------------------------------------------------
# 1. Config & Environment
# ------------------------------------------------------------------------------
SEED = 1900
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path("/kaggle/working/RA19_run") if Path("/kaggle/working").exists() else Path("./RA19_run")
OUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE   = 32
PATCH_SIZE = 2
GRID       = IMG_SIZE // PATCH_SIZE          # 16
N_TOKENS   = GRID * GRID                     # 256
PATCH_DIM  = 3 * PATCH_SIZE * PATCH_SIZE     # 12

D_MODEL    = 192
D_PIX      = 96    # 0:64 patch+pos, 64:96 timestep sin-cos (kept intact across blocks)
D_RA       = 96    # 96:192 assimilated teacher state subspace
N_LAYERS   = 4
N_HEADS    = 3     # head_dim = 64
MLP_RATIO  = 4

N_TRAIN_POOL      = 12000
N_PCA_CAL         = 256
N_TEST_EVAL       = 256
BATCH_SIZE        = 32
LOCAL_BLOCK_STEPS = 450    # per block (4 x 450 = 1,800 single-block steps, 0 global BP)
LOCAL_HEAD_STEPS  = 600    # head-only steps (0 Transformer BP)
E2E_STEPS         = 1800   # full end-to-end backprop baseline (O(L) VRAM)
POLISH_STEPS      = 300    # light E2E polish on top of block-local RA (1/6th of E2E budget)
LR_LOCAL          = 1e-3
LR_E2E            = 5e-4
LR_POLISH         = 3e-4
EMA_DECAY         = 0.995
DDIM_STEPS        = 25

log(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) | PyTorch {torch.__version__}")

# ------------------------------------------------------------------------------
# 2. Fast CIFAR-10 Load via Hugging Face CDN
# ------------------------------------------------------------------------------
log("Loading CIFAR-10 via Hugging Face CDN (uoft-cs/cifar10)...")
ds = load_dataset("uoft-cs/cifar10")

def ds_to_tensor(split, n_items, seed_offset=0):
    rng = np.random.default_rng(SEED + seed_offset)
    idx = rng.choice(len(split), size=n_items, replace=False)
    imgs = np.stack([np.asarray(split[int(i)]["img"], dtype=np.uint8) for i in idx], axis=0)
    return torch.from_numpy(imgs).permute(0, 3, 1, 2).float().div_(127.5).sub_(1.0)

train_imgs = ds_to_tensor(ds["train"], N_TRAIN_POOL, seed_offset=1)
test_imgs  = ds_to_tensor(ds["test"],  N_TEST_EVAL,  seed_offset=2)
del ds
gc.collect()
log(f"Loaded train={tuple(train_imgs.shape)}, test={tuple(test_imgs.shape)}")

# ------------------------------------------------------------------------------
# 3. Frozen Pretrained Diffusion Teacher (google/ddpm-cifar10-32) + v-Prediction Math
# ------------------------------------------------------------------------------
log("Loading frozen pretrained diffusion teacher (google/ddpm-cifar10-32)...")
teacher = UNet2DModel.from_pretrained("google/ddpm-cifar10-32").to(DEVICE).eval()
for p in teacher.parameters():
    p.requires_grad_(False)
teacher_params = sum(p.numel() for p in teacher.parameters())
log(f"Teacher loaded: {teacher_params:,} params")

scheduler = DDIMScheduler.from_pretrained("google/ddpm-cifar10-32")
alphas_cumprod = scheduler.alphas_cumprod.to(DEVICE, dtype=torch.float32)

def q_sample_and_v(x0, t, noise):
    ab = alphas_cumprod[t].view(-1, 1, 1, 1)
    sqrt_ab = ab.sqrt()
    sqrt_1m = (1.0 - ab).sqrt()
    x_t = sqrt_ab * x0 + sqrt_1m * noise
    # v-prediction target: balances high-t layout AND low-t detail sharpening
    v_target = sqrt_ab * noise - sqrt_1m * x0
    return x_t, v_target

def v_to_x0_eps(x_t, t, v_pred):
    ab = alphas_cumprod[t].view(-1, 1, 1, 1)
    sqrt_ab = ab.sqrt()
    sqrt_1m = (1.0 - ab).sqrt()
    x0_hat  = (sqrt_ab * x_t - sqrt_1m * v_pred).clamp(-1.0, 1.0)
    eps_hat = sqrt_ab * v_pred + sqrt_1m * x_t
    return x0_hat, eps_hat

# Hook 4 U-Net stages at 16x16 spatial resolution
HOOK_SPECS = [
    ("down1", teacher.down_blocks[1]),
    ("mid",   teacher.mid_block),
    ("up1",   teacher.up_blocks[1]),
    ("up2",   teacher.up_blocks[2]),
]
_hook_buf = {}
_hook_handles = []

def _make_hook(name):
    def fn(mod, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        if h.shape[-1] != GRID or h.shape[-2] != GRID:
            h = F.interpolate(h.float(), size=(GRID, GRID), mode="bilinear", align_corners=False)
        else:
            h = h.float()
        _hook_buf[name] = h.flatten(2).transpose(1, 2).contiguous()  # (B, 256, C)
    return fn

for name, mod in HOOK_SPECS:
    _hook_handles.append(mod.register_forward_hook(_make_hook(name)))

@torch.no_grad()
def teacher_states_and_v(x_t, t):
    _hook_buf.clear()
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
        eps = teacher(x_t, t).sample.float()
    ab = alphas_cumprod[t].view(-1, 1, 1, 1)
    x0_hat = ((x_t.float() - (1.0 - ab).sqrt() * eps) / ab.sqrt().clamp(min=1e-4)).clamp(-1.0, 1.0)
    v_hat = ab.sqrt() * eps - (1.0 - ab).sqrt() * x0_hat
    states = [_hook_buf[name] for name, _ in HOOK_SPECS]
    return v_hat, states

# Fit unwhitened variance-preserving PCA bases (0 backprop)
log("Fitting unwhitened PCA bases for teacher spatial states (0 backprop)...")
rng_pca = torch.Generator().manual_seed(SEED + 10)
cal_imgs  = train_imgs[:N_PCA_CAL]
cal_t     = torch.randint(0, 1000, (N_PCA_CAL,), generator=rng_pca)
cal_noise = torch.randn(cal_imgs.shape, generator=rng_pca)

raw_cal = [[] for _ in range(N_LAYERS)]
with torch.no_grad():
    for i in range(0, N_PCA_CAL, 32):
        xt, _ = q_sample_and_v(cal_imgs[i:i+32].to(DEVICE), cal_t[i:i+32].to(DEVICE), cal_noise[i:i+32].to(DEVICE))
        _, st = teacher_states_and_v(xt, cal_t[i:i+32].to(DEVICE))
        for l in range(N_LAYERS):
            raw_cal[l].append(st[l].cpu())

pca_means, pca_projs, pca_rms = [], [], []
for l in range(N_LAYERS):
    S = torch.cat(raw_cal[l], 0).reshape(-1, raw_cal[l][0].shape[-1])
    sub = S[::4].to(DEVICE, dtype=torch.float64)
    mu = sub.mean(dim=0, keepdim=True)
    Xc = sub - mu
    cov = (Xc.T @ Xc) / max(len(Xc) - 1, 1)
    _, evecs = torch.linalg.eigh(cov)
    proj = evecs[:, -D_RA:].flip(1).float()
    mu_f = mu.float()
    Z = (sub.float() - mu_f) @ proj
    rms = Z.pow(2).mean().sqrt().clamp(min=1e-5)
    pca_means.append(mu_f.detach())
    pca_projs.append(proj.detach())
    pca_rms.append(rms.detach())

del raw_cal, cal_imgs, cal_t, cal_noise
gc.collect()

@torch.no_grad()
def get_teacher_canonical_states(x_t, t):
    v_hat, raw_st = teacher_states_and_v(x_t, t)
    proj_st = [((raw_st[l] - pca_means[l]) @ pca_projs[l]) / pca_rms[l] for l in range(N_LAYERS)]
    return v_hat, proj_st

# ------------------------------------------------------------------------------
# 4. Student Architecture: TinyDiT-2x2 (AdaLN-Zero, 0 Convs, 0 Copied Weights)
# ------------------------------------------------------------------------------
def patchify(x):
    B, C, H, W = x.shape
    p = PATCH_SIZE
    return x.reshape(B, C, H // p, p, W // p, p).permute(0, 2, 4, 1, 3, 5).reshape(B, N_TOKENS, PATCH_DIM)

def unpatchify(tokens):
    B = tokens.shape[0]
    p = PATCH_SIZE
    return tokens.reshape(B, GRID, GRID, 3, p, p).permute(0, 3, 1, 4, 2, 5).reshape(B, 3, IMG_SIZE, IMG_SIZE)

def get_2d_sincos_pos_embed(dim, grid_size):
    half = dim // 2
    omega = 1.0 / (10000.0 ** (torch.arange(half // 2, dtype=torch.float32) / (half // 2)))
    g = torch.arange(grid_size, dtype=torch.float32)
    gy, gx = torch.meshgrid(g, g, indexing="ij")
    oy = gy.reshape(-1, 1) * omega.unsqueeze(0)
    ox = gx.reshape(-1, 1) * omega.unsqueeze(0)
    return torch.cat([oy.sin(), oy.cos(), ox.sin(), ox.cos()], dim=1)

def timestep_sincos(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
    return torch.cat([args.cos(), args.sin()], dim=1)

class DiTBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv   = nn.Linear(dim, dim * 3)
        self.proj  = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        hidden = dim * mlp_ratio
        self.mlp_fc1 = nn.Linear(dim, hidden)
        self.mlp_act = nn.GELU(approximate="tanh")
        self.mlp_fc2 = nn.Linear(hidden, dim)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(self, x, c):
        sh_a, sc_a, g_a, sh_m, sc_m, g_m = self.adaLN_modulation(c).chunk(6, dim=-1)
        h = self.norm1(x) * (1.0 + sc_a.unsqueeze(1)) + sh_a.unsqueeze(1)
        B, N, D = h.shape
        qkv = self.qkv(h).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D)
        x = x + g_a.unsqueeze(1) * self.proj(attn)

        h = self.norm2(x) * (1.0 + sc_m.unsqueeze(1)) + sh_m.unsqueeze(1)
        x = x + g_m.unsqueeze(1) * self.mlp_fc2(self.mlp_act(self.mlp_fc1(h)))
        return x

class TinyDiT2x2(nn.Module):
    def __init__(self, dim=D_MODEL, d_pix=D_PIX, n_layers=N_LAYERS, n_heads=N_HEADS, mlp_ratio=MLP_RATIO):
        super().__init__()
        self.dim = dim
        self.d_pix = d_pix
        self.d_patch = 64
        self.d_t_in = d_pix - self.d_patch
        self.patch_proj = nn.Linear(PATCH_DIM, self.d_patch)
        self.register_buffer("pos_embed", get_2d_sincos_pos_embed(self.d_patch, GRID).unsqueeze(0))
        self.t_mlp = nn.Sequential(nn.Linear(64, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList([DiTBlock(dim, n_heads, mlp_ratio) for _ in range(n_layers)])
        self.norm_final = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.adaLN_final = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        nn.init.zeros_(self.adaLN_final[-1].weight)
        nn.init.zeros_(self.adaLN_final[-1].bias)
        self.final_head = nn.Linear(dim, PATCH_DIM)

    def encode_input(self, x_t, t):
        B = x_t.shape[0]
        p_feat = self.patch_proj(patchify(x_t)) + 0.25 * self.pos_embed
        t_raw  = timestep_sincos(t, self.d_t_in).unsqueeze(1).expand(B, N_TOKENS, -1)
        ra_pad = torch.zeros(B, N_TOKENS, self.dim - self.d_pix, device=x_t.device, dtype=p_feat.dtype)
        h = torch.cat([p_feat, t_raw, ra_pad], dim=-1)
        c = self.t_mlp(timestep_sincos(t, 64))
        return h, c

    def apply_head(self, h, c):
        sh_f, sc_f = self.adaLN_final(c).chunk(2, dim=-1)
        h_out = self.norm_final(h) * (1.0 + sc_f.unsqueeze(1)) + sh_f.unsqueeze(1)
        return unpatchify(self.final_head(h_out))

    def forward(self, x_t, t):
        h, c = self.encode_input(x_t, t)
        for blk in self.blocks:
            h = blk(h, c)
        return self.apply_head(h, c)

@torch.no_grad()
def update_ema(ema_m, src_m, decay=EMA_DECAY):
    for ep, sp in zip(ema_m.parameters(), src_m.parameters()):
        ep.data.mul_(decay).add_(sp.data, alpha=1.0 - decay)

# Fixed held-out test set for apples-to-apples evaluation
rng_ev = torch.Generator().manual_seed(SEED + 555)
eval_t     = torch.randint(0, 1000, (N_TEST_EVAL,), generator=rng_ev)
eval_noise = torch.randn(test_imgs.shape, generator=rng_ev)

@torch.no_grad()
def eval_test_v_and_x0_mse(model):
    model.eval()
    se_v, se_x0, cnt = 0.0, 0.0, 0
    for i in range(0, N_TEST_EVAL, 64):
        x0 = test_imgs[i:i+64].to(DEVICE)
        tb = eval_t[i:i+64].to(DEVICE)
        nb = eval_noise[i:i+64].to(DEVICE)
        xt, vt = q_sample_and_v(x0, tb, nb)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            vp = model(xt, tb).float()
        x0p, _ = v_to_x0_eps(xt, tb, vp)
        se_v  += F.mse_loss(vp, vt, reduction="sum").item()
        se_x0 += F.mse_loss(x0p, x0, reduction="sum").item()
        cnt   += x0.numel()
    return se_v / cnt, se_x0 / cnt

@torch.no_grad()
def eval_block_r2(model, block_idx, shuffled=False):
    model.eval()
    sse, sum_y, sum_y2, n_el = 0.0, 0.0, 0.0, 0
    for i in range(0, N_TEST_EVAL, 64):
        x0 = test_imgs[i:i+64].to(DEVICE)
        tb = eval_t[i:i+64].to(DEVICE)
        nb = eval_noise[i:i+64].to(DEVICE)
        xt, _ = q_sample_and_v(x0, tb, nb)
        _, t_states = get_teacher_canonical_states(xt, tb)
        target = t_states[block_idx]
        if shuffled:
            target = target.roll(shifts=1, dims=0)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            h, c = model.encode_input(xt, tb)
            for l in range(block_idx + 1):
                h = model.blocks[l](h, c)
            pred = h[:, :, D_PIX:].float()
        sse    += (target - pred).pow(2).sum().item()
        sum_y  += target.sum().item()
        sum_y2 += target.pow(2).sum().item()
        n_el   += target.numel()
    var = sum_y2 - (sum_y ** 2) / n_el
    return 1.0 - sse / max(var, 1e-12)

# ------------------------------------------------------------------------------
# 5. Block-Local RA Trainer (ZERO Global Backprop, O(1) Depth VRAM!)
# ------------------------------------------------------------------------------
def train_block_local_ra(base_model, shuffle_targets=False, label="local_ra"):
    """
    Trains ONLY 1 block at a time (strictly zero gradient across blocks).
    Tracks peak VRAM delta above baseline to verify O(1) depth memory.
    """
    model = copy.deepcopy(base_model).to(DEVICE)
    for p in model.parameters():
        p.requires_grad_(False)

    # Open AdaLN gates slightly for active local training
    for blk in model.blocks:
        blk.adaLN_modulation[-1].bias.data[2 * D_MODEL : 3 * D_MODEL] = 0.25  # gate_msa
        blk.adaLN_modulation[-1].bias.data[5 * D_MODEL : 6 * D_MODEL] = 0.50  # gate_mlp

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0

    t_start = time.time()
    rng = torch.Generator().manual_seed(SEED + (888 if shuffle_targets else 777))
    block_r2s = []

    # ---- Stage 0..3: Train ONE block at a time, then freeze & discard optimizer ----
    for l in range(N_LAYERS):
        active_params = list(model.blocks[l].parameters())
        if l == 0:
            active_params += list(model.patch_proj.parameters()) + list(model.t_mlp.parameters())
        for p in active_params:
            p.requires_grad_(True)

        opt = torch.optim.AdamW(active_params, lr=LR_LOCAL, weight_decay=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

        for step in range(1, LOCAL_BLOCK_STEPS + 1):
            # Cosine decay per block
            lr = LR_LOCAL * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / LOCAL_BLOCK_STEPS)))
            for pg in opt.param_groups:
                pg["lr"] = lr

            idx = torch.randint(0, N_TRAIN_POOL, (BATCH_SIZE,), generator=rng)
            x0 = train_imgs[idx].to(DEVICE)
            t  = torch.randint(0, 1000, (BATCH_SIZE,), generator=rng).to(DEVICE)
            noise = torch.randn(x0.shape, generator=rng).to(DEVICE)
            xt, _ = q_sample_and_v(x0, t, noise)

            with torch.no_grad():
                _, t_states = get_teacher_canonical_states(xt, t)
                target = t_states[l]
                if shuffle_targets:
                    perm = torch.randperm(BATCH_SIZE, device=DEVICE)
                    target = target[perm]

                # Frozen prefix forward pass (ZERO activation graph stored!)
                if l > 0:
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                        h_in, c_in = model.encode_input(xt, t)
                        for prev in range(l):
                            h_in = model.blocks[prev](h_in, c_in)
                    h_in = h_in.detach()
                    c_in = c_in.detach()

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                if l == 0:
                    h_in, c_in = model.encode_input(xt, t)
                h_out = model.blocks[l](h_in, c_in)
                # Match teacher state in 96:192 AND preserve pixel+t residual stream in 0:96
                loss_ra  = F.mse_loss(h_out[:, :, D_PIX:], target)
                loss_pix = F.mse_loss(h_out[:, :, :D_PIX], h_in[:, :, :D_PIX].detach())
                loss = loss_ra + 0.25 * loss_pix

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(active_params, 1.0)
            scaler.step(opt)
            scaler.update()

        # Freeze block & destroy optimizer immediately (frees optimizer RAM!)
        for p in active_params:
            p.requires_grad_(False)
        del opt, scaler

        r2 = eval_block_r2(model, l, shuffled=shuffle_targets)
        block_r2s.append(round(r2, 3))
        log(f"  [{label}] Block {l}/{N_LAYERS-1} done ({LOCAL_BLOCK_STEPS} local steps, 0 global BP) | held-out R2 = {r2:.3f}")

    # ---- Final Stage: Train ONLY output head (0 Transformer backprop!) ----
    head_params = list(model.adaLN_final.parameters()) + list(model.final_head.parameters())
    for p in head_params:
        p.requires_grad_(True)
    opt_h = torch.optim.AdamW(head_params, lr=LR_LOCAL, weight_decay=1e-4)
    scaler_h = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    for step in range(1, LOCAL_HEAD_STEPS + 1):
        lr = LR_LOCAL * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / LOCAL_HEAD_STEPS)))
        for pg in opt_h.param_groups:
            pg["lr"] = lr

        idx = torch.randint(0, N_TRAIN_POOL, (BATCH_SIZE,), generator=rng)
        x0 = train_imgs[idx].to(DEVICE)
        t  = torch.randint(0, 1000, (BATCH_SIZE,), generator=rng).to(DEVICE)
        noise = torch.randn(x0.shape, generator=rng).to(DEVICE)
        xt, v_target = q_sample_and_v(x0, t, noise)

        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                h, c = model.encode_input(xt, t)
                for blk in model.blocks:
                    h = blk(h, c)
            h, c = h.detach(), c.detach()

        opt_h.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            v_pred = model.apply_head(h, c)
            loss = F.mse_loss(v_pred, v_target)
        scaler_h.scale(loss).backward()
        scaler_h.unscale_(opt_h)
        torch.nn.utils.clip_grad_norm_(head_params, 1.0)
        scaler_h.step(opt_h)
        scaler_h.update()

    for p in head_params:
        p.requires_grad_(False)
    del opt_h, scaler_h

    peak_delta_mb = ((torch.cuda.max_memory_allocated() - base_mem) / 1e6) if torch.cuda.is_available() else 0.0
    elapsed = time.time() - t_start
    v_mse, x0_mse = eval_test_v_and_x0_mse(model)
    log(f"  [{label}] Complete in {elapsed:.1f}s | Test v-MSE={v_mse:.5f} | x0-MSE={x0_mse:.5f} | Active VRAM delta={peak_delta_mb:.1f} MB")
    return model, block_r2s, elapsed, peak_delta_mb

# ------------------------------------------------------------------------------
# 6. Full End-to-End Backprop Trainer (O(L) Depth VRAM Baseline & Light Polish)
# ------------------------------------------------------------------------------
def train_e2e_backprop(init_model, n_steps, lr_max, label="e2e"):
    model = copy.deepcopy(init_model).to(DEVICE)
    for p in model.parameters():
        p.requires_grad_(True)
    ema_m = copy.deepcopy(model).eval()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0

    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, weight_decay=1e-4, betas=(0.9, 0.99))
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))
    rng = torch.Generator().manual_seed(SEED + 3030)
    t_start = time.time()

    for step in range(1, n_steps + 1):
        if step <= 50:
            lr = lr_max * (step / 50.0)
        else:
            prog = (step - 50) / max(n_steps - 50, 1)
            lr = (lr_max * 0.1) + 0.5 * (lr_max * 0.9) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        idx = torch.randint(0, N_TRAIN_POOL, (BATCH_SIZE,), generator=rng)
        x0 = train_imgs[idx].to(DEVICE)
        t  = torch.randint(0, 1000, (BATCH_SIZE,), generator=rng).to(DEVICE)
        noise = torch.randn(x0.shape, generator=rng).to(DEVICE)
        xt, v_target = q_sample_and_v(x0, t, noise)

        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            v_pred = model(xt, t)
            loss = F.mse_loss(v_pred, v_target)

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        if step < 80:
            ema_m.load_state_dict(model.state_dict())
        else:
            update_ema(ema_m, model, EMA_DECAY)

        if step % 600 == 0 or step == n_steps:
            vm, xm = eval_test_v_and_x0_mse(ema_m)
            log(f"  [{label}] Step {step:4d}/{n_steps} | Test v-MSE={vm:.5f} | x0-MSE={xm:.5f}")

    peak_delta_mb = ((torch.cuda.max_memory_allocated() - base_mem) / 1e6) if torch.cuda.is_available() else 0.0
    elapsed = time.time() - t_start
    del opt, scaler, model
    gc.collect()
    log(f"  [{label}] Complete in {elapsed:.1f}s | Active VRAM delta={peak_delta_mb:.1f} MB")
    return ema_m, elapsed, peak_delta_mb

# ------------------------------------------------------------------------------
# 7. Run All 4 Arms
# ------------------------------------------------------------------------------
torch.manual_seed(SEED + 77)
base_dit = TinyDiT2x2()
student_params = sum(p.numel() for p in base_dit.parameters())
log(f"Student TinyDiT-2x2: {student_params:,} params (0 convs, 0 copied teacher weights)")

log("--- Arm 1: Full End-to-End Backprop Baseline (1,800 steps, O(L) depth VRAM) ---")
m_e2e, t_e2e, mem_e2e = train_e2e_backprop(base_dit, E2E_STEPS, LR_E2E, label="e2e_backprop_random")

log("--- Arm 2: Block-Local RA Shuffled Control (0 Global Backprop, O(1) depth VRAM) ---")
m_shuf, r2_shuf, t_shuf, mem_shuf = train_block_local_ra(base_dit, shuffle_targets=True, label="local_ra_shuffled")

log("--- Arm 3: Block-Local RA True (0 Global Backprop, O(1) depth VRAM) ---")
m_local, r2_local, t_local, mem_local = train_block_local_ra(base_dit, shuffle_targets=False, label="local_ra_zero_global_bp")

log("--- Arm 4: Block-Local RA + 300-Step Light Polish (1/6th E2E budget) ---")
m_polish, t_polish, mem_polish = train_e2e_backprop(m_local, POLISH_STEPS, LR_POLISH, label="local_ra_plus_polish")

del base_dit
gc.collect()

# ------------------------------------------------------------------------------
# 8. Teacher Reference Rollout -> DELETE Teacher -> Teacher-Free Student Rollouts
# ------------------------------------------------------------------------------
N_GEN = 16
GEN_SEEDS = [19100 + i for i in range(N_GEN)]
z_test = torch.stack([
    torch.randn(3, IMG_SIZE, IMG_SIZE, generator=torch.Generator().manual_seed(s))
    for s in GEN_SEEDS
], dim=0).to(DEVICE)

scheduler.set_timesteps(DDIM_STEPS, device=DEVICE)
ddim_ts = scheduler.timesteps

@torch.no_grad()
def ddim_sample_teacher(z_init):
    x = z_init.clone()
    for i, t_val in enumerate(ddim_ts):
        tb = torch.full((x.shape[0],), int(t_val), device=DEVICE, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            eps = teacher(x, tb).sample.float()
        ab = alphas_cumprod[int(t_val)]
        x0_hat = ((x - (1.0 - ab).sqrt() * eps) / ab.sqrt().clamp(min=1e-4)).clamp(-1.0, 1.0)
        if i + 1 < len(ddim_ts):
            ab_prev = alphas_cumprod[int(ddim_ts[i + 1])]
            eps_eff = (x - ab.sqrt() * x0_hat) / (1.0 - ab).sqrt().clamp(min=1e-4)
            x = ab_prev.sqrt() * x0_hat + (1.0 - ab_prev).sqrt() * eps_eff
        else:
            x = x0_hat
    return x.clamp(-1.0, 1.0).cpu()

@torch.no_grad()
def ddim_sample_student_v(model, z_init):
    model.eval()
    x = z_init.clone()
    for i, t_val in enumerate(ddim_ts):
        tb = torch.full((x.shape[0],), int(t_val), device=DEVICE, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            v_pred = model(x, tb).float()
        x0_hat, eps_hat = v_to_x0_eps(x, tb, v_pred)
        if i + 1 < len(ddim_ts):
            ab_prev = alphas_cumprod[int(ddim_ts[i + 1])]
            x = ab_prev.sqrt() * x0_hat + (1.0 - ab_prev).sqrt() * eps_hat
        else:
            x = x0_hat
    return x.clamp(-1.0, 1.0).cpu()

log(f"Generating {N_GEN} teacher reference images ({DDIM_STEPS} DDIM steps)...")
teacher_gen = ddim_sample_teacher(z_test)

# DELETE teacher completely before student generation
for h in _hook_handles:
    h.remove()
del teacher, pca_means, pca_projs, pca_rms
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
log("Teacher deleted from VRAM. Running teacher-free student rollouts + disk reload check...")

ARMS = [
    ("e2e_backprop_random",     m_e2e,    t_e2e,               mem_e2e,    "Full E2E (O(L) VRAM)"),
    ("local_ra_shuffled",       m_shuf,   t_shuf,              mem_shuf,   "0 Global BP (O(1) VRAM)"),
    ("local_ra_zero_global_bp", m_local,  t_local,             mem_local,  "0 Global BP (O(1) VRAM)"),
    ("local_ra_plus_polish",    m_polish, t_local + t_polish,  mem_polish, "0 Global BP + 300 Polish"),
]

results = {}
student_gens = {}
max_reload_diff = 0.0
t01 = (teacher_gen + 1.0) * 0.5

for name, mdl, elapsed, mem_mb, mode in ARMS:
    ckpt_path = OUT_DIR / f"ckpt_{name}.pt"
    torch.save(mdl.state_dict(), ckpt_path)

    gen_live = ddim_sample_student_v(mdl, z_test)
    reloaded = TinyDiT2x2().to(DEVICE).eval()
    reloaded.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
    gen_reload = ddim_sample_student_v(reloaded, z_test)

    diff = float((gen_live - gen_reload).abs().max().item())
    max_reload_diff = max(max_reload_diff, diff)
    assert diff < 1e-4, f"Reload mismatch on {name}: {diff}"

    v_mse, x0_mse = eval_test_v_and_x0_mse(reloaded)
    rollout_mse = float(F.mse_loss((gen_reload + 1.0) * 0.5, t01).item())
    student_gens[name] = gen_reload
    results[name] = {
        "mode": mode, "time_s": round(elapsed, 1), "vram_delta_mb": round(mem_mb, 1),
        "test_v_mse": round(v_mse, 5), "test_x0_mse": round(x0_mse, 5),
        "rollout_rgb_mse": round(rollout_mse, 6),
    }
    del reloaded

# ------------------------------------------------------------------------------
# 9. Summary Table
# ------------------------------------------------------------------------------
print("\n" + "=" * 104)
print("RA-19 REPORT: ZERO-GLOBAL-BACKPROP (O(1) DEPTH VRAM) BLOCK-LOCAL RA + v-PREDICTION (TEACHER-FREE)")
print("=" * 104)
print(f"Teacher: google/ddpm-cifar10-32 ({teacher_params:,} CNN) -> Student: TinyDiT-2x2 ({student_params:,} Transformer)")
print(f"Copied teacher weights: 0 | Pretrained tensors at inference: 0 | Max reload diff: {max_reload_diff:.2e}")
print(f"Block-Local Held-Out R2 -> Shuffled: {r2_shuf} | True RA-19: {r2_local}")
print("-" * 104)
print(f"{'Arm':<25} | {'Training Mode':<24} | {'Time':>6} | {'VRAM Δ':>8} | {'v-MSE':>8} | {'x0-MSE':>8} | {'Rollout MSE':>11}")
print("-" * 104)
for name, _, _, _, _ in ARMS:
    r = results[name]
    print(
        f"{name:<25} | {r['mode']:<24} | {r['time_s']:5.1f}s | {r['vram_delta_mb']:6.1f}MB | "
        f"{r['test_v_mse']:8.5f} | {r['test_x0_mse']:8.5f} | {r['rollout_rgb_mse']:11.6f}"
    )
print("=" * 104)

# ------------------------------------------------------------------------------
# 10. Visual Diagnostic Report (Metrics + 6-Seed x 5-Column Image Grid)
# ------------------------------------------------------------------------------
fig = plt.figure(figsize=(17, 16), dpi=130)
gs = fig.add_gridspec(2, 1, height_ratios=[0.95, 2.35], hspace=0.24)
gs_top = gs[0].subgridspec(1, 2, wspace=0.22)

# Top-Left: Per-Block State R2 (Block-Local True vs Shuffled vs RA-18 Ridge)
ax1 = fig.add_subplot(gs_top[0, 0])
x_b = np.arange(N_LAYERS)
w = 0.28
ax1.bar(x_b - w, r2_shuf, width=w, color="#e63946", label="Local RA Shuffled (0 Global BP)")
ax1.bar(x_b,     [0.221, 0.543, 0.405, 0.396], width=w, color="#8d99ae", alpha=0.8, label="RA-18 Linear Ridge Ref (Frozen QKV)")
ax1.bar(x_b + w, r2_local, width=w, color="#06d6a0", label="RA-19 Block-Local True (0 Global BP)")
ax1.set_xticks(x_b); ax1.set_xticklabels([f"Block {i}\n({HOOK_SPECS[i][0]})" for i in range(N_LAYERS)])
ax1.set_ylabel("Held-Out Spatial State R²")
ax1.set_title("Per-Block Teacher State Assimilation R² (0 Global Backprop)", fontweight="bold")
ax1.set_ylim(-0.05, 1.0)
ax1.grid(axis="y", alpha=0.25)
ax1.legend(fontsize=8.5)

# Top-Right: Rollout RGB MSE & Active VRAM Delta
ax2 = fig.add_subplot(gs_top[0, 1])
names_short = ["E2E Backprop\n(1800 steps)", "Local Shuffled\n(0 Global BP)", "Local RA True\n(0 Global BP)", "Local RA +\n300 Polish"]
roll_vals = [results[n]["rollout_rgb_mse"] for n, *_ in ARMS]
cols_bar  = ["#5c677d", "#e63946", "#f4a261", "#06d6a0"]
bars = ax2.bar(names_short, roll_vals, color=cols_bar, width=0.55)
for bar, (n, *_) in zip(bars, ARMS):
    v = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2, v + 0.0004, f"{v:.4f}\n({results[n]['vram_delta_mb']:.0f}MB)",
             ha="center", va="bottom", fontsize=8.5, fontweight="bold")
ax2.set_ylabel("Free-Running Rollout RGB MSE (Lower is Better)")
ax2.set_title("Teacher-Free Rollout Quality & Active VRAM Delta", fontweight="bold")
ax2.set_ylim(0, max(roll_vals) * 1.25)
ax2.grid(axis="y", alpha=0.25)

# Bottom: 6 unseen seeds x 5 columns
N_SHOW = 6
grid_cols = [
    ("Teacher\n(35.7M U-Net)", teacher_gen),
    (f"E2E Backprop\n(1800 steps)\nMSE {results['e2e_backprop_random']['rollout_rgb_mse']:.4f}", student_gens["e2e_backprop_random"]),
    (f"Local Shuffled\n(0 Global BP)\nMSE {results['local_ra_shuffled']['rollout_rgb_mse']:.4f}", student_gens["local_ra_shuffled"]),
    (f"Local RA True\n(0 Global BP)\nMSE {results['local_ra_zero_global_bp']['rollout_rgb_mse']:.4f}", student_gens["local_ra_zero_global_bp"]),
    (f"Local RA + Polish\n(+300 E2E steps)\nMSE {results['local_ra_plus_polish']['rollout_rgb_mse']:.4f}", student_gens["local_ra_plus_polish"]),
]
gs_grid = gs[1].subgridspec(N_SHOW, len(grid_cols), wspace=0.06, hspace=0.08)

for r in range(N_SHOW):
    for c_idx, (title, imgs) in enumerate(grid_cols):
        ax = fig.add_subplot(gs_grid[r, c_idx])
        im = ((imgs[r].permute(1, 2, 0).numpy() + 1.0) * 0.5).clip(0.0, 1.0)
        ax.imshow(im, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        if r == 0:
            ax.set_title(title, fontsize=9.5, fontweight="bold", pad=6)
        if c_idx == 0:
            ax.set_ylabel(f"seed\n{GEN_SEEDS[r]}", fontsize=8.5, rotation=0, labelpad=26, va="center")

fig.suptitle("RA-19: Zero-Global-Backprop Block-Local RA (O(1) Depth VRAM) + v-Prediction", fontsize=14, fontweight="bold", y=0.992)
report_path = OUT_DIR / "ra19_report.png"
fig.savefig(report_path, bbox_inches="tight")
plt.close(fig)

with open(OUT_DIR / "ra19_metrics.json", "w") as f:
    json.dump({"results": results, "r2_local": r2_local, "r2_shuf": r2_shuf, "max_reload_diff": max_reload_diff}, f, indent=2)

zip_path = OUT_DIR / "RA19-results.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    zf.write(report_path, arcname="ra19_report.png")
    zf.write(OUT_DIR / "ra19_metrics.json", arcname="ra19_metrics.json")

log(f"Saved report & ZIP to {zip_path}")
display(IPyImage(filename=str(report_path)))
