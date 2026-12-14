"""Wan2.1-T2V-1.3B v7 calibration: perm + (log_s, phi) + V matrix (E方案).

Differences from v6:
  - (log_s, phi) reparametrization of ab (mathematically equivalent to
    Q*s*e^(iphi), K*(1/s)*e^(iphi), exactly attention-preserving) — decouples
    Q/K scale gradient from rotation gradient. Fixes v6 unstable ab training.
  - V matrix M (per-layer per-head [12,128,128] dense invertible) trained
    jointly with (log_s, phi). Provides 196k params/layer capacity to absorb
    diffusion-timestep-varying attention distribution.
  - Fixed cross-t held set for BOTH Phase 1 (perm search) and Phase 2 (train)
    eval. Eliminates metric drift bug that caused v6 held loss to increase
    26% during training.

Pipeline:
  Phase 1 (unchanged): cross-block greedy_insert perm search on fixed held.
  Phase 2 (new): joint train (log_s, phi, M) with online forward + fixed
    held eval + best-checkpoint tracking.
  Save {perm, log_s, phi, vmat_M} per layer.

Usage (4 GPU × 8/8/8/6 layers):
  bash run_wan_v7.sh
"""

import argparse
import gc
import glob
import importlib
import importlib.util
import json
import math
import os
import random
import sys
import time
import types
import warnings

import triton
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from safetensors import safe_open

warnings.filterwarnings("ignore")

from rope_qk_calib import (
    apply_pair_permutation,
    apply_ab_q,
    apply_ab_k,
    per_pair_stat,
    combine_stats,
    compute_pair_permutation,
    build_wan_freqs,
    wan_rope_apply,
    DenseInvertibleTransform,
)
from rope_qk_calib.pair_ops import to_pairs, from_pairs


# ===================================================================
# 1.3B constants
# ===================================================================
GRID = (20, 28, 52)
SEQ = GRID[0] * GRID[1] * GRID[2]     # 29120
NH, HD = 12, 128
PP = HD // 2                          # 64
GP = PP // (HD // 16)                 # 8
NG = PP // GP                         # 8
N_LAYERS = 30
SM = 1.0 / math.sqrt(HD)
DEV = "cuda"

# Inference schedule (fixed to Wan1.3B 480P default)
SHIFT = 8.0
SAMPLING_STEPS = 50


# ===================================================================
# (log_s, phi) transforms — mathematically identical to (a=s*cos, b=s*sin)
# with the existing apply_ab_k which divides by (a²+b²)=s².
# Q' = s * e^(i*phi) * Q,  K' = (1/s) * e^(i*phi) * K
# ===================================================================
def apply_sphi_q(q, log_s, phi):
    s = torch.exp(log_s)
    cosp = torch.cos(phi)
    sinp = torch.sin(phi)
    qp = to_pairs(q)
    q0, q1 = qp[..., 0], qp[..., 1]
    r0 = s * (cosp * q0 - sinp * q1)
    r1 = s * (sinp * q0 + cosp * q1)
    return from_pairs(torch.stack([r0, r1], dim=-1))


def apply_sphi_k(k, log_s, phi):
    s = torch.exp(log_s)
    cosp = torch.cos(phi)
    sinp = torch.sin(phi)
    kp = to_pairs(k)
    k0, k1 = kp[..., 0], kp[..., 1]
    r0 = (cosp * k0 - sinp * k1) / s
    r1 = (sinp * k0 + cosp * k1) / s
    return from_pairs(torch.stack([r0, r1], dim=-1))


# ===================================================================
# CLI
# ===================================================================
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--model-dir", type=str, required=True)
    p.add_argument("--wan-src", type=str, required=True)
    p.add_argument("--ctx-dir", type=str, default="/tmp/wan_ctx_480p")
    p.add_argument("--x0-dir", type=str, default="/tmp/wan_x0_480p")
    p.add_argument("--out-dir", type=str, default="/tmp/wan13_v7")
    p.add_argument("--layers-per-gpu", type=int, default=8)
    p.add_argument("--lr-ab", type=float, default=5e-3,
                   help="lr for (log_s, phi)")
    p.add_argument("--lr-v", type=float, default=1e-3,
                   help="lr for V matrix M")
    p.add_argument("--n-t-bins-train", type=int, default=15,
                   help="Number of t bins for training schedule sampling")
    p.add_argument("--n-eps", type=int, default=1)
    p.add_argument("--n-train-steps", type=int, default=400,
                   help="Total Phase 2 training steps per layer")
    p.add_argument("--eval-interval", type=int, default=20)
    p.add_argument("--n-search-rounds", type=int, default=15)
    p.add_argument("--n-search-iters", type=int, default=50)
    p.add_argument("--sub-q", type=int, default=1024)
    p.add_argument("--sub-k", type=int, default=1024)
    p.add_argument("--n-held-t", type=int, default=8,
                   help="Distinct t values in held set")
    p.add_argument("--n-held-per-t", type=int, default=5,
                   help="Prompts per held t")
    return p.parse_args()


# ===================================================================
# Kernel loader
# ===================================================================
def load_attn_kernel():
    fk_base = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "FastVideo/fastvideo-kernel/python/fastvideo_kernel")
    tk_base = os.path.join(fk_base, "triton_kernels")
    _fk = types.ModuleType("fastvideo_kernel"); _fk.__path__ = [fk_base]
    _tk = types.ModuleType("fastvideo_kernel.triton_kernels"); _tk.__path__ = [tk_base]
    sys.modules["fastvideo_kernel"] = _fk
    sys.modules["fastvideo_kernel.triton_kernels"] = _tk
    def _load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod
        spec.loader.exec_module(mod); return mod
    _load("fastvideo_kernel.triton_kernels.nvfp4_utils",
          os.path.join(tk_base, "nvfp4_utils.py"))
    quant_mod = _load("fastvideo_kernel.triton_kernels.quant_utils",
                      os.path.join(tk_base, "quant_utils.py"))
    attn_mod = _load("fastvideo_kernel.triton_kernels.attn_qat_train",
                     os.path.join(tk_base, "attn_qat_train.py"))
    return attn_mod.attention, quant_mod.fake_quantize_q


def triton_fp4_fake_quant(x, fq_q_kernel):
    assert x.is_contiguous() and x.dtype == torch.bfloat16
    fake_x = torch.empty_like(x)
    B, H, S, D = x.shape
    BLOCK_M = 32
    grid = (triton.cdiv(S, BLOCK_M), B * H, 1)
    fq_q_kernel[grid](
        x, fake_x,
        x.stride(0), x.stride(1), x.stride(2), x.stride(3),
        fake_x.stride(0), fake_x.stride(1), fake_x.stride(2), fake_x.stride(3),
        H, S, BLOCK_M=BLOCK_M, HEAD_DIM=D, use_global_sf=True,
    )
    return fake_x


# ===================================================================
# Core numerics
# ===================================================================
def normalized_mse(x, y, eps=1e-6):
    return ((x - y) ** 2).sum() / ((y ** 2).sum() + eps)


def compute_qkv(x_bf16, model, layer_idx):
    sa = model.blocks[layer_idx].self_attn
    b, s = x_bf16.shape[:2]
    q = sa.norm_q(sa.q(x_bf16)).view(b, s, NH, HD)
    k = sa.norm_k(sa.k(x_bf16)).view(b, s, NH, HD)
    v = sa.v(x_bf16).view(b, s, NH, HD)
    return q.float().contiguous(), k.float().contiguous(), v.float().contiguous()


@torch.no_grad()
def teacher_full(q, k, v, freqs):
    qr = wan_rope_apply(q, GRID, freqs).transpose(1, 2).to(torch.bfloat16).contiguous()
    kr = wan_rope_apply(k, GRID, freqs).transpose(1, 2).to(torch.bfloat16).contiguous()
    vh = v.transpose(1, 2).to(torch.bfloat16).contiguous()
    return F.scaled_dot_product_attention(qr, kr, vh, scale=SM).float()


def _xform_qk_sphi(q, k, log_s, phi, perm, grid, freqs):
    ls_bc = log_s.view(1, 1, NH, PP)
    ph_bc = phi.view(1, 1, NH, PP)
    qt = apply_sphi_q(apply_pair_permutation(q, perm), ls_bc, ph_bc)
    kt = apply_sphi_k(apply_pair_permutation(k, perm), ls_bc, ph_bc)
    qr = wan_rope_apply(qt, grid, freqs, perm).transpose(1, 2).to(torch.bfloat16)
    kr = wan_rope_apply(kt, grid, freqs, perm).transpose(1, 2).to(torch.bfloat16)
    return qr, kr


def student_full(q, k, v, log_s, phi, perm, vmat, freqs, attn_kernel):
    """Trainable forward: Q/K sphi-transformed + V @ M, output recovered by M^-1."""
    qr, kr = torch.utils.checkpoint.checkpoint(
        _xform_qk_sphi, q, k, log_s, phi, perm, GRID, freqs, use_reentrant=False)
    vh = v.transpose(1, 2)                                 # [B, N, S, D]
    if vmat is not None:
        vh = vmat.apply_v(vh)                              # [B, N, S, D]
    vh = vh.to(torch.bfloat16).contiguous()
    out = attn_kernel(qr.contiguous(), kr.contiguous(), vh,
                      False, SM, True, False, False, True)
    if vmat is not None:
        return vmat.apply_inv(out.float())
    return out.float()


@torch.no_grad()
def student_eval(q, k, v, log_s, phi, perm, vmat, freqs, attn_kernel):
    ls_bc = log_s.view(1, 1, NH, PP)
    ph_bc = phi.view(1, 1, NH, PP)
    qt = apply_sphi_q(apply_pair_permutation(q, perm), ls_bc, ph_bc)
    kt = apply_sphi_k(apply_pair_permutation(k, perm), ls_bc, ph_bc)
    qr = wan_rope_apply(qt, GRID, freqs, perm).transpose(1, 2).to(torch.bfloat16).contiguous()
    kr = wan_rope_apply(kt, GRID, freqs, perm).transpose(1, 2).to(torch.bfloat16).contiguous()
    vh = v.transpose(1, 2)
    if vmat is not None:
        vh = vmat.apply_v(vh)
    vh = vh.to(torch.bfloat16).contiguous()
    out = attn_kernel(qr, kr, vh, False, SM, True, False, False, True)
    if vmat is not None:
        return vmat.apply_inv(out.float())
    return out.float()


# ===================================================================
# Phase 1: greedy_insert with sub-matrix QK MSE (fixed held)
# ===================================================================
def _cross_group_indices(rng):
    """MXFP4 block-aware swap: pick pairs from different blocks."""
    gi, gj = int(rng.random() * NG), int(rng.random() * NG)
    if gi == gj: return None
    i = gi * GP + int(rng.random() * GP)
    j = gj * GP + int(rng.random() * GP)
    return i, j


@torch.no_grad()
def eval_sub_qk_mse(q, k, perm, freqs, fq_q_kernel, idx_q, idx_k):
    """Sub-matrix QK MSE (identity ab)."""
    id_ab = torch.zeros(NH, PP, 2, device=DEV)
    id_ab[..., 0] = 1.0
    ab_bc = id_ab.view(1, 1, NH, PP, 2)
    qt = apply_ab_q(apply_pair_permutation(q.float(), perm), ab_bc)
    kt = apply_ab_k(apply_pair_permutation(k.float(), perm), ab_bc)
    qr = wan_rope_apply(qt, GRID, freqs, perm).transpose(1, 2).to(torch.bfloat16).contiguous()
    kr = wan_rope_apply(kt, GRID, freqs, perm).transpose(1, 2).to(torch.bfloat16).contiguous()
    qr_sub = qr[:, :, idx_q, :].contiguous()
    kr_sub = kr[:, :, idx_k, :].contiguous()
    qr_fp4 = triton_fp4_fake_quant(qr_sub, fq_q_kernel)
    kr_fp4 = triton_fp4_fake_quant(kr_sub, fq_q_kernel)
    qk_float = torch.matmul(qr_sub.float(), kr_sub.float().transpose(-2, -1)) * SM
    qk_fp4 = torch.matmul(qr_fp4.float(), kr_fp4.float().transpose(-2, -1)) * SM
    return normalized_mse(qk_fp4, qk_float).item()


def avg_sub_qk_mse(perm, held_qk, freqs, fq_q_kernel, idx_q, idx_k):
    return sum(eval_sub_qk_mse(q, k, perm, freqs, fq_q_kernel, idx_q, idx_k)
               for q, k in held_qk) / len(held_qk)


def greedy_insert_perm(init_perm, held_qk, freqs, fq_q_kernel, idx_q, idx_k,
                        n_iters, rng):
    """Greedy-insert perm search on FIXED held set. Metric is same across iters."""
    cur = init_perm.clone()
    cur_loss = avg_sub_qk_mse(cur, held_qk, freqs, fq_q_kernel, idx_q, idx_k)
    best_loss = cur_loss
    best_perm = cur.clone()
    for _ in range(n_iters):
        idx = _cross_group_indices(rng)
        if idx is None: continue
        i, j = idx
        cur[i], cur[j] = cur[j].item(), cur[i].item()
        loss = avg_sub_qk_mse(cur, held_qk, freqs, fq_q_kernel, idx_q, idx_k)
        if loss < best_loss:
            best_loss, best_perm = loss, cur.clone()
        else:
            cur[i], cur[j] = cur[j].item(), cur[i].item()
    return best_perm, best_loss


# ===================================================================
# Model loading
# ===================================================================
def load_model(wan_src, model_dir):
    for nm, p_ in [("wan", wan_src), ("wan.modules", wan_src + "/modules"),
                   ("wan.utils", wan_src + "/utils")]:
        if nm not in sys.modules:
            m = types.ModuleType(nm); m.__path__=[p_]; sys.modules[nm]=m
    mod = importlib.import_module("wan.modules.model")
    def sdpa_attn(q, k, v, *a, **kw):
        dt = torch.bfloat16
        return F.scaled_dot_product_attention(
            q.transpose(1, 2).to(dt), k.transpose(1, 2).to(dt),
            v.transpose(1, 2).to(dt)).transpose(1, 2).to(q.dtype)
    mod.flash_attention = sdpa_attn
    cfg = dict(model_type='t2v', patch_size=(1,2,2), text_len=512, in_dim=16,
               dim=1536, ffn_dim=8960, freq_dim=256, text_dim=4096, out_dim=16,
               num_heads=12, num_layers=30, qk_norm=True, cross_attn_norm=True, eps=1e-6)
    old_dt = torch.get_default_dtype(); torch.set_default_dtype(torch.bfloat16)
    with torch.device("cuda"):
        model = mod.WanModel(**cfg)
    torch.set_default_dtype(old_dt); model.eval()
    pd = dict(model.named_parameters()); pd.update(dict(model.named_buffers()))
    shard = os.path.join(model_dir, "diffusion_pytorch_model.safetensors")
    with safe_open(shard, framework="pt", device="cuda") as f:
        for k_ in f.keys():
            if k_ in pd:
                with torch.no_grad(): pd[k_].copy_(f.get_tensor(k_))
    return model


def do_forward_at(pi, t_val, noise_seed, x0_d, ctx_d, model, caps, layers):
    sigma = t_val / 1000.0
    gen = torch.Generator().manual_seed(noise_seed)
    eps = torch.randn_like(x0_d[pi], generator=gen)
    x_t = ((1 - sigma) * x0_d[pi] + sigma * eps).float().to(DEV)
    caps.clear()
    with torch.autocast("cuda", dtype=torch.bfloat16), torch.no_grad():
        model([x_t], t=torch.tensor([t_val], device=DEV),
              context=[ctx_d[pi].to(DEV)], seq_len=SEQ)
    out = {l: caps[l] for l in layers if l in caps}
    caps.clear(); del x_t; torch.cuda.empty_cache()
    return out


# ===================================================================
# Main
# ===================================================================
def main():
    args = parse_args()
    rank = args.rank

    start = rank * args.layers_per_gpu
    end = min(start + args.layers_per_gpu, N_LAYERS)
    my_layers = list(range(start, end))
    if not my_layers:
        print(f"[gpu{rank}] no layers, exit"); return
    os.makedirs(args.out_dir, exist_ok=True)

    attn_kernel, fq_q_kernel = load_attn_kernel()
    freqs = build_wan_freqs(HD, 1024, device=DEV)

    print(f"[gpu{rank}] loading Wan1.3B (layers {my_layers}) ...", flush=True)
    model = load_model(args.wan_src, args.model_dir)
    print(f"[gpu{rank}] model: {torch.cuda.memory_allocated()/1e9:.1f} GB", flush=True)

    caps = {}
    def _mk(li):
        def h(m, a, kw):
            if li in my_layers:
                caps[li] = a[0].detach().half().cpu()
        return h
    for l in range(N_LAYERS):
        model.blocks[l].self_attn.register_forward_pre_hook(_mk(l), with_kwargs=True)

    # ---- Data ----
    meta = json.load(open(f"{args.ctx_dir}/meta.json"))
    n_tr = meta["n_train"]
    n_need = max(args.n_held_t * args.n_held_per_t,
                 args.n_train_steps) + 20
    n_need = min(n_need, n_tr)
    print(f"[gpu{rank}] data: {n_tr} train, using {n_need}", flush=True)
    x0_tr = {i: torch.load(f"{args.x0_dir}/train_{i}.pt") for i in range(n_need)}
    ctx_tr = {i: torch.load(f"{args.ctx_dir}/train_{i}.pt") for i in range(n_need)}

    torch.manual_seed(12345)
    idx_q = torch.randperm(SEQ)[:args.sub_q].sort().values.to(DEV)
    idx_k = torch.randperm(SEQ)[:args.sub_k].sort().values.to(DEV)

    # ---- Held (q,k,v,tgt) at fixed cross-t schedule ----
    from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
    _sched = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1,
                                         use_dynamic_shifting=False)
    _sched.set_timesteps(SAMPLING_STEPS, device='cpu', shift=SHIFT)
    all_ts = _sched.timesteps.tolist()
    hidx = [round(i * (len(all_ts) - 1) / (args.n_held_t - 1))
            for i in range(args.n_held_t)]
    held_ts = [all_ts[i] for i in hidx]

    print(f"[gpu{rank}] precompute held: {args.n_held_t}t × {args.n_held_per_t}p = "
          f"{args.n_held_t * args.n_held_per_t} samples", flush=True)
    held_data = {l: [] for l in my_layers}
    hi = 0
    for ti, t_val in enumerate(held_ts):
        for pj in range(args.n_held_per_t):
            pi = ti * args.n_held_per_t + pj
            cap = do_forward_at(pi, float(t_val), 6000 + hi,
                                x0_tr, ctx_tr, model, caps, my_layers)
            for l in my_layers:
                q, k, v = compute_qkv(cap[l].to(device=DEV, dtype=torch.bfloat16), model, l)
                tgt = teacher_full(q, k, v, freqs)
                # Only store ONE copy of each. Phase 1 (perm) uses indices [0,1]
                # (q,k); Phase 2 uses all 4.
                held_data[l].append((q.to(torch.float16).contiguous(),
                                     k.to(torch.float16).contiguous(),
                                     v.to(torch.float16).contiguous(),
                                     tgt.to(torch.float16).contiguous()))
                del q, k, v, tgt
            del cap
            gc.collect(); torch.cuda.empty_cache()
            hi += 1
    # Phase 1 uses only (q, k) — build view (no copy) from held_data
    held_qk = {l: [(e[0], e[1]) for e in held_data[l]] for l in my_layers}
    print(f"[gpu{rank}] held storage: {torch.cuda.memory_allocated()/1e9:.1f} GB",
          flush=True)

    t0 = time.time()

    # ==============================================================
    # Phase 1: perm search on fixed held (sub_qk_mse metric)
    # ==============================================================
    print(f"\n[gpu{rank}] Phase 1: perm greedy_insert ({args.n_search_rounds}r × "
          f"{args.n_search_iters}i = {args.n_search_rounds*args.n_search_iters} swaps/layer)",
          flush=True)
    perms = {}
    for l in my_layers:
        # Init from balanced perm using held[0]
        q0, k0 = held_qk[l][0]
        stat = combine_stats(per_pair_stat(q0.float()), per_pair_stat(k0.float()))
        init_perm = compute_pair_permutation(stat, "balanced").to(DEV)
        rng = random.Random(42 + rank * 100 + l)
        n_total_iters = args.n_search_rounds * args.n_search_iters
        best_perm, best_loss = greedy_insert_perm(
            init_perm, held_qk[l], freqs, fq_q_kernel, idx_q, idx_k,
            n_total_iters, rng)
        perms[l] = best_perm
        init_loss = avg_sub_qk_mse(init_perm, held_qk[l], freqs, fq_q_kernel,
                                    idx_q, idx_k)
        print(f"[gpu{rank}]   L{l:<2}  init={init_loss:.4e}  best={best_loss:.4e}  "
              f"({(best_loss/init_loss-1)*100:+.2f}%)  {time.time()-t0:.0f}s",
              flush=True)

    # Free held_qk (fp16 (q,k) only), keep held_data (fp16 q,k,v,tgt for Phase 2)
    del held_qk
    gc.collect(); torch.cuda.empty_cache()

    # ==============================================================
    # Phase 2: joint train (log_s, phi, V matrix) on fixed held
    # ==============================================================
    n_ev = len(held_data[my_layers[0]])
    id_ab_ls = torch.zeros(NH, PP, device=DEV)  # log_s=0
    id_ab_ph = torch.zeros(NH, PP, device=DEV)  # phi=0

    @torch.no_grad()
    def eval_held_loss(log_s_d, phi_d, vmat_d):
        losses = {l: 0.0 for l in my_layers}
        for hi_ in range(n_ev):
            for l in my_layers:
                q, k, v, tgt = held_data[l][hi_]
                q, k, v, tgt = q.float(), k.float(), v.float(), tgt.float()
                vm = vmat_d[l] if vmat_d else None
                so = student_eval(q, k, v, log_s_d[l], phi_d[l], perms[l], vm,
                                   freqs, attn_kernel)
                losses[l] += normalized_mse(so, tgt).item()
        return {l: v / n_ev for l, v in losses.items()}

    # Init phase 2 params
    log_s = {l: torch.zeros(NH, PP, device=DEV).requires_grad_(True) for l in my_layers}
    phi = {l: torch.zeros(NH, PP, device=DEV).requires_grad_(True) for l in my_layers}
    vmat = {l: DenseInvertibleTransform(NH, HD).to(DEV) for l in my_layers}

    opt_ab = {l: torch.optim.Adam([log_s[l], phi[l]], lr=args.lr_ab) for l in my_layers}
    opt_v = {l: torch.optim.Adam(vmat[l].parameters(), lr=args.lr_v) for l in my_layers}
    sched_ab_lr = {l: torch.optim.lr_scheduler.CosineAnnealingLR(opt_ab[l], T_max=args.n_train_steps)
                    for l in my_layers}
    sched_v_lr = {l: torch.optim.lr_scheduler.CosineAnnealingLR(opt_v[l], T_max=args.n_train_steps)
                   for l in my_layers}

    best_ls = {l: log_s[l].detach().clone() for l in my_layers}
    best_ph = {l: phi[l].detach().clone() for l in my_layers}
    best_vM = {l: vmat[l].M.detach().clone() for l in my_layers}
    best_held = {l: float("inf") for l in my_layers}

    # Baseline losses
    print(f"\n[gpu{rank}] Phase 2 init eval (identity params + perm):", flush=True)
    with torch.no_grad():
        # nocal: identity perm + identity ab + no V
        nocal_losses = {}
        id_perm = torch.arange(PP, device=DEV)
        for l in my_layers:
            losses = 0.0
            for hi_ in range(n_ev):
                q, k, v, tgt = held_data[l][hi_]
                q, k, v, tgt = q.float(), k.float(), v.float(), tgt.float()
                so = student_eval(q, k, v, id_ab_ls, id_ab_ph, id_perm, None,
                                   freqs, attn_kernel)
                losses += normalized_mse(so, tgt).item()
            nocal_losses[l] = losses / n_ev
        # after perm only (no V, identity sphi)
        perm_only_losses = eval_held_loss(
            {l: id_ab_ls for l in my_layers},
            {l: id_ab_ph for l in my_layers},
            None)
    for l in my_layers:
        init_h = eval_held_loss(log_s, phi, vmat)[l]     # log_s=0, phi=0, M=I
        best_held[l] = init_h
        print(f"[gpu{rank}]   L{l}: nocal={nocal_losses[l]:.4e}  "
              f"perm={perm_only_losses[l]:.4e} ({(perm_only_losses[l]/nocal_losses[l]-1)*100:+.1f}%)  "
              f"init(all)={init_h:.4e}", flush=True)

    print(f"\n[gpu{rank}] Phase 2 train {args.n_train_steps} steps  "
          f"lr_ab={args.lr_ab}  lr_v={args.lr_v}", flush=True)

    train_rng = random.Random(100 + rank)
    train_sum = {l: 0.0 for l in my_layers}
    for step in range(1, args.n_train_steps + 1):
        pi = train_rng.randrange(n_need)
        t_val = float(random.choice(all_ts))
        seed = 20000 + rank * 10000 + step

        cap = do_forward_at(pi, t_val, seed, x0_tr, ctx_tr, model, caps, my_layers)
        for l in my_layers:
            with torch.no_grad():
                q, k, v = compute_qkv(cap[l].to(device=DEV, dtype=torch.bfloat16), model, l)
                tgt = teacher_full(q, k, v, freqs)
            opt_ab[l].zero_grad()
            opt_v[l].zero_grad()
            so = student_full(q, k, v, log_s[l], phi[l], perms[l], vmat[l],
                              freqs, attn_kernel)
            out_loss = normalized_mse(so, tgt)
            reg = (1e-5 * (log_s[l].pow(2).mean() + phi[l].pow(2).mean())
                   + 1e-4 * vmat[l].reg_loss())
            (out_loss + reg).backward()
            opt_ab[l].step()
            opt_v[l].step()
            sched_ab_lr[l].step()
            sched_v_lr[l].step()
            train_sum[l] += out_loss.item()
            del q, k, v, tgt, so
            torch.cuda.empty_cache()
        del cap
        gc.collect(); torch.cuda.empty_cache()

        if step % args.eval_interval == 0 or step == args.n_train_steps:
            held = eval_held_loss(log_s, phi, vmat)
            for l in my_layers:
                if held[l] < best_held[l]:
                    best_held[l] = held[l]
                    best_ls[l] = log_s[l].detach().clone()
                    best_ph[l] = phi[l].detach().clone()
                    best_vM[l] = vmat[l].M.detach().clone()
            l0 = my_layers[0]
            print(f"[gpu{rank}]   step {step:>3}  L{l0} "
                  f"train={train_sum[l0]/step:.4e}  held={held[l0]:.4e}  "
                  f"best={best_held[l0]:.4e}  "
                  f"lr_ab={sched_ab_lr[l0].get_last_lr()[0]:.1e}  "
                  f"{time.time()-t0:.0f}s", flush=True)

    # ==============================================================
    # Final eval + save
    # ==============================================================
    # Use best-ckpt params for final eval
    for l in my_layers:
        log_s[l] = best_ls[l]
        phi[l] = best_ph[l]
        vmat[l].M.data = best_vM[l]

    print(f"\n[gpu{rank}] Final results:", flush=True)
    results = {}
    for l in my_layers:
        red_p2 = (best_held[l] / nocal_losses[l] - 1) * 100
        red_permonly = (perm_only_losses[l] / nocal_losses[l] - 1) * 100
        red_ab_extra = (best_held[l] / perm_only_losses[l] - 1) * 100
        results[l] = {"nocal": nocal_losses[l],
                      "perm_only": perm_only_losses[l],
                      "final": best_held[l],
                      "reduction_pct": red_p2,
                      "perm_gain_pct": red_permonly,
                      "ab_v_extra_pct": red_ab_extra}
        torch.save({"perm": perms[l].cpu(),
                    "log_s": best_ls[l].cpu(),
                    "phi": best_ph[l].cpu(),
                    "vmat_M": best_vM[l].cpu()},
                   f"{args.out_dir}/L{l}_params.pt")
        print(f"[gpu{rank}]   L{l:<2}  nocal={nocal_losses[l]:.4e}  "
              f"perm_only={perm_only_losses[l]:.4e} ({red_permonly:+.1f}%)  "
              f"final={best_held[l]:.4e} ({red_p2:+.1f}%)  "
              f"[ab_v extra {red_ab_extra:+.1f}%]", flush=True)

    json.dump({str(k): v for k, v in results.items()},
              open(f"{args.out_dir}/results_rank{rank}.json", "w"))
    print(f"\n[gpu{rank}] DONE total={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
