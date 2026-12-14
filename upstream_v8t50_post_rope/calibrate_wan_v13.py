"""v13: RoPE-fusable scale + rotation + V matrix calibration (zero overhead).

Novel design: post-norm (log_s, phi) are mathematically fusable directly into
per-head RoPE freqs table:
    new_freqs_Q[h, pos, pair] = exp(log_s[h, pair]) * exp(i*phi[h, pair]) * freqs[pos, pair]
    new_freqs_K[h, pos, pair] = exp(-log_s[h, pair]) * exp(i*phi[h, pair]) * freqs[pos, pair]

Because RoPE is per-pair complex multiplication, our per-pair (s, phi) folds
into it without any extra FLOPs at inference time (just uses a per-head freqs
table instead of shared across heads).

Attention preservation:
    Q'·K' = Q·s·(K/s)·e^(iφ)·e^(-iφ) = Q·K  (exact)

Order: perm first (fixed) → then sphi (learnable, identity init) → then RoPE.

Comparison table:
                             params/head   overhead    fusion
    v8-t50  post-norm full     16k          5%          partial
    v12     post-norm BD-16    2k           0.05%       partial (block-wise einsum stays)
    v13     post-norm sphi     192          0           full (RoPE freqs + v_proj)

Storage: v11-style (x, tgt), 100 held samples.
Warm-start perm from v7.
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
    build_wan_freqs,
    wan_rope_apply,
    DenseInvertibleTransform,
)
from rope_qk_calib.pair_ops import to_pairs, from_pairs


GRID = (20, 28, 52)
SEQ = GRID[0] * GRID[1] * GRID[2]
NH, HD = 12, 128
PP = HD // 2
GP = PP // (HD // 16)
NG = PP // GP
N_LAYERS = 30
SM = 1.0 / math.sqrt(HD)
DEV = "cuda"
SHIFT = 8.0
SAMPLING_STEPS = 50


def get_layer_lr(nocal):
    if nocal > 5e-2:    return 1e-3
    elif nocal > 1e-2:  return 1e-4
    elif nocal > 4e-3:  return 5e-4
    else:               return 5e-5


# ===================================================================
# Post-norm (log_s, phi) — v7-style, per-pair scale + rotation
# ===================================================================
def apply_sphi_q(q, log_s, phi):
    """Q' = Q * s * e^(i*phi) per pair. s = exp(log_s), s and phi per (head, pair)."""
    s = torch.exp(log_s)
    cosp = torch.cos(phi); sinp = torch.sin(phi)
    qp = to_pairs(q)
    q0, q1 = qp[..., 0], qp[..., 1]
    # First rotation then scale (equivalent by commutativity)
    r0 = s * (cosp * q0 - sinp * q1)
    r1 = s * (sinp * q0 + cosp * q1)
    return from_pairs(torch.stack([r0, r1], dim=-1))


def apply_sphi_k(k, log_s, phi):
    """K' = K / s * e^(i*phi) per pair (opposite scale, same phi)."""
    s = torch.exp(log_s)
    cosp = torch.cos(phi); sinp = torch.sin(phi)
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
    p.add_argument("--out-dir", type=str, default="/tmp/wan13_v13")
    p.add_argument("--layers-per-gpu", type=int, default=8)
    p.add_argument("--n-train-steps", type=int, default=400,
                   help="Gradient update steps; 1 epoch = 400 with batch=16")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--n-train-prompts", type=int, default=128)
    p.add_argument("--eval-interval", type=int, default=20)
    p.add_argument("--n-held-t", type=int, default=50)
    p.add_argument("--n-held-per-t", type=int, default=2)
    p.add_argument("--v7-dir", type=str, default="/tmp/wan13_v7")
    return p.parse_args()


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


def _xform_qk_v13(q, k, log_s, phi, perm, grid, freqs):
    """Order: perm first → sphi in permuted space → RoPE."""
    q_perm = apply_pair_permutation(q, perm)
    k_perm = apply_pair_permutation(k, perm)
    qt = apply_sphi_q(q_perm, log_s, phi)
    kt = apply_sphi_k(k_perm, log_s, phi)
    qr = wan_rope_apply(qt, grid, freqs, perm).transpose(1, 2).to(torch.bfloat16)
    kr = wan_rope_apply(kt, grid, freqs, perm).transpose(1, 2).to(torch.bfloat16)
    return qr, kr


def student_full(q, k, v, log_s, phi, perm, vmat, freqs, attn_kernel):
    qr, kr = torch.utils.checkpoint.checkpoint(
        _xform_qk_v13, q, k, log_s, phi, perm, GRID, freqs, use_reentrant=False)
    vh = v.transpose(1, 2)
    if vmat is not None:
        vh = vmat.apply_v(vh)
    vh = vh.to(torch.bfloat16).contiguous()
    out = attn_kernel(qr.contiguous(), kr.contiguous(), vh,
                      False, SM, True, False, False, True)
    if vmat is not None:
        return vmat.apply_inv(out.float())
    return out.float()


@torch.no_grad()
def student_eval(q, k, v, log_s, phi, perm, vmat, freqs, attn_kernel):
    q_perm = apply_pair_permutation(q, perm)
    k_perm = apply_pair_permutation(k, perm)
    qt = apply_sphi_q(q_perm, log_s, phi)
    kt = apply_sphi_k(k_perm, log_s, phi)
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


def main():
    args = parse_args()
    rank = args.rank
    start = rank * args.layers_per_gpu
    end = min(start + args.layers_per_gpu, N_LAYERS)
    my_layers = list(range(start, end))
    if not my_layers:
        return
    os.makedirs(args.out_dir, exist_ok=True)

    attn_kernel, fq_q_kernel = load_attn_kernel()
    freqs = build_wan_freqs(HD, 1024, device=DEV)

    print(f"[gpu{rank}] loading Wan1.3B (layers {my_layers}) ...", flush=True)
    print(f"[gpu{rank}] v13: post-norm sphi + V matrix, RoPE-fusable, "
          f"perm-first order", flush=True)
    model = load_model(args.wan_src, args.model_dir)

    caps = {}
    def _mk(li):
        def h(m, a, kw):
            if li in my_layers:
                caps[li] = a[0].detach().half().cpu()
        return h
    for l in range(N_LAYERS):
        model.blocks[l].self_attn.register_forward_pre_hook(_mk(l), with_kwargs=True)

    meta = json.load(open(f"{args.ctx_dir}/meta.json"))
    n_tr = meta["n_train"]
    n_need = max(args.n_held_t * args.n_held_per_t, args.n_train_prompts) + 20
    n_need = min(n_need, n_tr)
    x0_tr = {i: torch.load(f"{args.x0_dir}/train_{i}.pt") for i in range(n_need)}
    ctx_tr = {i: torch.load(f"{args.ctx_dir}/train_{i}.pt") for i in range(n_need)}

    perms = {}
    for l in my_layers:
        ck = torch.load(f"{args.v7_dir}/L{l}_params.pt", map_location=DEV)
        perms[l] = ck["perm"].to(DEV)
    print(f"[gpu{rank}] warm-started perm from v7", flush=True)

    from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
    _sched = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1,
                                         use_dynamic_shifting=False)
    _sched.set_timesteps(SAMPLING_STEPS, device='cpu', shift=SHIFT)
    all_ts = _sched.timesteps.tolist()
    if args.n_held_t >= len(all_ts):
        held_ts = list(all_ts)
    else:
        idx = [round(i * (len(all_ts) - 1) / (args.n_held_t - 1))
               for i in range(args.n_held_t)]
        held_ts = [all_ts[i] for i in idx]

    n_held = len(held_ts) * args.n_held_per_t
    print(f"[gpu{rank}] held: {len(held_ts)}t × {args.n_held_per_t}p = {n_held}",
          flush=True)

    held_x = {l: [] for l in my_layers}
    held_tgt = {l: [] for l in my_layers}
    hi = 0
    for ti, t_val in enumerate(held_ts):
        for pj in range(args.n_held_per_t):
            pi = (ti * args.n_held_per_t + pj) % n_need
            cap = do_forward_at(pi, float(t_val), 13000 + hi,
                                x0_tr, ctx_tr, model, caps, my_layers)
            for l in my_layers:
                x_bf16 = cap[l].to(device=DEV, dtype=torch.bfloat16)
                held_x[l].append(x_bf16.to(torch.float16).contiguous())
                q, k, v = compute_qkv(x_bf16, model, l)
                tgt = teacher_full(q, k, v, freqs)
                held_tgt[l].append(tgt.to(torch.float16).contiguous())
                del x_bf16, q, k, v, tgt
            del cap
            gc.collect(); torch.cuda.empty_cache()
            hi += 1
            if hi % max(1, n_held // 10) == 0:
                print(f"[gpu{rank}]   held {hi}/{n_held}  "
                      f"gpu_mem={torch.cuda.memory_allocated()/1e9:.1f} GB", flush=True)

    n_ev = len(held_x[my_layers[0]])
    t0 = time.time()

    # ==============================================================
    # Phase 2: train (log_s, phi, M_v)
    # ==============================================================
    log_s = {l: torch.zeros(NH, PP, device=DEV).requires_grad_(True) for l in my_layers}
    phi = {l: torch.zeros(NH, PP, device=DEV).requires_grad_(True) for l in my_layers}
    vmat = {l: DenseInvertibleTransform(NH, HD).to(DEV) for l in my_layers}

    @torch.no_grad()
    def eval_held(log_s_d, phi_d, vmat_d):
        losses = {l: 0.0 for l in my_layers}
        for hi_ in range(n_ev):
            for l in my_layers:
                x_bf16 = held_x[l][hi_].to(torch.bfloat16)
                q, k, v = compute_qkv(x_bf16, model, l)
                so = student_eval(q, k, v, log_s_d[l], phi_d[l], perms[l],
                                   vmat_d[l], freqs, attn_kernel)
                tgt = held_tgt[l][hi_].float()
                losses[l] += normalized_mse(so, tgt).item()
                del x_bf16, q, k, v
        return {l: v / n_ev for l, v in losses.items()}

    # Baselines
    print(f"\n[gpu{rank}] Init eval", flush=True)
    with torch.no_grad():
        id_perm = torch.arange(PP, device=DEV)
        id_ls = torch.zeros(NH, PP, device=DEV)
        id_ph = torch.zeros(NH, PP, device=DEV)
        nocal_losses = {}
        for l in my_layers:
            tot = 0.0
            for hi_ in range(n_ev):
                x_bf16 = held_x[l][hi_].to(torch.bfloat16)
                q, k, v = compute_qkv(x_bf16, model, l)
                so = student_eval(q, k, v, id_ls, id_ph, id_perm, None,
                                   freqs, attn_kernel)
                tot += normalized_mse(so, held_tgt[l][hi_].float()).item()
                del x_bf16, q, k, v
            nocal_losses[l] = tot / n_ev
        perm_only_losses = {}
        for l in my_layers:
            tot = 0.0
            for hi_ in range(n_ev):
                x_bf16 = held_x[l][hi_].to(torch.bfloat16)
                q, k, v = compute_qkv(x_bf16, model, l)
                so = student_eval(q, k, v, id_ls, id_ph, perms[l], None,
                                   freqs, attn_kernel)
                tot += normalized_mse(so, held_tgt[l][hi_].float()).item()
                del x_bf16, q, k, v
            perm_only_losses[l] = tot / n_ev

    for l in my_layers:
        print(f"[gpu{rank}]   L{l}: nocal={nocal_losses[l]:.4e}  "
              f"perm={perm_only_losses[l]:.4e} "
              f"({(perm_only_losses[l]/nocal_losses[l]-1)*100:+.1f}%)", flush=True)

    layer_lrs = {}
    for l in my_layers:
        layer_lrs[l] = get_layer_lr(nocal_losses[l])
        print(f"[gpu{rank}]   L{l}: adaptive lr_sphi={layer_lrs[l]*5:.0e}  "
              f"lr_v={layer_lrs[l]:.0e}", flush=True)

    opt_s = {l: torch.optim.Adam([log_s[l]], lr=layer_lrs[l] * 5)
             for l in my_layers}
    opt_p = {l: torch.optim.Adam([phi[l]], lr=layer_lrs[l] * 5)
             for l in my_layers}
    opt_v = {l: torch.optim.Adam(vmat[l].parameters(), lr=layer_lrs[l])
             for l in my_layers}
    sched_s = {l: torch.optim.lr_scheduler.CosineAnnealingLR(opt_s[l], T_max=args.n_train_steps)
                for l in my_layers}
    sched_p = {l: torch.optim.lr_scheduler.CosineAnnealingLR(opt_p[l], T_max=args.n_train_steps)
                for l in my_layers}
    sched_v = {l: torch.optim.lr_scheduler.CosineAnnealingLR(opt_v[l], T_max=args.n_train_steps)
                for l in my_layers}

    init_held = eval_held(log_s, phi, vmat)
    best_held = {l: init_held[l] for l in my_layers}
    best_ls = {l: log_s[l].detach().clone() for l in my_layers}
    best_ph = {l: phi[l].detach().clone() for l in my_layers}
    best_vM = {l: vmat[l].M.detach().clone() for l in my_layers}

    # Batch t-stratification: split all_ts into batch_size bins
    B = args.batch_size
    n_t = len(all_ts)
    t_bin_edges = [round(i * n_t / B) for i in range(B + 1)]
    def sample_batch_t(rng):
        return [all_ts[rng.randrange(t_bin_edges[b], t_bin_edges[b+1])] for b in range(B)]

    print(f"\n[gpu{rank}] Phase 2 train {args.n_train_steps} iters "
          f"(batch_size={B}, total forwards={B * args.n_train_steps})", flush=True)
    train_rng = random.Random(100 + rank)
    train_sum = {l: 0.0 for l in my_layers}
    for step in range(1, args.n_train_steps + 1):
        batch_ts = sample_batch_t(train_rng)
        batch_pis = [train_rng.randrange(n_need) for _ in range(B)]

        for l in my_layers:
            opt_s[l].zero_grad(); opt_p[l].zero_grad(); opt_v[l].zero_grad()

        batch_loss_sum = {l: 0.0 for l in my_layers}
        for bi in range(B):
            t_val = float(batch_ts[bi])
            pi = batch_pis[bi]
            seed = 130000 + rank * 100000 + step * B + bi
            cap = do_forward_at(pi, t_val, seed, x0_tr, ctx_tr, model, caps, my_layers)
            for l in my_layers:
                with torch.no_grad():
                    q, k, v = compute_qkv(cap[l].to(device=DEV, dtype=torch.bfloat16),
                                          model, l)
                    tgt = teacher_full(q, k, v, freqs)
                so = student_full(q, k, v, log_s[l], phi[l], perms[l], vmat[l],
                                  freqs, attn_kernel)
                out_loss = normalized_mse(so, tgt) / B
                reg = (1e-5 * (log_s[l].pow(2).mean() + phi[l].pow(2).mean())
                       + 1e-4 * vmat[l].reg_loss()) / B
                (out_loss + reg).backward()
                batch_loss_sum[l] += out_loss.item() * B
                del q, k, v, tgt, so
                torch.cuda.empty_cache()
            del cap
            gc.collect(); torch.cuda.empty_cache()

        for l in my_layers:
            opt_s[l].step(); opt_p[l].step(); opt_v[l].step()
            sched_s[l].step(); sched_p[l].step(); sched_v[l].step()
            train_sum[l] += batch_loss_sum[l] / B

        if step % args.eval_interval == 0 or step == args.n_train_steps:
            held = eval_held(log_s, phi, vmat)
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
                  f"{time.time()-t0:.0f}s", flush=True)

    print(f"\n[gpu{rank}] Final:", flush=True)
    results = {}
    for l in my_layers:
        red_final = (best_held[l] / nocal_losses[l] - 1) * 100
        red_perm = (perm_only_losses[l] / nocal_losses[l] - 1) * 100
        red_extra = (best_held[l] / perm_only_losses[l] - 1) * 100
        results[l] = {"nocal": nocal_losses[l],
                      "perm_only": perm_only_losses[l],
                      "final": best_held[l],
                      "reduction_pct": red_final,
                      "perm_gain_pct": red_perm,
                      "extra_pct": red_extra}
        torch.save({"perm": perms[l].cpu(),
                    "log_s": best_ls[l].cpu(),
                    "phi": best_ph[l].cpu(),
                    "vmat_M": best_vM[l].cpu()},
                   f"{args.out_dir}/L{l}_params.pt")
        print(f"[gpu{rank}]   L{l:<2}  nocal={nocal_losses[l]:.4e}  "
              f"perm={perm_only_losses[l]:.4e} ({red_perm:+.1f}%)  "
              f"final={best_held[l]:.4e} ({red_final:+.1f}%)  "
              f"[extra {red_extra:+.1f}%]", flush=True)

    json.dump({str(k): v for k, v in results.items()},
              open(f"{args.out_dir}/results_rank{rank}.json", "w"))
    print(f"\n[gpu{rank}] DONE total={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
