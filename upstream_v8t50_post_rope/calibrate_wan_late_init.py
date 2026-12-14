"""Phase 1 for the late-step specialized M_q: per-layer (per attention block)
local calibration of a dedicated late M_q, using ONLY late (small-t) steps.

Mirrors the proven v8-t50 -> e2e recipe, but for the LATE group:
  Phase 1 (this file): each block independently trains its late M_q to minimize
    that block's local attention-output MSE, on late-step activations only.
    Warm-start from the base e2e M_q; base perm and base M_v are frozen.
  Phase 2 (finetune_wan_e2e_late.py): load this as init, e2e KD on late steps.

Output per layer (Phase-2-compatible init):
  {perm, qmat_M (base), vmat_M (base), qmat_M_late, late_tail}

Usage:
  bash run_late_init.sh
"""

import argparse
import gc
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

import triton  # noqa: F401
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from safetensors import safe_open

warnings.filterwarnings("ignore")

from rope_qk_calib import (
    apply_pair_permutation, build_wan_freqs, wan_rope_apply,
    DenseInvertibleTransform,
)

GRID = (20, 28, 52)
SEQ = GRID[0] * GRID[1] * GRID[2]
NH, HD = 12, 128
PP = HD // 2
N_LAYERS = 30
SM = 1.0 / math.sqrt(HD)
DEV = "cuda"
SHIFT = 8.0
SAMPLING_STEPS = 50


class QMatrix(nn.Module):
    def __init__(self, num_heads, head_dim):
        super().__init__()
        eye = torch.eye(head_dim).unsqueeze(0).repeat(num_heads, 1, 1)
        self.M = nn.Parameter(eye.clone())


def get_late_lr(base_loss):
    """Per-layer lr, tuned from the Phase-1 lr sweep (layers 0/18/22/28):
    warm-started layers refine best at small lr (1e-4 beat larger lr on L0);
    only the huge last layers (L28/L29) need a large lr just to move."""
    if base_loss > 1e-2:    return 3e-3    # L28, L29 (huge; small lr can't move them)
    else:                   return 1e-4    # warm-started refinement


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--model-dir", type=str, required=True)
    p.add_argument("--wan-src", type=str, required=True)
    p.add_argument("--ctx-dir", type=str, default="/tmp/wan_ctx_480p")
    p.add_argument("--x0-dir", type=str, default="/tmp/wan_x0_480p")
    p.add_argument("--init-dir", type=str, default="/tmp/wan13_v8t50_e2e_lr5e-5")
    p.add_argument("--out-dir", type=str, default="/tmp/wan13_late_init")
    p.add_argument("--layers-per-gpu", type=int, default=8)
    p.add_argument("--layers", type=str, default="",
                   help="Explicit comma-separated layer list (overrides rank split)")
    p.add_argument("--late-tail", type=int, default=6)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--adaptive-lr", action="store_true",
                   help="Per-layer lr from base late loss (ignores --lr)")
    p.add_argument("--n-train-steps", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--n-train-prompts", type=int, default=128)
    p.add_argument("--eval-interval", type=int, default=25)
    p.add_argument("--n-held-per-t", type=int, default=4)
    p.add_argument("--reg", type=float, default=1e-4)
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
    _load("fastvideo_kernel.triton_kernels.quant_utils",
          os.path.join(tk_base, "quant_utils.py"))
    return _load("fastvideo_kernel.triton_kernels.attn_qat_train",
                 os.path.join(tk_base, "attn_qat_train.py")).attention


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


def _xform_qk(q, k, qmat, perm, grid, freqs, qk_matrix_position="pre_rope"):
    if qk_matrix_position not in ("pre_rope", "post_rope"):
        raise ValueError(f"Unsupported qk_matrix_position: {qk_matrix_position!r}")
    q_perm = apply_pair_permutation(q, perm)
    k_perm = apply_pair_permutation(k, perm)
    if qk_matrix_position == "post_rope":
        q_perm = wan_rope_apply(q_perm, grid, freqs, perm)
        k_perm = wan_rope_apply(k_perm, grid, freqs, perm)
    qt = qmat.apply_q(q_perm) if hasattr(qmat, "apply_q") else torch.einsum("bshd,hde->bshe", q_perm, qmat.M)
    if hasattr(qmat, "apply_k"):
        kt = qmat.apply_k(k_perm)
    else:
        kt = torch.einsum("bshd,hed->bshe", k_perm, torch.linalg.inv(qmat.M))
    if qk_matrix_position == "pre_rope":
        qt = wan_rope_apply(qt, grid, freqs, perm)
        kt = wan_rope_apply(kt, grid, freqs, perm)
    qr = qt.transpose(1, 2).to(torch.bfloat16)
    kr = kt.transpose(1, 2).to(torch.bfloat16)
    return qr, kr


def student_full(q, k, v, qmat, perm, vmat, freqs, attn_kernel, qk_matrix_position="pre_rope"):
    qr, kr = torch.utils.checkpoint.checkpoint(
        _xform_qk, q, k, qmat, perm, GRID, freqs, qk_matrix_position, use_reentrant=False)
    vh = vmat.apply_v(v.transpose(1, 2)).to(torch.bfloat16).contiguous()
    out = attn_kernel(qr.contiguous(), kr.contiguous(), vh, False, SM, True, False, False, True)
    return vmat.apply_inv(out.float())


@torch.no_grad()
def student_eval(q, k, v, qmat, perm, vmat, freqs, attn_kernel, qk_matrix_position="pre_rope"):
    if qk_matrix_position not in ("pre_rope", "post_rope"):
        raise ValueError(f"Unsupported qk_matrix_position: {qk_matrix_position!r}")
    q_perm = apply_pair_permutation(q, perm)
    k_perm = apply_pair_permutation(k, perm)
    if qk_matrix_position == "post_rope":
        q_perm = wan_rope_apply(q_perm, GRID, freqs, perm)
        k_perm = wan_rope_apply(k_perm, GRID, freqs, perm)
    qt = torch.einsum("bshd,hde->bshe", q_perm, qmat.M)
    kt = torch.einsum("bshd,hed->bshe", k_perm, torch.linalg.inv(qmat.M))
    if qk_matrix_position == "pre_rope":
        qt = wan_rope_apply(qt, GRID, freqs, perm)
        kt = wan_rope_apply(kt, GRID, freqs, perm)
    qr = qt.transpose(1, 2).to(torch.bfloat16).contiguous()
    kr = kt.transpose(1, 2).to(torch.bfloat16).contiguous()
    vh = vmat.apply_v(v.transpose(1, 2)).to(torch.bfloat16).contiguous()
    out = attn_kernel(qr, kr, vh, False, SM, True, False, False, True)
    return vmat.apply_inv(out.float())


def load_model(wan_src, model_dir):
    for nm, p_ in [("wan", wan_src), ("wan.modules", wan_src + "/modules"),
                   ("wan.utils", wan_src + "/utils")]:
        if nm not in sys.modules:
            m = types.ModuleType(nm); m.__path__ = [p_]; sys.modules[nm] = m
    mod = importlib.import_module("wan.modules.model")

    def sdpa_attn(q, k, v, *a, **kw):
        dt = torch.bfloat16
        return F.scaled_dot_product_attention(
            q.transpose(1, 2).to(dt), k.transpose(1, 2).to(dt),
            v.transpose(1, 2).to(dt)).transpose(1, 2).to(q.dtype)
    mod.flash_attention = sdpa_attn
    cfg = dict(model_type='t2v', patch_size=(1, 2, 2), text_len=512, in_dim=16,
               dim=1536, ffn_dim=8960, freq_dim=256, text_dim=4096, out_dim=16,
               num_heads=12, num_layers=30, qk_norm=True, cross_attn_norm=True,
               eps=1e-6)
    old_dt = torch.get_default_dtype(); torch.set_default_dtype(torch.bfloat16)
    with torch.device("cuda"):
        model = mod.WanModel(**cfg)
    torch.set_default_dtype(old_dt); model.eval()
    pd = dict(model.named_parameters()); pd.update(dict(model.named_buffers()))
    shard = os.path.join(model_dir, "diffusion_pytorch_model.safetensors")
    with safe_open(shard, framework="pt", device="cuda") as f:
        for k_ in f.keys():
            if k_ in pd:
                with torch.no_grad():
                    pd[k_].copy_(f.get_tensor(k_))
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
    if args.layers:
        my_layers = [int(x) for x in args.layers.split(",")]
    else:
        start = rank * args.layers_per_gpu
        end = min(start + args.layers_per_gpu, N_LAYERS)
        my_layers = list(range(start, end))
    if not my_layers:
        return
    os.makedirs(args.out_dir, exist_ok=True)

    attn_kernel = load_attn_kernel()
    freqs = build_wan_freqs(HD, 1024, device=DEV)
    print(f"[gpu{rank}] loading Wan1.3B (layers {my_layers}) ...", flush=True)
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
    n_need = min(args.n_train_prompts + 20, n_tr)
    x0_tr = {i: torch.load(f"{args.x0_dir}/train_{i}.pt") for i in range(n_need)}
    ctx_tr = {i: torch.load(f"{args.ctx_dir}/train_{i}.pt") for i in range(n_need)}

    # Base (frozen) transforms + late M_q warm-started from base
    base_q, base_v, perms, late_q, positions = {}, {}, {}, {}, {}
    for l in my_layers:
        ck = torch.load(f"{args.init_dir}/L{l}_params.pt", map_location=DEV)
        base_q[l] = ck["qmat_M"].to(DEV)
        bv = DenseInvertibleTransform(NH, HD).to(DEV); bv.M.data = ck["vmat_M"].to(DEV)
        bv.requires_grad_(False); base_v[l] = bv
        perms[l] = ck["perm"].to(DEV)
        positions[l] = ck.get("qk_matrix_position", "pre_rope")
        if positions[l] not in ("pre_rope", "post_rope"):
            raise ValueError(f"Unsupported qk_matrix_position: {positions[l]!r}")
        lq = QMatrix(NH, HD).to(DEV); lq.M.data = ck["qmat_M"].to(DEV).clone()
        late_q[l] = lq
    print(f"[gpu{rank}] warm-started late M_q from base ({args.init_dir})", flush=True)

    # Late timesteps = last `late_tail` of the 50-step schedule
    from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
    _sched = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1,
                                         use_dynamic_shifting=False)
    _sched.set_timesteps(SAMPLING_STEPS, device='cpu', shift=SHIFT)
    all_ts = _sched.timesteps.tolist()
    late_ts = all_ts[-args.late_tail:]
    print(f"[gpu{rank}] late_ts={[round(t) for t in late_ts]}", flush=True)

    # Held set: late t × n_held_per_t
    held_x = {l: [] for l in my_layers}
    held_tgt = {l: [] for l in my_layers}
    hi = 0
    for ti, t_val in enumerate(late_ts):
        for pj in range(args.n_held_per_t):
            pi = (ti * args.n_held_per_t + pj) % n_need
            cap = do_forward_at(pi, float(t_val), 60000 + hi, x0_tr, ctx_tr,
                                model, caps, my_layers)
            for l in my_layers:
                x_bf16 = cap[l].to(device=DEV, dtype=torch.bfloat16)
                held_x[l].append(x_bf16.to(torch.float16).contiguous())
                q, k, v = compute_qkv(x_bf16, model, l)
                held_tgt[l].append(teacher_full(q, k, v, freqs).to(torch.float16).contiguous())
                del x_bf16, q, k, v
            del cap; gc.collect(); torch.cuda.empty_cache()
            hi += 1
    n_ev = len(held_x[my_layers[0]])
    print(f"[gpu{rank}] held: {n_ev} late samples", flush=True)

    @torch.no_grad()
    def eval_held():
        losses = {l: 0.0 for l in my_layers}
        for hi_ in range(n_ev):
            for l in my_layers:
                x_bf16 = held_x[l][hi_].to(torch.bfloat16)
                q, k, v = compute_qkv(x_bf16, model, l)
                so = student_eval(q, k, v, late_q[l], perms[l], base_v[l], freqs, attn_kernel, positions[l])
                losses[l] += normalized_mse(so, held_tgt[l][hi_].float()).item()
                del x_bf16, q, k, v
        return {l: v / n_ev for l, v in losses.items()}

    # Baseline: base M_q on late steps (what we start from)
    base_qmat = {l: QMatrix(NH, HD).to(DEV) for l in my_layers}
    for l in my_layers:
        base_qmat[l].M.data = base_q[l].clone()
    with torch.no_grad():
        base_loss = {}
        for l in my_layers:
            tot = 0.0
            for hi_ in range(n_ev):
                x_bf16 = held_x[l][hi_].to(torch.bfloat16)
                q, k, v = compute_qkv(x_bf16, model, l)
                so = student_eval(q, k, v, base_qmat[l], perms[l], base_v[l], freqs, attn_kernel, positions[l])
                tot += normalized_mse(so, held_tgt[l][hi_].float()).item()
                del x_bf16, q, k, v
            base_loss[l] = tot / n_ev
    for l in my_layers:
        print(f"[gpu{rank}]   L{l}: base-M_q late loss={base_loss[l]:.4e}", flush=True)

    # Optimizers: per-layer adaptive lr (from base late loss) or fixed --lr
    layer_lr = {l: (get_late_lr(base_loss[l]) if args.adaptive_lr else args.lr)
                for l in my_layers}
    for l in my_layers:
        print(f"[gpu{rank}]   L{l}: lr={layer_lr[l]:.0e}", flush=True)
    opt = {l: torch.optim.Adam(late_q[l].parameters(), lr=layer_lr[l])
           for l in my_layers}
    sched = {l: torch.optim.lr_scheduler.CosineAnnealingLR(opt[l], T_max=args.n_train_steps)
             for l in my_layers}

    best = {l: base_loss[l] for l in my_layers}
    best_M = {l: late_q[l].M.detach().clone() for l in my_layers}

    B = args.batch_size
    rng = random.Random(500 + rank)
    t0 = time.time(); train_sum = {l: 0.0 for l in my_layers}
    for step in range(1, args.n_train_steps + 1):
        for l in my_layers:
            opt[l].zero_grad()
        batch_ts = [rng.choice(late_ts) for _ in range(B)]
        batch_pis = [rng.randrange(n_need) for _ in range(B)]
        bl = {l: 0.0 for l in my_layers}
        for bi in range(B):
            seed = 600000 + rank * 100000 + step * B + bi
            cap = do_forward_at(batch_pis[bi], float(batch_ts[bi]), seed,
                                x0_tr, ctx_tr, model, caps, my_layers)
            for l in my_layers:
                with torch.no_grad():
                    q, k, v = compute_qkv(cap[l].to(device=DEV, dtype=torch.bfloat16), model, l)
                    tgt = teacher_full(q, k, v, freqs)
                so = student_full(q, k, v, late_q[l], perms[l], base_v[l], freqs, attn_kernel, positions[l])
                loss = normalized_mse(so, tgt) / B
                reg = args.reg * torch.linalg.inv(late_q[l].M).pow(2).mean() / B
                (loss + reg).backward()
                bl[l] += loss.item() * B
                del q, k, v, tgt, so
                torch.cuda.empty_cache()
            del cap; gc.collect(); torch.cuda.empty_cache()
        for l in my_layers:
            opt[l].step(); sched[l].step(); train_sum[l] += bl[l] / B
        if step % args.eval_interval == 0 or step == args.n_train_steps:
            held = eval_held()
            for l in my_layers:
                if held[l] < best[l]:
                    best[l] = held[l]; best_M[l] = late_q[l].M.detach().clone()
            print(f"[gpu{rank}] === step {step:>3}  ({time.time()-t0:.0f}s) ===", flush=True)
            for l in my_layers:
                red = (best[l] / base_loss[l] - 1) * 100
                print(f"[gpu{rank}]   L{l:<2} train={train_sum[l]/step:.4e} "
                      f"held={held[l]:.4e} base={base_loss[l]:.4e} "
                      f"best={best[l]:.4e} ({red:+.1f}%)", flush=True)

    results = {}
    for l in my_layers:
        red = (best[l] / base_loss[l] - 1) * 100
        results[l] = {"base_late": base_loss[l], "best_late": best[l], "reduction_pct": red}
        torch.save({"perm": perms[l].cpu(), "qmat_M": base_q[l].cpu(),
                    "vmat_M": base_v[l].M.detach().cpu(),
                    "qmat_M_late": best_M[l].cpu(), "late_tail": args.late_tail,
                    "qk_matrix_position": positions[l]},
                   f"{args.out_dir}/L{l}_params.pt")
        print(f"[gpu{rank}]   L{l:<2} base={base_loss[l]:.4e} -> late={best[l]:.4e} "
              f"({red:+.1f}%)", flush=True)
    json.dump({str(k): v for k, v in results.items()},
              open(f"{args.out_dir}/results_rank{rank}.json", "w"))
    print(f"[gpu{rank}] DONE total={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
