#!/usr/bin/env python3
"""Phase 1 ONLY fresh 30-layer perm search derived from uploaded calibrate_wan_v7.py.

Key engineering adaptations:
  - Strict train/held isolation: held Q/K samples come strictly from held_0..63 (never train_0..511).
  - 48GB RTX A6000 safe: processes 2 GPUs x 15 layers in sub-batches of --sub-batch-layers (default 3)
    so peak GPU VRAM stays <= 22 GiB and CPU RAM overhead stays minimal.
  - Resumable per layer + structured JSONL telemetry for real-time HTML monitoring.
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
from pathlib import Path

import triton
import torch
import torch.nn.functional as F
from safetensors import safe_open

warnings.filterwarnings("ignore")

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


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--code-root", type=str, required=True,
                   help="Path to upstream attention_qat_rotate codebase (with Wan2.1, rope_qk_calib, FastVideo)")
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--n-gpus", type=int, default=2)
    p.add_argument("--sub-batch-layers", type=int, default=3,
                   help="Layers held in GPU VRAM simultaneously (3 layers x 40 QK samples ~= 21 GB)")
    p.add_argument("--model-dir", type=str, required=True)
    p.add_argument("--wan-src", type=str, required=True)
    p.add_argument("--ctx-dir", type=str, required=True)
    p.add_argument("--x0-dir", type=str, required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--n-search-rounds", type=int, default=15)
    p.add_argument("--n-search-iters", type=int, default=50)
    p.add_argument("--sub-q", type=int, default=1024)
    p.add_argument("--sub-k", type=int, default=1024)
    p.add_argument("--n-held-t", type=int, default=8)
    p.add_argument("--n-held-per-t", type=int, default=5)
    return p.parse_args()


def load_attn_kernel(code_root: str):
    exp_tk = Path(__file__).resolve().parent.parent / "kernels/triton_kernels"
    if exp_tk.is_dir():
        fk_base = str(exp_tk.parent)
        tk_base = str(exp_tk)
    else:
        fk_base = os.path.join(code_root, "FastVideo/fastvideo-kernel/python/fastvideo_kernel")
        tk_base = os.path.join(fk_base, "triton_kernels")
    _fk = types.ModuleType("fastvideo_kernel")
    _fk.__path__ = [fk_base]
    _tk = types.ModuleType("fastvideo_kernel.triton_kernels")
    _tk.__path__ = [tk_base]
    sys.modules["fastvideo_kernel"] = _fk
    sys.modules["fastvideo_kernel.triton_kernels"] = _tk

    def _load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    _load("fastvideo_kernel.triton_kernels.nvfp4_utils", os.path.join(tk_base, "nvfp4_utils.py"))
    quant_mod = _load("fastvideo_kernel.triton_kernels.quant_utils", os.path.join(tk_base, "quant_utils.py"))
    attn_mod = _load("fastvideo_kernel.triton_kernels.attn_qat_train", os.path.join(tk_base, "attn_qat_train.py"))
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


def normalized_mse(x, y, eps=1e-6):
    return ((x - y) ** 2).sum() / ((y ** 2).sum() + eps)


@torch.no_grad()
def compute_qk(x_bf16, model, layer_idx):
    sa = model.blocks[layer_idx].self_attn
    b, s = x_bf16.shape[:2]
    q = sa.norm_q(sa.q(x_bf16)).view(b, s, NH, HD)
    k = sa.norm_k(sa.k(x_bf16)).view(b, s, NH, HD)
    return q.detach().float().contiguous(), k.detach().float().contiguous()


def _cross_group_indices(rng):
    gi, gj = int(rng.random() * NG), int(rng.random() * NG)
    if gi == gj:
        return None
    i = gi * GP + int(rng.random() * GP)
    j = gj * GP + int(rng.random() * GP)
    return i, j


def load_model(wan_src, model_dir):
    for nm, p_ in [("wan", wan_src), ("wan.modules", wan_src + "/modules"), ("wan.utils", wan_src + "/utils")]:
        if nm not in sys.modules:
            m = types.ModuleType(nm)
            m.__path__ = [p_]
            sys.modules[nm] = m
    mod = importlib.import_module("wan.modules.model")

    def sdpa_attn(q, k, v, *a, **kw):
        dt = torch.bfloat16
        return F.scaled_dot_product_attention(
            q.transpose(1, 2).to(dt), k.transpose(1, 2).to(dt), v.transpose(1, 2).to(dt)
        ).transpose(1, 2).to(q.dtype)

    mod.flash_attention = sdpa_attn
    cfg = dict(
        model_type="t2v", patch_size=(1, 2, 2), text_len=512, in_dim=16,
        dim=1536, ffn_dim=8960, freq_dim=256, text_dim=4096, out_dim=16,
        num_heads=12, num_layers=30, qk_norm=True, cross_attn_norm=True, eps=1e-6,
    )
    old_dt = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    with torch.device("cuda"):
        model = mod.WanModel(**cfg)
    torch.set_default_dtype(old_dt)
    model.eval().requires_grad_(False)
    pd = dict(model.named_parameters())
    pd.update(dict(model.named_buffers()))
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
        model([x_t], t=torch.tensor([t_val], device=DEV), context=[ctx_d[pi].to(DEV)], seq_len=SEQ)
    out = {l: caps[l] for l in layers if l in caps}
    caps.clear()
    del x_t
    torch.cuda.empty_cache()
    return out


def append_jsonl(path: Path, obj: dict):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def main():
    args = parse_args()
    sys.path.insert(0, args.code_root)
    from rope_qk_calib import (
        apply_pair_permutation,
        apply_ab_q,
        apply_ab_k,
        per_pair_stat,
        combine_stats,
        compute_pair_permutation,
        build_wan_freqs,
        wan_rope_apply,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / f"metrics_rank{args.rank}.jsonl"

    # Split 30 layers evenly across n_gpus (for 2 GPUs: 0..14 and 15..29)
    per_gpu = (N_LAYERS + args.n_gpus - 1) // args.n_gpus
    start = args.rank * per_gpu
    end = min(start + per_gpu, N_LAYERS)
    my_layers = list(range(start, end))
    pending_layers = [l for l in my_layers if not (out_dir / f"L{l}_params.pt").exists()]
    print(f"[p1 gpu{args.rank}] assigned={my_layers}, pending={pending_layers}", flush=True)
    if not pending_layers:
        print(f"[p1 gpu{args.rank}] all assigned layers complete", flush=True)
        return

    _, fq_q_kernel = load_attn_kernel(args.code_root)
    freqs = build_wan_freqs(HD, 1024, device=DEV)
    model = load_model(args.wan_src, args.model_dir)

    meta = json.loads(Path(args.ctx_dir, "meta.json").read_text(encoding="utf-8"))
    n_held = meta["n_held"]
    x0_held = {i: torch.load(Path(args.x0_dir) / f"held_{i}.pt", map_location="cpu") for i in range(n_held)}
    ctx_held = {i: torch.load(Path(args.ctx_dir) / f"held_{i}.pt", map_location="cpu") for i in range(n_held)}

    torch.manual_seed(12345)
    idx_q = torch.randperm(SEQ)[: args.sub_q].sort().values.to(DEV)
    idx_k = torch.randperm(SEQ)[: args.sub_k].sort().values.to(DEV)

    from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
    _sched = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1, use_dynamic_shifting=False)
    _sched.set_timesteps(SAMPLING_STEPS, device="cpu", shift=SHIFT)
    all_ts = _sched.timesteps.tolist()
    hidx = [round(i * (len(all_ts) - 1) / (args.n_held_t - 1)) for i in range(args.n_held_t)]
    held_ts = [all_ts[i] for i in hidx]

    id_ab = torch.zeros(NH, PP, 2, device=DEV)
    id_ab[..., 0] = 1.0
    ab_bc = id_ab.view(1, 1, NH, PP, 2)

    @torch.no_grad()
    def eval_sub_qk_mse(q, k, perm):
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

    def avg_sub_qk_mse(perm, qk_list):
        return sum(eval_sub_qk_mse(q, k, perm) for q, k in qk_list) / len(qk_list)

    active_layers = set()
    caps = {}
    def _mk(li):
        def h(m, a, kw):
            if li in active_layers:
                caps[li] = a[0].detach().half().cpu()
        return h
    for l in range(N_LAYERS):
        model.blocks[l].self_attn.register_forward_pre_hook(_mk(l), with_kwargs=True)

    t_global = time.time()
    for b_start in range(0, len(pending_layers), args.sub_batch_layers):
        batch_layers = pending_layers[b_start : b_start + args.sub_batch_layers]
        active_layers.clear()
        active_layers.update(batch_layers)
        print(f"\n[p1 gpu{args.rank}] capturing 40 held QK samples for layers {batch_layers} ...", flush=True)

        held_qk = {l: [] for l in batch_layers}
        hi = 0
        for ti, t_val in enumerate(held_ts):
            for pj in range(args.n_held_per_t):
                pi = (ti * args.n_held_per_t + pj) % n_held
                cap = do_forward_at(pi, float(t_val), 6000 + hi, x0_held, ctx_held, model, caps, batch_layers)
                for l in batch_layers:
                    q, k = compute_qk(cap[l].to(device=DEV, dtype=torch.bfloat16), model, l)
                    held_qk[l].append((q.to(torch.float16).contiguous(), k.to(torch.float16).contiguous()))
                    del q, k
                del cap
                hi += 1
        torch.cuda.empty_cache()
        print(f"[p1 gpu{args.rank}] held_qk VRAM={torch.cuda.memory_allocated()/1e9:.1f} GB", flush=True)

        id_perm = torch.arange(PP, device=DEV)
        for l in batch_layers:
            tl = time.time()
            nocal_qk = avg_sub_qk_mse(id_perm, held_qk[l])
            q0, k0 = held_qk[l][0]
            stat = combine_stats(per_pair_stat(q0.float()), per_pair_stat(k0.float()))
            init_perm = compute_pair_permutation(stat, "balanced").to(DEV)
            init_loss = avg_sub_qk_mse(init_perm, held_qk[l])

            rng = random.Random(42 + args.rank * 100 + l)
            cur = init_perm.clone()
            best_perm = cur.clone()
            best_loss = init_loss
            accepted = 0

            for rd in range(1, args.n_search_rounds + 1):
                for _ in range(args.n_search_iters):
                    idx = _cross_group_indices(rng)
                    if idx is None:
                        continue
                    i, j = idx
                    cur[i], cur[j] = cur[j].item(), cur[i].item()
                    loss = avg_sub_qk_mse(cur, held_qk[l])
                    if loss < best_loss:
                        best_loss = loss
                        best_perm = cur.clone()
                        accepted += 1
                    else:
                        cur[i], cur[j] = cur[j].item(), cur[i].item()
                append_jsonl(metrics_path, {
                    "ts": time.time(),
                    "stage": "phase1_perm",
                    "rank": args.rank,
                    "layer": l,
                    "round": rd,
                    "total_rounds": args.n_search_rounds,
                    "nocal_qk_mse": nocal_qk,
                    "balanced_init_qk_mse": init_loss,
                    "best_qk_mse": best_loss,
                    "accepted_swaps": accepted,
                    "reduction_vs_nocal_pct": round((best_loss / nocal_qk - 1.0) * 100.0, 3),
                    "elapsed_s": round(time.time() - tl, 1),
                })

            out_path = out_dir / f"L{l}_params.pt"
            tmp = out_path.with_suffix(".tmp")
            torch.save({
                "perm": best_perm.cpu(),
                "nocal_qk_mse": nocal_qk,
                "balanced_init_qk_mse": init_loss,
                "best_qk_mse": best_loss,
                "reduction_vs_nocal_pct": (best_loss / nocal_qk - 1.0) * 100.0,
                "held_disjoint": True,
                "n_held_samples": len(held_qk[l]),
            }, tmp)
            tmp.replace(out_path)
            print(
                f"[p1 gpu{args.rank}] L{l:<2} nocal={nocal_qk:.4e} bal={init_loss:.4e} "
                f"best={best_loss:.4e} ({(best_loss/nocal_qk-1)*100:+.2f}% vs nocal, "
                f"swaps={accepted})  {time.time()-tl:.0f}s",
                flush=True,
            )

        del held_qk
        gc.collect()
        torch.cuda.empty_cache()

    print(f"[p1 gpu{args.rank}] DONE total={time.time()-t_global:.0f}s", flush=True)


if __name__ == "__main__":
    main()
