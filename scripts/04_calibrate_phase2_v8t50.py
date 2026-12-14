#!/usr/bin/env python3
"""Phase 2 post-RoPE v8-t50 per-block calibration derived from uploaded calibrate_wan_v8_t50.py.

Preserves exact mathematical formulation of uploaded post-RoPE calibrate_wan_v8_t50.py:
  - Order: perm (fixed from fresh Phase 1) -> RoPE -> M_q / M_q^{-T} (post-RoPE direct dense)
  - V matrix: DenseInvertibleTransform (M_v before FP4 kernel, M_v^{-1} after)
  - Adaptive per-layer LR (get_layer_lr), Adam + CosineAnnealingLR, reg=1e-4, batch_size=16, 400 steps

Engineering tips cleanly implemented:
  - Tip #2: Train strictly from train_0..511; held strictly from disjoint held_0..63 (50 t x 2 = 100 samples).
  - Tip #3: 2 GPUs x 15 layers/GPU (L0-L14 / L15-L29) in ONE pass with deterministic online eval_held(),
    mathematically bit-for-bit identical to caching 268 GB while staying < 18 GiB GPU VRAM and < 20 GiB CPU RAM.
  - Real-time JSONL telemetry + periodic atomic checkpoints for live HTML monitoring and crash recovery.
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
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from safetensors import safe_open

warnings.filterwarnings("ignore")

GRID = (20, 28, 52)
SEQ = GRID[0] * GRID[1] * GRID[2]
NH, HD = 12, 128
PP = HD // 2
N_LAYERS = 30
SM = 1.0 / math.sqrt(HD)
DEV = "cuda"
SHIFT = 8.0
SAMPLING_STEPS = 50


def get_layer_lr(nocal):
    if nocal > 5e-2:
        return 1e-3
    elif nocal > 1e-2:
        return 1e-4
    elif nocal > 4e-3:
        return 5e-4
    else:
        return 5e-5


class QMatrix(nn.Module):
    def __init__(self, num_heads, head_dim):
        super().__init__()
        eye = torch.eye(head_dim).unsqueeze(0).repeat(num_heads, 1, 1)
        self.M = nn.Parameter(eye.clone())

    def apply_q(self, q):
        return torch.einsum("bshd,hde->bshe", q, self.M)

    def apply_k(self, k):
        M_inv = torch.linalg.inv(self.M)
        return torch.einsum("bshd,hed->bshe", k, M_inv)

    def reg_loss(self):
        M_inv = torch.linalg.inv(self.M)
        return M_inv.pow(2).mean()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--code-root", type=str, required=True)
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--n-gpus", type=int, default=2)
    p.add_argument("--model-dir", type=str, required=True)
    p.add_argument("--wan-src", type=str, required=True)
    p.add_argument("--ctx-dir", type=str, required=True)
    p.add_argument("--x0-dir", type=str, required=True)
    p.add_argument("--perm-dir", type=str, required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--n-train-steps", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--n-train-prompts", type=int, default=512)
    p.add_argument("--eval-interval", type=int, default=50)
    p.add_argument("--n-held-t", type=int, default=50)
    p.add_argument("--n-held-per-t", type=int, default=2)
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


def normalized_mse(x, y, eps=1e-6):
    return ((x - y) ** 2).sum() / ((y ** 2).sum() + eps)


@torch.no_grad()
def compute_qkv(x_bf16, model, layer_idx):
    sa = model.blocks[layer_idx].self_attn
    b, s = x_bf16.shape[:2]
    q = sa.norm_q(sa.q(x_bf16)).view(b, s, NH, HD)
    k = sa.norm_k(sa.k(x_bf16)).view(b, s, NH, HD)
    v = sa.v(x_bf16).view(b, s, NH, HD)
    return q.detach().float().contiguous(), k.detach().float().contiguous(), v.detach().float().contiguous()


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
    return out


def append_jsonl(path: Path, rec: dict):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def atomic_torch_save(obj, path: Path):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def main():
    args = parse_args()
    sys.path.insert(0, args.code_root)
    from rope_qk_calib import (
        apply_pair_permutation,
        build_wan_freqs,
        wan_rope_apply,
        DenseInvertibleTransform,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rank = args.rank
    per_gpu = (N_LAYERS + args.n_gpus - 1) // args.n_gpus
    start = rank * per_gpu
    end = min(start + per_gpu, N_LAYERS)
    my_layers = list(range(start, end))
    if not my_layers:
        return

    res_path = out_dir / f"results_rank{rank}.json"
    if res_path.exists() and all((out_dir / f"L{l}_params.pt").exists() for l in my_layers):
        print(f"[p2 gpu{rank}] already complete for layers {my_layers}", flush=True)
        return

    metrics_path = out_dir / f"metrics_rank{rank}.jsonl"
    ckpt_path = out_dir / f"resume_state_rank{rank}.pt"

    attn_kernel, _ = load_attn_kernel(args.code_root)
    freqs = build_wan_freqs(HD, 1024, device=DEV)

    @torch.no_grad()
    def teacher_full(q, k, v):
        qr = wan_rope_apply(q, GRID, freqs).transpose(1, 2).to(torch.bfloat16).contiguous()
        kr = wan_rope_apply(k, GRID, freqs).transpose(1, 2).to(torch.bfloat16).contiguous()
        vh = v.transpose(1, 2).to(torch.bfloat16).contiguous()
        return F.scaled_dot_product_attention(qr, kr, vh, scale=SM).float()

    def _xform_qk_post_rope(q, k, qmat_l, perm_l):
        # Exact post-RoPE order: perm -> RoPE -> M_q / M_q^{-T}
        q_perm = apply_pair_permutation(q, perm_l)
        k_perm = apply_pair_permutation(k, perm_l)
        q_rope = wan_rope_apply(q_perm, GRID, freqs, perm_l)
        k_rope = wan_rope_apply(k_perm, GRID, freqs, perm_l)
        qr = qmat_l.apply_q(q_rope).transpose(1, 2).to(torch.bfloat16)
        kr = qmat_l.apply_k(k_rope).transpose(1, 2).to(torch.bfloat16)
        return qr, kr

    def student_full(q, k, v, qmat_l, perm_l, vmat_l):
        qr, kr = torch.utils.checkpoint.checkpoint(
            _xform_qk_post_rope, q, k, qmat_l, perm_l, use_reentrant=False
        )
        vh = v.transpose(1, 2)
        if vmat_l is not None:
            vh = vmat_l.apply_v(vh)
        vh = vh.to(torch.bfloat16).contiguous()
        out = attn_kernel(qr.contiguous(), kr.contiguous(), vh, False, SM, True, False, False, True)
        if vmat_l is not None:
            return vmat_l.apply_inv(out.float())
        return out.float()

    @torch.no_grad()
    def student_eval(q, k, v, qmat_l, perm_l, vmat_l):
        q_perm = apply_pair_permutation(q, perm_l)
        k_perm = apply_pair_permutation(k, perm_l)
        q_rope = wan_rope_apply(q_perm, GRID, freqs, perm_l)
        k_rope = wan_rope_apply(k_perm, GRID, freqs, perm_l)
        qr = qmat_l.apply_q(q_rope).transpose(1, 2).to(torch.bfloat16).contiguous()
        kr = qmat_l.apply_k(k_rope).transpose(1, 2).to(torch.bfloat16).contiguous()
        vh = v.transpose(1, 2)
        if vmat_l is not None:
            vh = vmat_l.apply_v(vh)
        vh = vh.to(torch.bfloat16).contiguous()
        out = attn_kernel(qr, kr, vh, False, SM, True, False, False, True)
        if vmat_l is not None:
            return vmat_l.apply_inv(out.float())
        return out.float()

    print(f"[p2 gpu{rank}] loading Wan1.3B (layers {my_layers}) ...", flush=True)
    model = load_model(args.wan_src, args.model_dir)

    caps = {}
    my_layer_set = set(my_layers)
    def _mk(li):
        def h(m, a, kw):
            if li in my_layer_set:
                caps[li] = a[0].detach().half().cpu()
        return h
    for l in range(N_LAYERS):
        model.blocks[l].self_attn.register_forward_pre_hook(_mk(l), with_kwargs=True)

    meta = json.loads(Path(args.ctx_dir, "meta.json").read_text(encoding="utf-8"))
    n_tr = min(args.n_train_prompts, int(meta["n_train"]))
    n_hd = int(meta["n_held"])
    print(f"[p2 gpu{rank}] loading train={n_tr} and disjoint held={n_hd} clean x0+ctx ...", flush=True)
    x0_tr = {i: torch.load(Path(args.x0_dir) / f"train_{i}.pt", map_location="cpu") for i in range(n_tr)}
    ctx_tr = {i: torch.load(Path(args.ctx_dir) / f"train_{i}.pt", map_location="cpu") for i in range(n_tr)}
    x0_hd = {i: torch.load(Path(args.x0_dir) / f"held_{i}.pt", map_location="cpu") for i in range(n_hd)}
    ctx_hd = {i: torch.load(Path(args.ctx_dir) / f"held_{i}.pt", map_location="cpu") for i in range(n_hd)}

    perms = {}
    for l in my_layers:
        ck = torch.load(Path(args.perm_dir) / f"L{l}_params.pt", map_location=DEV)
        perms[l] = ck["perm"].to(DEV)
    print(f"[p2 gpu{rank}] loaded fresh Phase-1 perm from {args.perm_dir}", flush=True)

    from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
    _sched = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1, use_dynamic_shifting=False)
    _sched.set_timesteps(SAMPLING_STEPS, device="cpu", shift=SHIFT)
    all_ts = _sched.timesteps.tolist()
    if args.n_held_t >= len(all_ts):
        held_ts = list(all_ts)
    else:
        idx = [round(i * (len(all_ts) - 1) / (args.n_held_t - 1)) for i in range(args.n_held_t)]
        held_ts = [all_ts[i] for i in idx]

    # Deterministic 100-sample disjoint held plan (50 t x 2 held prompts)
    held_plan = []
    hi = 0
    for ti, t_val in enumerate(held_ts):
        for pj in range(args.n_held_per_t):
            pi = (ti * args.n_held_per_t + pj) % n_hd
            held_plan.append((pi, float(t_val), 15000 + hi))
            hi += 1
    n_ev = len(held_plan)
    print(f"[p2 gpu{rank}] disjoint held plan: {len(held_ts)} t x {args.n_held_per_t} = {n_ev} samples (from held_0..{n_hd-1})", flush=True)

    class _IdQ(nn.Module):
        def apply_q(self, q):
            return q
        def apply_k(self, k):
            return k

    id_qmat = _IdQ()
    id_perm = torch.arange(PP, device=DEV)

    qmat = {l: QMatrix(NH, HD).to(DEV) for l in my_layers}
    vmat = {l: DenseInvertibleTransform(NH, HD).to(DEV) for l in my_layers}

    @torch.no_grad()
    def eval_held_online(qmat_d, vmat_d, also_baselines=False):
        losses = {l: 0.0 for l in my_layers}
        nocal_l = {l: 0.0 for l in my_layers} if also_baselines else None
        perm_l = {l: 0.0 for l in my_layers} if also_baselines else None
        for idx_h, (pi, t_val, nseed) in enumerate(held_plan):
            cap = do_forward_at(pi, t_val, nseed, x0_hd, ctx_hd, model, caps, my_layers)
            for l in my_layers:
                x_bf16 = cap[l].to(device=DEV, dtype=torch.bfloat16)
                q, k, v = compute_qkv(x_bf16, model, l)
                tgt = teacher_full(q, k, v)
                so = student_eval(q, k, v, qmat_d[l], perms[l], vmat_d[l])
                losses[l] += normalized_mse(so, tgt).item()
                if also_baselines:
                    so_nc = student_eval(q, k, v, id_qmat, id_perm, None)
                    nocal_l[l] += normalized_mse(so_nc, tgt).item()
                    so_pm = student_eval(q, k, v, id_qmat, perms[l], None)
                    perm_l[l] += normalized_mse(so_pm, tgt).item()
                    del so_nc, so_pm
                del x_bf16, q, k, v, tgt, so
            del cap
            if (idx_h + 1) % 25 == 0:
                torch.cuda.empty_cache()
        torch.cuda.empty_cache()
        cur_avg = {l: v / n_ev for l, v in losses.items()}
        if also_baselines:
            return (
                cur_avg,
                {l: v / n_ev for l, v in nocal_l.items()},
                {l: v / n_ev for l, v in perm_l.items()},
            )
        return cur_avg

    t0 = time.time()
    start_step = 0
    if ckpt_path.exists():
        print(f"[p2 gpu{rank}] resuming from {ckpt_path} ...", flush=True)
        ck = torch.load(ckpt_path, map_location="cpu")
        nocal_losses = ck["nocal_losses"]
        perm_only_losses = ck["perm_only_losses"]
        layer_lrs = ck["layer_lrs"]
        best_held = ck["best_held"]
        best_qmat_M = {l: ck["best_qmat_M"][l].to(DEV) for l in my_layers}
        best_vmat_M = {l: ck["best_vmat_M"][l].to(DEV) for l in my_layers}
        train_sum = ck["train_sum"]
        start_step = int(ck["step"])
        for l in my_layers:
            qmat[l].M.data.copy_(ck["cur_qmat_M"][l].to(DEV))
            vmat[l].M.data.copy_(ck["cur_vmat_M"][l].to(DEV))
    else:
        print(f"[p2 gpu{rank}] running single-pass init eval (nocal + perm + init_held) ...", flush=True)
        init_held, nocal_losses, perm_only_losses = eval_held_online(qmat, vmat, also_baselines=True)
        layer_lrs = {l: get_layer_lr(nocal_losses[l]) for l in my_layers}
        best_held = {l: init_held[l] for l in my_layers}
        best_qmat_M = {l: qmat[l].M.detach().clone() for l in my_layers}
        best_vmat_M = {l: vmat[l].M.detach().clone() for l in my_layers}
        train_sum = {l: 0.0 for l in my_layers}

        for l in my_layers:
            print(
                f"[p2 gpu{rank}]   L{l:<2} nocal={nocal_losses[l]:.4e}  "
                f"perm={perm_only_losses[l]:.4e} ({(perm_only_losses[l]/nocal_losses[l]-1)*100:+.1f}%)  "
                f"lr={layer_lrs[l]:.0e}",
                flush=True,
            )
        append_jsonl(metrics_path, {
            "ts": time.time(),
            "event": "eval",
            "rank": rank,
            "step": 0,
            "total_steps": args.n_train_steps,
            "elapsed_s": round(time.time() - t0, 1),
            "layer_lrs": {str(l): layer_lrs[l] for l in my_layers},
            "nocal": {str(l): nocal_losses[l] for l in my_layers},
            "perm_only": {str(l): perm_only_losses[l] for l in my_layers},
            "held": {str(l): init_held[l] for l in my_layers},
            "best": {str(l): best_held[l] for l in my_layers},
        })

    opt_q = {l: torch.optim.Adam(qmat[l].parameters(), lr=layer_lrs[l]) for l in my_layers}
    opt_v = {l: torch.optim.Adam(vmat[l].parameters(), lr=layer_lrs[l]) for l in my_layers}
    sched_q = {l: torch.optim.lr_scheduler.CosineAnnealingLR(opt_q[l], T_max=args.n_train_steps) for l in my_layers}
    sched_v = {l: torch.optim.lr_scheduler.CosineAnnealingLR(opt_v[l], T_max=args.n_train_steps) for l in my_layers}

    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu")
        for l in my_layers:
            opt_q[l].load_state_dict(ck["opt_q"][l])
            opt_v[l].load_state_dict(ck["opt_v"][l])
            sched_q[l].load_state_dict(ck["sched_q"][l])
            sched_v[l].load_state_dict(ck["sched_v"][l])
        train_rng = random.Random()
        train_rng.setstate(ck["rng_state"])
        del ck
        print(f"[p2 gpu{rank}] resumed at step {start_step}/{args.n_train_steps}", flush=True)
    else:
        train_rng = random.Random(100 + rank)

    B = args.batch_size
    n_t = len(all_ts)
    t_bin_edges = [round(i * n_t / B) for i in range(B + 1)]
    def sample_batch_t(rng):
        return [all_ts[rng.randrange(t_bin_edges[b], t_bin_edges[b + 1])] for b in range(B)]

    print(
        f"\n[p2 gpu{rank}] training steps {start_step+1}..{args.n_train_steps} "
        f"(batch_size={B}, n_train_prompts={n_tr}, vram={torch.cuda.memory_allocated()/1e9:.1f} GB)",
        flush=True,
    )

    for step in range(start_step + 1, args.n_train_steps + 1):
        t_step = time.time()
        batch_ts = sample_batch_t(train_rng)
        batch_pis = [train_rng.randrange(n_tr) for _ in range(B)]

        for l in my_layers:
            opt_q[l].zero_grad()
            opt_v[l].zero_grad()

        batch_loss_sum = {l: 0.0 for l in my_layers}
        for bi in range(B):
            t_val = float(batch_ts[bi])
            pi = batch_pis[bi]
            seed = 80000 + rank * 100000 + step * B + bi
            cap = do_forward_at(pi, t_val, seed, x0_tr, ctx_tr, model, caps, my_layers)
            for l in my_layers:
                with torch.no_grad():
                    q, k, v = compute_qkv(cap[l].to(device=DEV, dtype=torch.bfloat16), model, l)
                    tgt = teacher_full(q, k, v)
                so = student_full(q, k, v, qmat[l], perms[l], vmat[l])
                out_loss = normalized_mse(so, tgt) / B
                reg = (1e-4 * qmat[l].reg_loss() + 1e-4 * vmat[l].reg_loss()) / B
                (out_loss + reg).backward()
                batch_loss_sum[l] += out_loss.item() * B
                del q, k, v, tgt, so, out_loss, reg
            del cap
            if (bi + 1) % 4 == 0:
                torch.cuda.empty_cache()

        for l in my_layers:
            opt_q[l].step()
            opt_v[l].step()
            sched_q[l].step()
            sched_v[l].step()
            train_sum[l] += batch_loss_sum[l] / B

        step_dt = time.time() - t_step
        step_losses = {str(l): round(batch_loss_sum[l] / B, 6) for l in my_layers}
        mean_step_loss = sum(batch_loss_sum.values()) / (B * len(my_layers))
        append_jsonl(metrics_path, {
            "ts": time.time(),
            "event": "step",
            "rank": rank,
            "step": step,
            "total_steps": args.n_train_steps,
            "step_s": round(step_dt, 2),
            "elapsed_s": round(time.time() - t0, 1),
            "mean_train_loss": round(mean_step_loss, 6),
            "train_loss": step_losses,
            "lr_first": sched_q[my_layers[0]].get_last_lr()[0],
            "vram_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
        })

        if step % 10 == 0 or step == 1:
            print(
                f"[p2 gpu{rank}] step {step:>3}/{args.n_train_steps}  "
                f"mean_train={mean_step_loss:.4e}  step_s={step_dt:.1f}s  "
                f"elapsed={time.time()-t0:.0f}s",
                flush=True,
            )

        if step % args.eval_interval == 0 or step == args.n_train_steps:
            held = eval_held_online(qmat, vmat, also_baselines=False)
            for l in my_layers:
                if held[l] < best_held[l]:
                    best_held[l] = held[l]
                    best_qmat_M[l] = qmat[l].M.detach().clone()
                    best_vmat_M[l] = vmat[l].M.detach().clone()
            append_jsonl(metrics_path, {
                "ts": time.time(),
                "event": "eval",
                "rank": rank,
                "step": step,
                "total_steps": args.n_train_steps,
                "elapsed_s": round(time.time() - t0, 1),
                "held": {str(l): held[l] for l in my_layers},
                "best": {str(l): best_held[l] for l in my_layers},
                "nocal": {str(l): nocal_losses[l] for l in my_layers},
                "perm_only": {str(l): perm_only_losses[l] for l in my_layers},
            })
            # Atomic resumable checkpoint
            atomic_torch_save({
                "step": step,
                "nocal_losses": nocal_losses,
                "perm_only_losses": perm_only_losses,
                "layer_lrs": layer_lrs,
                "best_held": best_held,
                "best_qmat_M": {l: best_qmat_M[l].cpu() for l in my_layers},
                "best_vmat_M": {l: best_vmat_M[l].cpu() for l in my_layers},
                "cur_qmat_M": {l: qmat[l].M.detach().cpu() for l in my_layers},
                "cur_vmat_M": {l: vmat[l].M.detach().cpu() for l in my_layers},
                "opt_q": {l: opt_q[l].state_dict() for l in my_layers},
                "opt_v": {l: opt_v[l].state_dict() for l in my_layers},
                "sched_q": {l: sched_q[l].state_dict() for l in my_layers},
                "sched_v": {l: sched_v[l].state_dict() for l in my_layers},
                "train_sum": train_sum,
                "rng_state": train_rng.getstate(),
            }, ckpt_path)

            mean_red = sum((best_held[l] / nocal_losses[l] - 1) * 100 for l in my_layers) / len(my_layers)
            print(
                f"[p2 gpu{rank}] EVAL step {step:>3}: mean_best_red={mean_red:+.2f}%  "
                f"L{my_layers[0]} held={held[my_layers[0]]:.4e} best={best_held[my_layers[0]]:.4e}  "
                f"{time.time()-t0:.0f}s",
                flush=True,
            )

    # Save final best weights in exact fp4v8 schema with post_rope tag
    results = {}
    for l in my_layers:
        red_final = (best_held[l] / nocal_losses[l] - 1) * 100
        red_perm = (perm_only_losses[l] / nocal_losses[l] - 1) * 100
        red_extra = (best_held[l] / perm_only_losses[l] - 1) * 100
        results[str(l)] = {
            "nocal": nocal_losses[l],
            "perm_only": perm_only_losses[l],
            "final": best_held[l],
            "reduction_pct": red_final,
            "perm_gain_pct": red_perm,
            "qv_extra_pct": red_extra,
            "lr": layer_lrs[l],
            "qk_matrix_position": "post_rope",
        }
        atomic_torch_save({
            "perm": perms[l].cpu(),
            "qmat_M": best_qmat_M[l].cpu(),
            "vmat_M": best_vmat_M[l].cpu(),
            "qk_matrix_position": "post_rope",
            "held_disjoint": True,
            "n_train_prompts": n_tr,
            "n_held_prompts": n_hd,
        }, out_dir / f"L{l}_params.pt")
        print(
            f"[p2 gpu{rank}] FINAL L{l:<2} nocal={nocal_losses[l]:.4e}  "
            f"perm={perm_only_losses[l]:.4e} ({red_perm:+.1f}%)  "
            f"final={best_held[l]:.4e} ({red_final:+.1f}%)  [qv {red_extra:+.1f}%]",
            flush=True,
        )

    tmp_res = res_path.with_suffix(".tmp")
    tmp_res.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    tmp_res.replace(res_path)
    # Remove bulky resume checkpoint once final weights and results are safely saved
    if ckpt_path.exists():
        ckpt_path.unlink()
    print(f"[p2 gpu{rank}] DONE total={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
