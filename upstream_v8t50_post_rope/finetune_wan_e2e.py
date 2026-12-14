"""End-to-end KD finetune of v8-t50 (perm + M_q + M_v) on real teacher trajectories.

Motivation: per-layer v8-t50 minimizes each layer's attention-output MSE at
forward-noised points. But at inference the 30 layers run in series over a
50-step denoise trajectory, so FP4 error compounds. Here we:
  - Freeze the model; keep perm fixed; init M_q/M_v from v8-t50.
  - Patch ALL 30 self_attn to the differentiable FP4+cal student path.
  - Distill the FP4 student's full-model output to the bf16 teacher output at
    REAL trajectory points (precomputed by precompute_wan_traj.py) — both the
    conditional and null-context branches.
  - Jointly update every layer's M_q/M_v with one Adam so layers co-adapt to
    cancel accumulated error. KD loss = normalized_mse on the DiT output.

Full-model backprop over seq=29120 uses block-granularity gradient checkpointing.
Save format matches eval_wan_gen `fp4v8` mode: {perm, qmat_M, vmat_M}.

Usage:
  bash run_e2e_sweep.sh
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
    apply_pair_permutation,
    build_wan_freqs,
    wan_rope_apply,
    DenseInvertibleTransform,
)

GRID = (20, 28, 52)
SEQ = GRID[0] * GRID[1] * GRID[2]
NH, HD = 12, 128
PP = HD // 2
N_LAYERS = 30
SM = 1.0 / math.sqrt(HD)
DEV = "cuda"

# Mutable state shared with patched forwards: teacher (bf16 SDPA) vs student (FP4).
STATE = {"teacher": False}


class QMatrix(nn.Module):
    """v8-style per-head dense M_q; M_k = M_q^{-T} (exact Q·K preservation)."""
    def __init__(self, num_heads, head_dim):
        super().__init__()
        eye = torch.eye(head_dim).unsqueeze(0).repeat(num_heads, 1, 1)
        self.M = nn.Parameter(eye.clone())


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--model-dir", type=str, required=True)
    p.add_argument("--wan-src", type=str, required=True)
    p.add_argument("--init-dir", type=str, default="/tmp/wan13_v8t50")
    p.add_argument("--traj-dir", type=str, default="/tmp/wan_traj")
    p.add_argument("--out-dir", type=str, default="/tmp/wan13_v8t50_e2e")
    p.add_argument("--n-train-steps", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--eval-interval", type=int, default=20)
    p.add_argument("--n-held-prompts", type=int, default=8,
                   help="Trajectory prompts (highest pi) reserved for held eval")
    p.add_argument("--window-size", type=int, default=32,
                   help="Trajectories held in RAM at once (windowed loading)")
    p.add_argument("--window-steps", type=int, default=25,
                   help="Train steps per window before rotating to next trajectories")
    p.add_argument("--reg", type=float, default=1e-4)
    # Mosaic-targeted KD: late-step emphasis + high-frequency loss term
    p.add_argument("--late-alpha", type=float, default=8.0,
                   help="Late-step weight: w(s)=1+alpha*(s/(S-1))^gamma")
    p.add_argument("--late-gamma", type=float, default=3.0)
    p.add_argument("--hf-weight", type=float, default=1.0,
                   help="Weight of high-frequency (Laplacian-band) KD term")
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


def high_pass(x):
    """Spatial high-frequency component of [C, F, H, W] (x - 4x4 low-pass)."""
    C, Fr, H, W = x.shape
    xx = x.reshape(C * Fr, 1, H, W)
    low = F.interpolate(F.avg_pool2d(xx, 4, 4), size=(H, W), mode="nearest")
    return (xx - low).reshape(C, Fr, H, W)


def kd_loss(out, tgt, hf_w):
    """KD = full normalized-MSE + hf_w * high-frequency normalized-MSE (mosaic band)."""
    l = normalized_mse(out, tgt)
    if hf_w > 0:
        l = l + hf_w * normalized_mse(high_pass(out), high_pass(tgt))
    return l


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
    model.requires_grad_(False)
    return model


def make_student_forward(orig_forward, qmat, vmat, perm, freqs, attn_kernel, qk_matrix_position="pre_rope"):
    """Differentiable FP4+cal self_attn.forward; teacher branch calls orig."""
    if qk_matrix_position not in ("pre_rope", "post_rope"):
        raise ValueError(f"Unsupported qk_matrix_position: {qk_matrix_position!r}")
    def _fwd(self, x, seq_lens, grid_sizes, freqs_arg):
        if STATE["teacher"]:
            return orig_forward(x, seq_lens, grid_sizes, freqs_arg)

        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim
        q = self.norm_q(self.q(x)).view(b, s, n, d).float()
        k = self.norm_k(self.k(x)).view(b, s, n, d).float()
        v = self.v(x).view(b, s, n, d).float()

        M_q = qmat.M
        M_q_inv = torch.linalg.inv(M_q)          # current M each fwd (M is training)
        q = apply_pair_permutation(q, perm)
        k = apply_pair_permutation(k, perm)
        if qk_matrix_position == "post_rope":
            q = wan_rope_apply(q, GRID, freqs, perm)
            k = wan_rope_apply(k, GRID, freqs, perm)
            qr = torch.einsum("bshd,hde->bshe", q, M_q).transpose(1, 2).to(torch.bfloat16).contiguous()
            kr = torch.einsum("bshd,hed->bshe", k, M_q_inv).transpose(1, 2).to(torch.bfloat16).contiguous()
        else:
            q = torch.einsum("bshd,hde->bshe", q, M_q)
            k = torch.einsum("bshd,hed->bshe", k, M_q_inv)   # k @ M_q^{-T}
            qr = wan_rope_apply(q, GRID, freqs, perm).transpose(1, 2).to(torch.bfloat16).contiguous()
            kr = wan_rope_apply(k, GRID, freqs, perm).transpose(1, 2).to(torch.bfloat16).contiguous()

        vh = v.transpose(1, 2)                   # [b, n, s, d]
        vh = vmat.apply_v(vh)
        vh = vh.to(torch.bfloat16).contiguous()
        out = attn_kernel(qr, kr, vh, False, SM, True, False, False, True)
        out = vmat.apply_inv(out.float())
        x = out.transpose(1, 2).flatten(2).to(torch.bfloat16)
        return self.o(x)
    return _fwd


def make_block_forward(orig_block_forward):
    """Gradient-checkpoint the block during the student (grad) pass."""
    def _fwd(self, x, e, seq_lens, grid_sizes, freqs, context, context_lens):
        args = (x, e, seq_lens, grid_sizes, freqs, context, context_lens)
        if (not STATE["teacher"]) and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(
                orig_block_forward, *args, use_reentrant=False)
        return orig_block_forward(*args)
    return _fwd


def main():
    args = parse_args()
    rank = args.rank
    os.makedirs(args.out_dir, exist_ok=True)

    attn_kernel = load_attn_kernel()
    freqs = build_wan_freqs(HD, 1024, device=DEV)
    model = load_model(args.wan_src, args.model_dir)
    print(f"[gpu{rank}] model loaded (frozen), lr={args.lr}", flush=True)

    # Per-layer trainable M_q / M_v, init from v8-t50; perm fixed.
    qmats, vmats, perms, positions = {}, {}, {}, {}
    for l in range(N_LAYERS):
        ck = torch.load(f"{args.init_dir}/L{l}_params.pt", map_location=DEV)
        qm = QMatrix(NH, HD).to(DEV); qm.M.data = ck["qmat_M"].to(DEV)
        vm = DenseInvertibleTransform(NH, HD).to(DEV); vm.M.data = ck["vmat_M"].to(DEV)
        qmats[l], vmats[l], perms[l] = qm, vm, ck["perm"].to(DEV)
        positions[l] = ck.get("qk_matrix_position", "pre_rope")
    print(f"[gpu{rank}] init M_q/M_v from {args.init_dir}", flush=True)

    # Patch self_attn (student) + block (grad ckpt)
    for l in range(N_LAYERS):
        blk = model.blocks[l]
        sa = blk.self_attn
        orig_sa = types.MethodType(type(sa).forward, sa)
        sa.forward = types.MethodType(
            make_student_forward(orig_sa, qmats[l], vmats[l], perms[l],
                                 freqs, attn_kernel, positions[l]), sa)
        orig_blk = types.MethodType(type(blk).forward, blk)
        blk.forward = types.MethodType(make_block_forward(orig_blk), blk)

    params = []
    for l in range(N_LAYERS):
        params += list(qmats[l].parameters()) + list(vmats[l].parameters())
    opt = torch.optim.Adam(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.n_train_steps)

    # ---- Trajectory manifest (windowed loading: files stay on disk) ----
    traj_files = sorted(
        [f for f in os.listdir(args.traj_dir) if f.startswith("traj_")],
        key=lambda f: int(f.split("_")[1].split(".")[0]))
    if not traj_files:
        raise FileNotFoundError(f"no traj_*.pt in {args.traj_dir}")
    pis = [int(f.split("_")[1].split(".")[0]) for f in traj_files]
    held_pis = sorted(pis)[-args.n_held_prompts:]
    train_pis = [pi for pi in pis if pi not in set(held_pis)]

    def load_traj(pi):
        return torch.load(f"{args.traj_dir}/traj_{pi}.pt", map_location="cpu")

    # Held trajectories are small enough to keep resident.
    held_trajs = {pi: load_traj(pi) for pi in held_pis}
    S = held_trajs[held_pis[0]]["t"].shape[0]   # steps per trajectory
    print(f"[gpu{rank}] traj: {len(pis)} prompts, train={len(train_pis)}, "
          f"held={held_pis}, window={args.window_size}", flush=True)

    def run_student(d, s, br):
        x_t = d["x_t"][s].to(DEV, torch.float32)
        t = d["t"][s].item()
        if br == 0:
            ctx = d["ctx"].to(DEV, torch.bfloat16); tgt = d["v_cond"][s]
        else:
            ctx = d["ctx_null"].to(DEV, torch.bfloat16); tgt = d["v_uncond"][s]
        out = model([x_t], t=torch.tensor([t], device=DEV),
                    context=[ctx], seq_len=SEQ)[0]
        return out, tgt.to(DEV, torch.float32)

    # Held eval: fixed stratified subset across held prompts × steps × branches.
    _held_all = [(pi, s, br) for pi in held_pis for s in range(S) for br in (0, 1)]
    _held_all.sort(key=lambda x: (x[1], x[0], x[2]))
    n_held_eval = min(16, len(_held_all))
    idx = [round(i * (len(_held_all) - 1) / (n_held_eval - 1))
           for i in range(n_held_eval)]
    held_pool = [_held_all[i] for i in idx]

    # Late-step weights w(s): small-t (late) steps dominate the residual error.
    step_w = [1.0 + args.late_alpha * (s / (S - 1)) ** args.late_gamma
              for s in range(S)]

    @torch.no_grad()
    def eval_held():
        """Return (plain_KD, weighted_KD). Best selection uses weighted (mosaic)."""
        STATE["teacher"] = False
        plain = 0.0; wsum = 0.0; wloss = 0.0
        for (pi, s, br) in held_pool:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out, tgt = run_student(held_trajs[pi], s, br)
            out = out.float()
            plain += normalized_mse(out, tgt).item()
            wloss += step_w[s] * kd_loss(out, tgt, args.hf_weight).item()
            wsum += step_w[s]
            del out, tgt
        torch.cuda.empty_cache()
        return plain / len(held_pool), wloss / wsum

    best_plain, best = eval_held()
    best_state = {l: (qmats[l].M.detach().clone(), vmats[l].M.detach().clone())
                  for l in range(N_LAYERS)}
    print(f"[gpu{rank}] init held: plainKD={best_plain:.4e}  weightedKD={best:.4e}",
          flush=True)

    B = args.batch_size
    rng = random.Random(1000 + rank)
    all_steps = list(range(S))

    def train_one_step(win, win_pis):
        opt.zero_grad()
        STATE["teacher"] = False
        batch_loss = 0.0
        # Importance-sample steps toward late (small-t) steps
        steps = rng.choices(all_steps, weights=step_w, k=B)
        for bi in range(B):
            s = steps[bi]
            pi = rng.choice(win_pis)
            br = rng.randrange(2)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out, tgt = run_student(win[pi], s, br)
                loss = kd_loss(out.float(), tgt, args.hf_weight) / B
            loss.backward()
            batch_loss += loss.item() * B
            del out, tgt, loss
            torch.cuda.empty_cache()
        if args.reg > 0:
            reg = 0.0
            for l in range(N_LAYERS):
                reg = reg + vmats[l].reg_loss() + torch.linalg.inv(qmats[l].M).pow(2).mean()
            (args.reg * reg).backward()
            del reg
        opt.step(); sched.step()
        return batch_loss / B

    t0 = time.time()
    train_sum = 0.0
    step = 0
    win_order = list(train_pis); rng.shuffle(win_order)
    wi = 0
    while step < args.n_train_steps:
        # Load next window of trajectories into RAM
        win_pis = win_order[wi:wi + args.window_size]
        if len(win_pis) < args.window_size:                 # wrap around
            rng.shuffle(win_order); wi = 0
            win_pis = win_order[:args.window_size]
        wi += args.window_size
        win = {pi: load_traj(pi) for pi in win_pis}

        for _ in range(args.window_steps):
            if step >= args.n_train_steps:
                break
            step += 1
            train_sum += train_one_step(win, win_pis)
            if step % args.eval_interval == 0 or step == args.n_train_steps:
                plain, held = eval_held()
                if held < best:
                    best = held; best_plain = plain
                    best_state = {l: (qmats[l].M.detach().clone(),
                                      vmats[l].M.detach().clone())
                                  for l in range(N_LAYERS)}
                print(f"[gpu{rank}] step {step:>3}  train={train_sum/step:.4e}  "
                      f"plainKD={plain:.4e}  weightedKD={held:.4e}  best={best:.4e}  "
                      f"lr={sched.get_last_lr()[0]:.2e}  {time.time()-t0:.0f}s",
                      flush=True)
        del win
        gc.collect()

    # Save best (fp4v8-compatible schema)
    for l in range(N_LAYERS):
        qM, vM = best_state[l]
        torch.save({"perm": perms[l].cpu(), "qmat_M": qM.cpu(), "vmat_M": vM.cpu(),
                    "qk_matrix_position": positions[l]},
                   f"{args.out_dir}/L{l}_params.pt")
    json.dump({"lr": args.lr, "best_weighted_held": best, "best_plain_held": best_plain,
               "n_train_steps": args.n_train_steps,
               "n_train_prompts": len(train_pis),
               "late_alpha": args.late_alpha, "late_gamma": args.late_gamma,
               "hf_weight": args.hf_weight},
              open(f"{args.out_dir}/summary_rank{rank}.json", "w"))
    print(f"[gpu{rank}] DONE best_weightedKD={best:.4e} best_plainKD={best_plain:.4e}  "
          f"total={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
