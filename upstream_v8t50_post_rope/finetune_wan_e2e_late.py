"""Late-step specialized QK transform: dedicated M_q for the last K denoise steps.

Diagnosis showed the residual mosaic lives in the late (small-t, low-noise)
denoise steps, and a SHARED M_q can't fix it without hurting early steps
(the earlier mosaic retrain diverged from that tug-of-war). Fix: freeze the
base e2e transforms and train a SEPARATE M_q that is used ONLY for the last K
steps, warm-started from the base M_q, optimized ONLY on late-step trajectory
points. No early-vs-late tug-of-war -> should improve where the shared retrain
failed. Zero inference overhead: at deploy, perm folds into each M_q
(M_q_fused = M_q @ P), and we just switch matrix by timestep (same single matmul).

QK is still preserved exactly: for the late group, K uses M_q_late^{-T}.

Save (fp4v8-compatible + late field):
  {perm, qmat_M (base, frozen), vmat_M (base, frozen), qmat_M_late, late_tail}

Usage:
  bash run_e2e_late.sh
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

STATE = {"teacher": False}


class QMatrix(nn.Module):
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
    p.add_argument("--init-dir", type=str, default="/tmp/wan13_v8t50_e2e_lr5e-5",
                   help="Base (frozen) e2e transforms to warm-start from")
    p.add_argument("--traj-dir", type=str, default="/tmp/wan_traj")
    p.add_argument("--out-dir", type=str, default="/tmp/wan13_v8t50_e2e_late")
    p.add_argument("--late-tail", type=int, default=6,
                   help="Number of last (small-t) denoise steps that use M_q_late")
    p.add_argument("--n-train-steps", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--eval-interval", type=int, default=20)
    p.add_argument("--n-held-prompts", type=int, default=8)
    p.add_argument("--window-size", type=int, default=32)
    p.add_argument("--window-steps", type=int, default=25)
    p.add_argument("--hf-weight", type=float, default=1.0)
    p.add_argument("--reg", type=float, default=1e-4)
    p.add_argument("--train-late-v", action="store_true",
                   help="Also train a late-step M_v (default: keep base M_v)")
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
    C, Fr, H, W = x.shape
    xx = x.reshape(C * Fr, 1, H, W)
    low = F.interpolate(F.avg_pool2d(xx, 4, 4), size=(H, W), mode="nearest")
    return (xx - low).reshape(C, Fr, H, W)


def kd_loss(out, tgt, hf_w):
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


def make_student_forward(orig_forward, qmat_late, vmat, perm, freqs, attn_kernel, qk_matrix_position="pre_rope"):
    """Student forward using the LATE M_q (trainable) + base M_v (frozen).
    Only invoked on late-step samples during training."""
    if qk_matrix_position not in ("pre_rope", "post_rope"):
        raise ValueError(f"Unsupported qk_matrix_position: {qk_matrix_position!r}")
    def _fwd(self, x, seq_lens, grid_sizes, freqs_arg):
        if STATE["teacher"]:
            return orig_forward(x, seq_lens, grid_sizes, freqs_arg)
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim
        q = self.norm_q(self.q(x)).view(b, s, n, d).float()
        k = self.norm_k(self.k(x)).view(b, s, n, d).float()
        v = self.v(x).view(b, s, n, d).float()
        M_q = qmat_late.M
        M_q_inv = torch.linalg.inv(M_q)
        q = apply_pair_permutation(q, perm)
        k = apply_pair_permutation(k, perm)
        if qk_matrix_position == "post_rope":
            q = wan_rope_apply(q, GRID, freqs, perm)
            k = wan_rope_apply(k, GRID, freqs, perm)
            qr = torch.einsum("bshd,hde->bshe", q, M_q).transpose(1, 2).to(torch.bfloat16).contiguous()
            kr = torch.einsum("bshd,hed->bshe", k, M_q_inv).transpose(1, 2).to(torch.bfloat16).contiguous()
        else:
            q = torch.einsum("bshd,hde->bshe", q, M_q)
            k = torch.einsum("bshd,hed->bshe", k, M_q_inv)
            qr = wan_rope_apply(q, GRID, freqs, perm).transpose(1, 2).to(torch.bfloat16).contiguous()
            kr = wan_rope_apply(k, GRID, freqs, perm).transpose(1, 2).to(torch.bfloat16).contiguous()
        vh = vmat.apply_v(v.transpose(1, 2)).to(torch.bfloat16).contiguous()
        out = attn_kernel(qr, kr, vh, False, SM, True, False, False, True)
        out = vmat.apply_inv(out.float())
        x = out.transpose(1, 2).flatten(2).to(torch.bfloat16)
        return self.o(x)
    return _fwd


def make_block_forward(orig_block_forward):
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
    print(f"[gpu{rank}] model loaded (frozen), lr={args.lr}, "
          f"late_tail={args.late_tail}", flush=True)

    # Base (frozen) transforms + trainable LATE M_q (warm-start from base M_q).
    base_q, base_v, perms, late_q, positions = {}, {}, {}, {}, {}
    for l in range(N_LAYERS):
        ck = torch.load(f"{args.init_dir}/L{l}_params.pt", map_location=DEV)
        base_q[l] = ck["qmat_M"].to(DEV)
        bv = DenseInvertibleTransform(NH, HD).to(DEV); bv.M.data = ck["vmat_M"].to(DEV)
        base_v[l] = bv
        perms[l] = ck["perm"].to(DEV)
        positions[l] = ck.get("qk_matrix_position", "pre_rope")
        # Prefer a Phase-1 late init (qmat_M_late) if present, else base M_q.
        late_init = ck["qmat_M_late"] if "qmat_M_late" in ck else ck["qmat_M"]
        lq = QMatrix(NH, HD).to(DEV); lq.M.data = late_init.to(DEV).clone()
        late_q[l] = lq
    # Late V: default reuse base (frozen); optionally trainable warm-started copy
    late_v = {}
    for l in range(N_LAYERS):
        if args.train_late_v:
            lv = DenseInvertibleTransform(NH, HD).to(DEV)
            lv.M.data = base_v[l].M.data.clone()
            late_v[l] = lv
        else:
            late_v[l] = base_v[l]
    print(f"[gpu{rank}] warm-started late M_q from base ({args.init_dir})", flush=True)

    for l in range(N_LAYERS):
        blk = model.blocks[l]; sa = blk.self_attn
        orig_sa = types.MethodType(type(sa).forward, sa)
        sa.forward = types.MethodType(
            make_student_forward(orig_sa, late_q[l], late_v[l], perms[l],
                                 freqs, attn_kernel, positions[l]), sa)
        orig_blk = types.MethodType(type(blk).forward, blk)
        blk.forward = types.MethodType(make_block_forward(orig_blk), blk)

    params = []
    for l in range(N_LAYERS):
        params += list(late_q[l].parameters())
        if args.train_late_v:
            params += list(late_v[l].parameters())
    opt = torch.optim.Adam(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.n_train_steps)

    # ---- Trajectory manifest (windowed loading) ----
    files = sorted([f for f in os.listdir(args.traj_dir) if f.startswith("traj_")],
                   key=lambda f: int(f.split("_")[1].split(".")[0]))
    if not files:
        raise FileNotFoundError(f"no traj_*.pt in {args.traj_dir}")
    pis = [int(f.split("_")[1].split(".")[0]) for f in files]
    held_pis = sorted(pis)[-args.n_held_prompts:]
    train_pis = [pi for pi in pis if pi not in set(held_pis)]

    def load_traj(pi):
        return torch.load(f"{args.traj_dir}/traj_{pi}.pt", map_location="cpu")

    held_trajs = {pi: load_traj(pi) for pi in held_pis}
    S = held_trajs[held_pis[0]]["t"].shape[0]
    late_lo = S - args.late_tail           # late steps: [late_lo, S)
    late_steps = list(range(late_lo, S))
    print(f"[gpu{rank}] traj: {len(pis)} prompts, train={len(train_pis)}, "
          f"held={held_pis}, late_steps={late_steps}", flush=True)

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

    # Held eval: only late-step samples (that's what late M_q affects)
    held_pool = [(pi, s, br) for pi in held_pis for s in late_steps for br in (0, 1)]
    _hr = random.Random(7); _hr.shuffle(held_pool)
    held_pool = held_pool[:min(16, len(held_pool))]

    @torch.no_grad()
    def eval_held():
        STATE["teacher"] = False
        plain = 0.0; wloss = 0.0
        for (pi, s, br) in held_pool:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out, tgt = run_student(held_trajs[pi], s, br)
            out = out.float()
            plain += normalized_mse(out, tgt).item()
            wloss += kd_loss(out, tgt, args.hf_weight).item()
            del out, tgt
        torch.cuda.empty_cache()
        return plain / len(held_pool), wloss / len(held_pool)

    best_plain, best = eval_held()
    def snapshot():
        return {l: (late_q[l].M.detach().clone(),
                    (late_v[l].M.detach().clone() if args.train_late_v else None))
                for l in range(N_LAYERS)}
    best_state = snapshot()
    print(f"[gpu{rank}] init (late-steps held): plainKD={best_plain:.4e}  "
          f"weightedKD={best:.4e}", flush=True)

    B = args.batch_size
    rng = random.Random(1000 + rank)

    def train_one_step(win, win_pis):
        opt.zero_grad()
        STATE["teacher"] = False
        batch_loss = 0.0
        for bi in range(B):
            s = rng.choice(late_steps)          # only late steps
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
                reg = reg + torch.linalg.inv(late_q[l].M).pow(2).mean()
                if args.train_late_v:
                    reg = reg + late_v[l].reg_loss()
            (args.reg * reg).backward()
            del reg
        opt.step(); sched.step()
        return batch_loss / B

    t0 = time.time(); train_sum = 0.0; step = 0
    win_order = list(train_pis); rng.shuffle(win_order); wi = 0
    while step < args.n_train_steps:
        win_pis = win_order[wi:wi + args.window_size]
        if len(win_pis) < args.window_size:
            rng.shuffle(win_order); wi = 0; win_pis = win_order[:args.window_size]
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
                    best = held; best_plain = plain; best_state = snapshot()
                print(f"[gpu{rank}] step {step:>3}  train={train_sum/step:.4e}  "
                      f"plainKD={plain:.4e}  weightedKD={held:.4e}  best={best:.4e}  "
                      f"lr={sched.get_last_lr()[0]:.2e}  {time.time()-t0:.0f}s",
                      flush=True)
        del win; gc.collect()

    # Save: base (frozen) + late M_q (best)
    for l in range(N_LAYERS):
        qM_late, vM_late = best_state[l]
        out = {"perm": perms[l].cpu(),
               "qmat_M": base_q[l].cpu(),
               "vmat_M": base_v[l].M.detach().cpu(),
               "qmat_M_late": qM_late.cpu(),
               "late_tail": args.late_tail,
               "qk_matrix_position": positions[l]}
        if args.train_late_v and vM_late is not None:
            out["vmat_M_late"] = vM_late.cpu()
        torch.save(out, f"{args.out_dir}/L{l}_params.pt")
    json.dump({"lr": args.lr, "late_tail": args.late_tail,
               "best_weighted_held": best, "best_plain_held": best_plain,
               "n_train_steps": args.n_train_steps, "hf_weight": args.hf_weight,
               "train_late_v": args.train_late_v},
              open(f"{args.out_dir}/summary_rank{rank}.json", "w"))
    print(f"[gpu{rank}] DONE best_weightedKD={best:.4e} best_plainKD={best_plain:.4e} "
          f"total={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
