"""Diagnose the residual mosaic artifact of the FP4+cal student.

Uses cached teacher trajectories (no re-sampling). Compares the e2e student's
full-model output to the teacher output at real trajectory points and localizes
the residual error along four axes:

  A. Per-timestep KD error       -> which denoise steps (t) dominate
  B. Spatial error heatmap       -> which latent patches (mosaic = localized)
  C. High-freq vs low-freq split -> is the residual high-freq (mosaic) or global
  D. Per-layer attn output error -> which layers' FP4 attention diverge most

Outputs printed tables + saves spatial heatmap PNG to --out-dir.

Usage:
  CUDA_VISIBLE_DEVICES=0 python diagnose_mosaic.py \
    --model-dir .../Wan2.1-T2V-1.3B --wan-src Wan2.1/wan \
    --cal-dir /tmp/wan13_v8t50_e2e_lr5e-5 --traj-dir /tmp/wan_traj \
    --n-prompts 4 --out-dir /tmp/mosaic_diag
"""

import argparse
import gc
import importlib
import importlib.util
import json
import math
import os
import sys
import types
import warnings

import numpy as np
import triton  # noqa: F401
import torch
import torch.nn as nn
import torch.nn.functional as F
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
    p.add_argument("--model-dir", required=True)
    p.add_argument("--wan-src", required=True)
    p.add_argument("--cal-dir", default="/tmp/wan13_v8t50_e2e_lr5e-5")
    p.add_argument("--traj-dir", default="/tmp/wan_traj")
    p.add_argument("--out-dir", default="/tmp/mosaic_diag")
    p.add_argument("--n-prompts", type=int, default=4)
    p.add_argument("--n-layer-points", type=int, default=6,
                   help="(prompt,step) points for per-layer measurement")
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
    if qk_matrix_position not in ("pre_rope", "post_rope"):
        raise ValueError(f"Unsupported qk_matrix_position: {qk_matrix_position!r}")
    def _fwd(self, x, seq_lens, grid_sizes, freqs_arg):
        if STATE["teacher"]:
            return orig_forward(x, seq_lens, grid_sizes, freqs_arg)
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim
        q = self.norm_q(self.q(x)).view(b, s, n, d).float()
        k = self.norm_k(self.k(x)).view(b, s, n, d).float()
        v = self.v(x).view(b, s, n, d).float()
        M_q = qmat.M; M_q_inv = torch.linalg.inv(M_q)
        q = apply_pair_permutation(q, perm); k = apply_pair_permutation(k, perm)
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


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    attn_kernel = load_attn_kernel()
    freqs = build_wan_freqs(HD, 1024, device=DEV)
    model = load_model(args.wan_src, args.model_dir)
    print("model loaded", flush=True)

    qmats, vmats, perms, positions = {}, {}, {}, {}
    for l in range(N_LAYERS):
        ck = torch.load(f"{args.cal_dir}/L{l}_params.pt", map_location=DEV)
        qm = QMatrix(NH, HD).to(DEV); qm.M.data = ck["qmat_M"].to(DEV)
        vm = DenseInvertibleTransform(NH, HD).to(DEV); vm.M.data = ck["vmat_M"].to(DEV)
        qmats[l], vmats[l], perms[l] = qm, vm, ck["perm"].to(DEV)
        positions[l] = ck.get("qk_matrix_position", "pre_rope")
    for l in range(N_LAYERS):
        sa = model.blocks[l].self_attn
        orig = types.MethodType(type(sa).forward, sa)
        sa.forward = types.MethodType(
            make_student_forward(orig, qmats[l], vmats[l], perms[l], freqs, attn_kernel, positions[l]), sa)
    print(f"student patched from {args.cal_dir}", flush=True)

    # Trajectory files (use highest pi = held during finetune)
    files = sorted([f for f in os.listdir(args.traj_dir) if f.startswith("traj_")],
                   key=lambda f: int(f.split("_")[1].split(".")[0]))
    pis = [int(f.split("_")[1].split(".")[0]) for f in files][-args.n_prompts:]
    print(f"diag prompts: {pis}", flush=True)

    @torch.no_grad()
    def student_out(x_t, t, ctx):
        STATE["teacher"] = False
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model([x_t], t=torch.tensor([t], device=DEV),
                         context=[ctx], seq_len=SEQ)[0].float()

    # ---- A/B/C: output-level error over steps, space, frequency ----
    d0 = torch.load(f"{args.traj_dir}/traj_{pis[0]}.pt", map_location="cpu")
    S = d0["t"].shape[0]
    C, Fr, Hh, Ww = d0["v_cond"].shape[1:]
    err_by_step = np.zeros(S)
    spatial_err = torch.zeros(Hh, Ww)          # accumulate (H,W) map
    hi_energy = 0.0; tot_energy = 0.0
    n_acc = 0
    for pi in pis:
        d = torch.load(f"{args.traj_dir}/traj_{pi}.pt", map_location="cpu")
        ctx = d["ctx"].to(DEV, torch.bfloat16)
        for s in range(S):
            x_t = d["x_t"][s].to(DEV, torch.float32)
            t = d["t"][s].item()
            tgt = d["v_cond"][s].to(DEV, torch.float32)
            out = student_out(x_t, t, ctx)
            diff = out - tgt                              # [C,F,H,W]
            err_by_step[s] += normalized_mse(out, tgt).item()
            spatial_err += (diff.pow(2).mean(dim=(0, 1))).cpu()   # [H,W]
            # freq split (spatial low-pass via 4x4 avg-pool then upsample)
            dd = diff.reshape(C * Fr, 1, Hh, Ww)
            low = F.avg_pool2d(dd, 4, 4)
            low = F.interpolate(low, size=(Hh, Ww), mode="nearest")
            high = dd - low
            hi_energy += high.pow(2).sum().item()
            tot_energy += dd.pow(2).sum().item()
            del out, diff, dd, low, high, x_t, tgt
        del d; gc.collect(); torch.cuda.empty_cache()
        print(f"  processed pi={pi}", flush=True)
    err_by_step /= len(pis)
    spatial_err /= (len(pis) * S)

    # ---- D: per-layer attn output error at a few real points ----
    caps_t, caps_s = {}, {}
    def mk_hook(l, store):
        def h(m, inp, out):
            store[l] = out.detach().float()
        return h
    handles = []
    # We register OUTPUT hooks on self_attn; run teacher then student on same input.
    layer_err = np.zeros(N_LAYERS)
    pts = [(pis[i % len(pis)], int(s)) for i, s in
           enumerate(np.linspace(0, S - 1, args.n_layer_points).astype(int))]
    with torch.no_grad():
        for (pi, s) in pts:
            d = torch.load(f"{args.traj_dir}/traj_{pi}.pt", map_location="cpu")
            ctx = d["ctx"].to(DEV, torch.bfloat16)
            x_t = d["x_t"][s].to(DEV, torch.float32); t = d["t"][s].item()
            for l in range(N_LAYERS):
                handles.append(model.blocks[l].self_attn.register_forward_hook(
                    mk_hook(l, caps_t)))
            STATE["teacher"] = True
            with torch.autocast("cuda", dtype=torch.bfloat16):
                model([x_t], t=torch.tensor([t], device=DEV), context=[ctx], seq_len=SEQ)
            for h in handles: h.remove()
            handles.clear()
            for l in range(N_LAYERS):
                handles.append(model.blocks[l].self_attn.register_forward_hook(
                    mk_hook(l, caps_s)))
            STATE["teacher"] = False
            with torch.autocast("cuda", dtype=torch.bfloat16):
                model([x_t], t=torch.tensor([t], device=DEV), context=[ctx], seq_len=SEQ)
            for h in handles: h.remove()
            handles.clear()
            for l in range(N_LAYERS):
                layer_err[l] += normalized_mse(caps_s[l], caps_t[l]).item()
            caps_t.clear(); caps_s.clear()
            del d, x_t; gc.collect(); torch.cuda.empty_cache()
    layer_err /= len(pts)

    # ---------- report ----------
    print("\n==== A. Per-timestep KD error (step: err) ====", flush=True)
    for s in range(S):
        bar = "#" * int(60 * err_by_step[s] / err_by_step.max())
        print(f"  step {s:2d}  t~{d0['t'][s].item():7.1f}  {err_by_step[s]:.3e} {bar}",
              flush=True)

    print("\n==== C. Frequency split of residual ====", flush=True)
    print(f"  high-freq energy fraction: {hi_energy / tot_energy * 100:.1f}%  "
          f"(high = local detail = mosaic band)", flush=True)

    print("\n==== D. Per-layer attn output error (real points) ====", flush=True)
    order = np.argsort(-layer_err)
    for l in range(N_LAYERS):
        mark = "  <== top" if l in order[:5] else ""
        bar = "#" * int(50 * layer_err[l] / layer_err.max())
        print(f"  L{l:2d}  {layer_err[l]:.3e} {bar}{mark}", flush=True)

    # ---- B: save spatial heatmap PNG + marginal stats ----
    sm = spatial_err.numpy()
    from PIL import Image
    norm = (sm - sm.min()) / (sm.max() - sm.min() + 1e-9)
    img = (norm * 255).astype(np.uint8)
    Image.fromarray(img).resize((Ww * 4, Hh * 4), Image.NEAREST).save(
        f"{args.out_dir}/spatial_err.png")
    np.save(f"{args.out_dir}/spatial_err.npy", sm)
    # patch-blockiness metric: variance across spatial locations / mean
    blockiness = float(sm.std() / (sm.mean() + 1e-9))
    print("\n==== B. Spatial error map ====", flush=True)
    print(f"  saved heatmap -> {args.out_dir}/spatial_err.png ({Hh}x{Ww})", flush=True)
    print(f"  spatial CV (std/mean) = {blockiness:.3f}  "
          f"(higher = more localized = more mosaic-like)", flush=True)
    print(f"  hottest patch value {sm.max():.3e} vs mean {sm.mean():.3e} "
          f"(x{sm.max()/ (sm.mean()+1e-9):.1f})", flush=True)

    json.dump({"err_by_step": err_by_step.tolist(),
               "hi_freq_frac": hi_energy / tot_energy,
               "layer_err": layer_err.tolist(),
               "spatial_cv": blockiness},
              open(f"{args.out_dir}/diag.json", "w"))
    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
