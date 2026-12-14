"""End-to-end Wan2.1-T2V-1.3B video generation with 3-way attention comparison.

Three modes at the attention level:
  bf16   — original SDPA (no quantization)          [BASELINE reference]
  fp4    — FastVideo attn_qat_train kernel with smooth_k=True, no perm/ab
           == Attn-QAT (arxiv:2603.00040) algorithm baseline
  fp4cal — Same kernel + per-layer {perm, ab} loaded from --cal-dir
           == v6 (ours), Attn-QAT algorithm + trained perm/ab

Generates one mp4 per mode per (prompt, seed) using WanT2V.generate.
Same seed across modes → identical noise trajectory except attention op,
so quality differences are purely attributable to the attention path.

Usage:
  python eval_wan_gen.py \\
      --model-dir /path/to/Wan2.1-T2V-1.3B \\
      --wan-src Wan2.1/wan --cal-dir /tmp/wan13_v6 \\
      --prompts prompts.json --seed 42 --modes bf16,fp4,fp4cal \\
      --out-dir /tmp/wan_eval --size 832*448 --frames 77 --steps 50
"""

import argparse
import gc
import glob
import importlib
import importlib.util
import json
import math
import os
import re
import sys
import time
import types
import warnings
from contextlib import contextmanager

import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore")

from rope_qk_calib import (
    apply_pair_permutation,
    apply_ab_q,
    apply_ab_k,
    wan_rope_apply,
)
from rope_qk_calib.pair_ops import to_pairs, from_pairs


def apply_sphi_q(q, log_s, phi):
    s = torch.exp(log_s)
    cosp = torch.cos(phi); sinp = torch.sin(phi)
    qp = to_pairs(q); q0, q1 = qp[..., 0], qp[..., 1]
    r0 = s * (cosp * q0 - sinp * q1); r1 = s * (sinp * q0 + cosp * q1)
    return from_pairs(torch.stack([r0, r1], dim=-1))


def apply_sphi_k(k, log_s, phi):
    s = torch.exp(log_s)
    cosp = torch.cos(phi); sinp = torch.sin(phi)
    kp = to_pairs(k); k0, k1 = kp[..., 0], kp[..., 1]
    r0 = (cosp * k0 - sinp * k1) / s; r1 = (sinp * k0 + cosp * k1) / s
    return from_pairs(torch.stack([r0, r1], dim=-1))

DEV = "cuda"
NH = 12
HD = 128
PP = HD // 2
SM = 1.0 / math.sqrt(HD)

# Late-step mixed precision: the last `bf16_tail` denoise steps run bf16 attention
# (FP4 quant error concentrates there → mosaic). Tracked via model-forward counter
# (2 model calls per denoise step: cond + uncond).
MP_STATE = {"enabled": False, "call": 0, "total_steps": 0, "bf16_tail": 0,
            "cur_step": 0}

# --- NVFP4 (E2M1, block=16) fake round-trip, for per-token outlier scoring ---
_NVFP4_MIDS = None
_NVFP4_VALS = None


def nvfp4_roundtrip(x):
    """Quantize->dequantize x to NVFP4 (per 16-dim block, E2M1 grid). x [...,d]."""
    global _NVFP4_MIDS, _NVFP4_VALS
    if _NVFP4_MIDS is None or _NVFP4_MIDS.device != x.device:
        _NVFP4_MIDS = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.0], device=x.device)
        _NVFP4_VALS = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device=x.device)
    xb = x.reshape(*x.shape[:-1], x.shape[-1] // 16, 16)
    scale = (xb.abs().amax(-1, keepdim=True) / 6.0).clamp(min=1e-8)
    a = xb / scale
    idx = torch.bucketize(a.abs(), _NVFP4_MIDS)
    qd = torch.sign(a) * _NVFP4_VALS[idx]
    return (qd * scale).reshape_as(x)


def token_fp4_error(x):
    """Per-token relative FP4 round-trip error. x [b,n,s,d] -> [s]."""
    xf = x.float()
    e = (xf - nvfp4_roundtrip(xf)).pow(2).sum(dim=(0, 1, 3))   # over b,n,d
    return e / (e.sum() + 1e-8)


# ===================================================================
# CLI
# ===================================================================
def parse_args():
    p = argparse.ArgumentParser(description="Wan2.1 3-way attention comparison")
    p.add_argument("--model-dir", required=True,
                   help="Wan2.1-T2V-1.3B checkpoint directory (has T5/VAE/DiT)")
    p.add_argument("--wan-src", required=True,
                   help="Path to Wan2.1/wan source (for text2video import)")
    p.add_argument("--cal-dir", default="/tmp/wan13_v6",
                   help="v6 calibration dir (used by fp4cal mode)")
    p.add_argument("--v7-dir", default="/tmp/wan13_v7",
                   help="v7 calibration dir (used by fp4v7 mode)")
    p.add_argument("--v8-dir", default="/tmp/wan13_v8",
                   help="v8 calibration dir (used by fp4v8 mode)")
    p.add_argument("--v9-dir", default="/tmp/wan13_v9",
                   help="v9 calibration dir (used by fp4v9 mode)")
    p.add_argument("--out-dir", default="/tmp/wan_eval")
    p.add_argument("--modes", default="bf16,fp4,fp4v7,fp4v8",
                   help="Comma-separated: bf16, fp4, fp4cal, fp4v7, fp4v8")
    p.add_argument("--prompt", type=str, default=None,
                   help="Single prompt (mutually exclusive with --prompts)")
    p.add_argument("--prompts", type=str, default=None,
                   help="JSON file: list of prompts, or list of {prompt, seed}")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--size", type=str, default="832*448",
                   help="width*height (Wan-Syn 448P is 832*448)")
    p.add_argument("--frames", type=int, default=77)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--guide-scale", type=float, default=6.0)
    p.add_argument("--shift", type=float, default=8.0,
                   help="1.3B recommended sample_shift=8 for 480P")
    p.add_argument("--bf16-tail", type=int, default=0,
                   help="Run the last K denoise steps in bf16 attention (mixed "
                        "precision to remove late-step mosaic). 0 = off.")
    p.add_argument("--outlier-ratio", type=float, default=0.0,
                   help="Per-token outlier mixed precision: recompute worst ρ%% "
                        "tokens' rows in bf16 (e.g. 0.02). 0 = off.")
    p.add_argument("--outlier-tail", type=int, default=0,
                   help="Apply per-token outlier MP only to the last K steps "
                        "(0 = all steps).")
    return p.parse_args()


# ===================================================================
# FastVideo Triton kernel loader (same as calibrate_wan_v6)
# ===================================================================
def load_attn_kernel():
    fk_base = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "FastVideo/fastvideo-kernel/python/fastvideo_kernel")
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

    _load("fastvideo_kernel.triton_kernels.nvfp4_utils",
          os.path.join(tk_base, "nvfp4_utils.py"))
    _load("fastvideo_kernel.triton_kernels.quant_utils",
          os.path.join(tk_base, "quant_utils.py"))
    return _load("fastvideo_kernel.triton_kernels.attn_qat_train",
                 os.path.join(tk_base, "attn_qat_train.py")).attention


# ===================================================================
# Patched WanSelfAttention.forward
# ===================================================================
def make_fp4_forward(attn_kernel, cal_perm=None, cal_ab=None,
                     cal_log_s=None, cal_phi=None, cal_vmat_M=None,
                     cal_qmat_M=None, cal_kmat_M=None, bf16_forward=None,
                     cal_qmat_M_late=None, late_tail=0,
                     outlier_ratio=0.0, outlier_tail=0,
                     qk_matrix_position="pre_rope"):
    """Build a monkey-patched self_attn.forward using the FP4 kernel.

    Modes:
      - all None                              → fp4 (Attn-QAT baseline, identity)
      - cal_perm + cal_ab                     → fp4cal (v6: perm + ab)
      - cal_perm + cal_log_s/phi[+ vmat_M]    → fp4v7 (v7: perm + sphi[+V matrix])
      - cal_perm + cal_qmat_M + cal_vmat_M    → fp4v8 (v8: perm + Q matrix + V matrix)
      - cal_perm + cal_kmat_M given (v9)      → fp4v9 (v9: pre-norm Mq, Mk, Mv)

    bf16_forward: original bf16 self_attn.forward; when MP_STATE enables the
    late-step window, we fall back to it (mixed precision).
    """
    use_v7 = cal_log_s is not None
    use_v8 = cal_qmat_M is not None and cal_kmat_M is None
    use_v9 = cal_kmat_M is not None       # independent K matrix = v9 pre-norm
    use_vmat = cal_vmat_M is not None
    if qk_matrix_position not in ("pre_rope", "post_rope"):
        raise ValueError(f"Unsupported qk_matrix_position: {qk_matrix_position!r}")

    # Precompute inverses once (avoid per-forward linalg.inv)
    _cached_Mq_inv = None
    if use_v8 and cal_qmat_M is not None:
        _cached_Mq_inv = torch.linalg.inv(cal_qmat_M)
    _cached_Mv_inv = None
    if use_vmat and cal_vmat_M is not None:
        _cached_Mv_inv = torch.linalg.inv(cal_vmat_M)
    # Late-step specialized M_q (used for the last `late_tail` denoise steps)
    _cached_Mq_late_inv = None
    if cal_qmat_M_late is not None:
        _cached_Mq_late_inv = torch.linalg.inv(cal_qmat_M_late)

    def _fwd(self, x, seq_lens, grid_sizes, freqs):
        # Late-step mixed precision: fall back to bf16 attention in the tail.
        if (bf16_forward is not None and MP_STATE["enabled"]
                and MP_STATE["cur_step"] >= MP_STATE["total_steps"] - MP_STATE["bf16_tail"]):
            return bf16_forward(x, seq_lens, grid_sizes, freqs)
        gs = grid_sizes[0].tolist()
        grid = (int(gs[0]), int(gs[1]), int(gs[2]))

        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim

        if use_v9:
            # v9 applies M BEFORE norm on per-head reshape
            q_lin = self.q(x).view(b, s, n, d)
            k_lin = self.k(x).view(b, s, n, d)
            v_lin = self.v(x).view(b, s, n, d)
            M_q = cal_qmat_M.to(x.device)
            M_k = cal_kmat_M.to(x.device)
            M_v = cal_vmat_M.to(x.device)
            q_lin = torch.einsum("bshd,hde->bshe", q_lin.float(), M_q).to(q_lin.dtype)
            k_lin = torch.einsum("bshd,hde->bshe", k_lin.float(), M_k).to(k_lin.dtype)
            v_lin = torch.einsum("bshd,hde->bshe", v_lin.float(), M_v).to(v_lin.dtype)
            q = self.norm_q(q_lin.reshape(b, s, n * d)).view(b, s, n, d).float()
            k = self.norm_k(k_lin.reshape(b, s, n * d)).view(b, s, n, d).float()
            v = v_lin.float()
        else:
            q = self.norm_q(self.q(x)).view(b, s, n, d).float()
            k = self.norm_k(self.k(x)).view(b, s, n, d).float()
            v = self.v(x).view(b, s, n, d).float()

        if cal_perm is not None:
            perm = cal_perm.to(x.device)
            if use_v9:
                # v9 only does perm + RoPE here (M already applied)
                q = apply_pair_permutation(q, perm)
                k = apply_pair_permutation(k, perm)
                qr = wan_rope_apply(q, grid, freqs, perm).transpose(1, 2).to(torch.bfloat16).contiguous()
                kr = wan_rope_apply(k, grid, freqs, perm).transpose(1, 2).to(torch.bfloat16).contiguous()
            elif use_v8:
                # Late-step specialized M_q for the last `late_tail` steps.
                use_late = (cal_qmat_M_late is not None and late_tail > 0
                            and MP_STATE["cur_step"]
                            >= MP_STATE["total_steps"] - late_tail)
                if use_late:
                    M_q = cal_qmat_M_late.to(x.device)
                    M_q_inv = _cached_Mq_late_inv.to(x.device)
                else:
                    M_q = cal_qmat_M.to(x.device)
                    M_q_inv = _cached_Mq_inv.to(x.device)
                q = apply_pair_permutation(q, perm)
                k = apply_pair_permutation(k, perm)
                if qk_matrix_position == "post_rope":
                    q = wan_rope_apply(q, grid, freqs, perm)
                    k = wan_rope_apply(k, grid, freqs, perm)
                    q = torch.einsum("bshd,hde->bshe", q, M_q)
                    k = torch.einsum("bshd,hed->bshe", k, M_q_inv)
                    qr = q.transpose(1, 2).to(torch.bfloat16).contiguous()
                    kr = k.transpose(1, 2).to(torch.bfloat16).contiguous()
                else:
                    q = torch.einsum("bshd,hde->bshe", q, M_q)
                    k = torch.einsum("bshd,hed->bshe", k, M_q_inv)
                    qr = wan_rope_apply(q, grid, freqs, perm).transpose(1, 2).to(torch.bfloat16).contiguous()
                    kr = wan_rope_apply(k, grid, freqs, perm).transpose(1, 2).to(torch.bfloat16).contiguous()
            elif use_v7:
                ls = cal_log_s.to(x.device).view(1, 1, n, PP)
                ph = cal_phi.to(x.device).view(1, 1, n, PP)
                q = apply_sphi_q(apply_pair_permutation(q, perm), ls, ph)
                k = apply_sphi_k(apply_pair_permutation(k, perm), ls, ph)
                qr = wan_rope_apply(q, grid, freqs, perm).transpose(1, 2).to(torch.bfloat16).contiguous()
                kr = wan_rope_apply(k, grid, freqs, perm).transpose(1, 2).to(torch.bfloat16).contiguous()
            else:
                ab_bc = cal_ab.to(x.device).view(1, 1, n, PP, 2)
                q = apply_ab_q(apply_pair_permutation(q, perm), ab_bc)
                k = apply_ab_k(apply_pair_permutation(k, perm), ab_bc)
                qr = wan_rope_apply(q, grid, freqs, perm).transpose(1, 2).to(torch.bfloat16).contiguous()
                kr = wan_rope_apply(k, grid, freqs, perm).transpose(1, 2).to(torch.bfloat16).contiguous()
        else:
            qr = wan_rope_apply(q, grid, freqs).transpose(1, 2).to(torch.bfloat16).contiguous()
            kr = wan_rope_apply(k, grid, freqs).transpose(1, 2).to(torch.bfloat16).contiguous()

        # V matrix (v7/v8): apply M to V before kernel; M^-1 after
        # v9: M_v already applied to v above, only recovery needed
        if use_v9:
            vh = v.transpose(1, 2).to(torch.bfloat16).contiguous()
        elif use_vmat:
            M = cal_vmat_M.to(x.device)
            vh_pre = v.transpose(1, 2)                     # [b, n, s, d]
            vh_pre = torch.einsum("bnsd,nde->bnse", vh_pre, M)
            vh = vh_pre.to(torch.bfloat16).contiguous()
        else:
            vh = v.transpose(1, 2).to(torch.bfloat16).contiguous()

        # smooth_k=True is the Attn-QAT algorithm layer (K-mean subtraction).
        out = attn_kernel(qr, kr, vh, False, SM, True, False, False, True)

        if use_v9 or use_vmat:
            M_inv = _cached_Mv_inv.to(x.device)
            out = torch.einsum("bnsd,nde->bnse", out.float(), M_inv).to(torch.bfloat16)

        # Per-token outlier mixed precision (late steps): recompute the worst
        # ρ% tokens' output rows in bf16 (fixes per-token outliers that a linear
        # M_q cannot). out is [b, n, s, d].
        if (outlier_ratio > 0.0 and cal_perm is not None
                and (outlier_tail == 0
                     or MP_STATE["cur_step"] >= MP_STATE["total_steps"] - outlier_tail)):
            out = out.float()
            # bf16 reference attention (no perm/M), same as bf16 mode
            qb = self.norm_q(self.q(x)).view(b, s, n, d).float()
            kb = self.norm_k(self.k(x)).view(b, s, n, d).float()
            vb = self.v(x).view(b, s, n, d).float()
            qrb = wan_rope_apply(qb, grid, freqs).transpose(1, 2).to(torch.bfloat16).contiguous()
            krb = wan_rope_apply(kb, grid, freqs).transpose(1, 2).to(torch.bfloat16).contiguous()
            vhb = vb.transpose(1, 2).to(torch.bfloat16).contiguous()
            out_bf16 = F.scaled_dot_product_attention(qrb, krb, vhb, scale=SM).float()
            # per-token FP4 difficulty from the ACTUAL fp4 inputs qr/kr/vh
            score = (token_fp4_error(qr) + token_fp4_error(kr) + token_fp4_error(vh))
            kk = max(1, int(outlier_ratio * s))
            S = torch.topk(score, kk).indices
            out[:, :, S, :] = out_bf16[:, :, S, :]
            out = out.to(torch.bfloat16)

        x = out.transpose(1, 2).flatten(2).to(torch.bfloat16)  # [b, s, n*d]
        return self.o(x)

    return _fwd


def apply_patch(model, mode, attn_kernel, cal_dir=None, v7_dir=None,
                v8_dir=None, v9_dir=None, outlier_ratio=0.0, outlier_tail=0):
    """Monkey-patch every block's self_attn.forward for the given mode.

    Modes: bf16 | fp4 | fp4cal (v6) | fp4v7 | fp4v8 | fp4v9.
    """
    if mode == "bf16":
        return

    n_layers = len(model.blocks)
    for l in range(n_layers):
        sa = model.blocks[l].self_attn
        # bf16 fallback (original self_attn) for late-step mixed precision
        bf16_fwd = types.MethodType(type(sa).forward, sa)
        if mode == "fp4":
            fwd = make_fp4_forward(attn_kernel, bf16_forward=bf16_fwd)
        elif mode == "fp4cal":
            ck_path = os.path.join(cal_dir, f"L{l}_params.pt")
            if not os.path.exists(ck_path):
                raise FileNotFoundError(f"Missing calibration ckpt: {ck_path}")
            ck = torch.load(ck_path, map_location="cpu")
            fwd = make_fp4_forward(attn_kernel, ck["perm"], ck["ab"],
                                   bf16_forward=bf16_fwd)
        elif mode == "fp4v7":
            ck_path = os.path.join(v7_dir, f"L{l}_params.pt")
            if not os.path.exists(ck_path):
                raise FileNotFoundError(f"Missing v7 ckpt: {ck_path}")
            ck = torch.load(ck_path, map_location="cpu")
            fwd = make_fp4_forward(
                attn_kernel,
                cal_perm=ck["perm"],
                cal_log_s=ck.get("log_s"),
                cal_phi=ck.get("phi"),
                cal_vmat_M=ck.get("vmat_M"),
                bf16_forward=bf16_fwd,
            )
        elif mode == "fp4v8":
            ck_path = os.path.join(v8_dir, f"L{l}_params.pt")
            if not os.path.exists(ck_path):
                raise FileNotFoundError(f"Missing v8 ckpt: {ck_path}")
            ck = torch.load(ck_path, map_location="cpu")
            fwd = make_fp4_forward(
                attn_kernel,
                cal_perm=ck["perm"],
                cal_qmat_M=ck.get("qmat_M"),
                cal_vmat_M=ck.get("vmat_M"),
                bf16_forward=bf16_fwd,
                cal_qmat_M_late=ck.get("qmat_M_late"),
                late_tail=int(ck.get("late_tail", 0)),
                outlier_ratio=outlier_ratio,
                outlier_tail=outlier_tail,
                qk_matrix_position=ck.get("qk_matrix_position", "pre_rope"),
            )
        elif mode == "fp4v9":
            ck_path = os.path.join(v9_dir, f"L{l}_params.pt")
            if not os.path.exists(ck_path):
                raise FileNotFoundError(f"Missing v9 ckpt: {ck_path}")
            ck = torch.load(ck_path, map_location="cpu")
            fwd = make_fp4_forward(
                attn_kernel,
                cal_perm=ck["perm"],
                cal_qmat_M=ck.get("M_q"),
                cal_kmat_M=ck.get("M_k"),
                cal_vmat_M=ck.get("M_v"),
                bf16_forward=bf16_fwd,
            )
        else:
            raise ValueError(f"unknown mode: {mode}")
        sa.forward = types.MethodType(fwd, sa)


# ===================================================================
# Wan T2V loader
# ===================================================================
def load_wan_t2v(model_dir, wan_src, device_id=0):
    """Import Wan2.1 wan/text2video.py and construct WanT2V for 1.3B."""
    # Register wan.* as importable
    for nm, p_ in [("wan", wan_src),
                   ("wan.modules", wan_src + "/modules"),
                   ("wan.utils", wan_src + "/utils"),
                   ("wan.configs", wan_src + "/configs"),
                   ("wan.distributed", wan_src + "/distributed")]:
        if nm not in sys.modules:
            m = types.ModuleType(nm)
            m.__path__ = [p_]
            sys.modules[nm] = m

    # Wan text2video imports fm_solvers from wan.utils; ensure importable
    text2video_mod = importlib.import_module("wan.text2video")
    configs_mod = importlib.import_module("wan.configs")

    # Wan's default flash_attention requires flash-attn (SM90+); replace with
    # SDPA so it runs on any GPU. This patches BOTH self-attn and cross-attn
    # paths; our self-attn patches (fp4/fp4cal) override it further downstream.
    model_mod = importlib.import_module("wan.modules.model")

    def _sdpa_flash(q, k, v, q_lens=None, k_lens=None, dropout_p=0.,
                    softmax_scale=None, q_scale=None, causal=False,
                    window_size=(-1, -1), deterministic=False, dtype=torch.bfloat16,
                    version=None):
        # q,k,v: [B, L, N, D]. SDPA needs [B, N, L, D].
        qt = q.transpose(1, 2).to(dtype)
        kt = k.transpose(1, 2).to(dtype)
        vt = v.transpose(1, 2).to(dtype)
        out = F.scaled_dot_product_attention(qt, kt, vt, scale=softmax_scale,
                                              is_causal=causal)
        return out.transpose(1, 2).to(q.dtype)
    model_mod.flash_attention = _sdpa_flash

    # Grab the 1.3B config
    cfg_mod = importlib.import_module("wan.configs.wan_t2v_1_3B")
    cfg = cfg_mod.t2v_1_3B

    # Ensure defaults used by WanT2V exist
    for k, default in [("num_train_timesteps", 1000),
                       ("param_dtype", torch.bfloat16),
                       ("t5_dtype", torch.bfloat16)]:
        if not hasattr(cfg, k):
            setattr(cfg, k, default)

    wan_t2v = text2video_mod.WanT2V(
        config=cfg,
        checkpoint_dir=model_dir,
        device_id=device_id,
        rank=0,
        t5_fsdp=False,
        dit_fsdp=False,
        use_usp=False,
        t5_cpu=False,
    )
    return wan_t2v, cfg


# ===================================================================
# Save mp4 from Wan-generated video tensor
# ===================================================================
def save_mp4(video, path, fps=16):
    """video: torch.Tensor [C=3, T, H, W], float in [-1, 1] or [0, 1]."""
    import numpy as np
    v = video.detach().cpu().float()
    # Normalize to [0, 255] uint8
    if v.min() < -0.01:
        v = (v + 1) / 2
    v = v.clamp(0, 1)
    v = (v * 255).to(torch.uint8)  # [C, T, H, W]
    v = v.permute(1, 2, 3, 0).contiguous().numpy()  # [T, H, W, C]

    try:
        import imageio_ffmpeg  # noqa
        import imageio
        # crf=18 is visually lossless; yuv420p keeps QuickTime/browser compat.
        writer = imageio.get_writer(
            path, fps=fps, codec="libx264",
            macro_block_size=1,
            output_params=["-crf", "18", "-preset", "slow",
                           "-pix_fmt", "yuv420p"],
        )
        for frame in v:
            writer.append_data(frame)
        writer.close()
    except ImportError:
        import torchvision.io as tvio
        tvio.write_video(path, torch.from_numpy(v), fps=fps,
                         video_codec="libx264")


# ===================================================================
# Main
# ===================================================================
def _slugify(text, max_len=50):
    slug = re.sub(r"[^\w\s-]", "", text.lower())
    slug = re.sub(r"[\s-]+", "-", slug).strip("-")
    return slug[:max_len]


def main():
    args = parse_args()
    modes = args.modes.split(",")
    for m in modes:
        assert m in {"bf16", "fp4", "fp4cal", "fp4v7", "fp4v8", "fp4v9"}, f"unknown mode: {m}"

    os.makedirs(args.out_dir, exist_ok=True)

    # Load prompts
    if args.prompt:
        prompts = [{"prompt": args.prompt, "seed": args.seed}]
    elif args.prompts:
        data = json.load(open(args.prompts))
        prompts = [{"prompt": p, "seed": args.seed} if isinstance(p, str) else p
                   for p in data]
    else:
        prompts = [{"prompt": "Two anthropomorphic cats in comfy boxing gear "
                              "and bright gloves fight intensely on a spotlighted stage.",
                    "seed": args.seed}]

    # Parse size: "832*448" → (832, 448) = (width, height)
    W, H = [int(x) for x in args.size.split("*")]

    print(f"Loading Wan2.1-T2V-1.3B from {args.model_dir}", flush=True)
    attn_kernel = load_attn_kernel()
    wan, cfg = load_wan_t2v(args.model_dir, args.wan_src)
    print(f"Model loaded. modes={modes}  size={W}x{H}  frames={args.frames}  "
          f"steps={args.steps}", flush=True)

    # Snapshot original SDPA forward methods so we can restore between modes
    orig_forwards = [types.MethodType(type(sa).forward, sa)
                     for sa in [b.self_attn for b in wan.model.blocks]]

    def restore_bf16():
        for sa, ofw in zip([b.self_attn for b in wan.model.blocks], orig_forwards):
            sa.forward = ofw

    # Wrap the DiT forward to track the current denoise step for late-step MP.
    # 2 model calls per denoise step (cond + uncond).
    _orig_model_forward = wan.model.forward
    def _counting_forward(*a, **kw):
        MP_STATE["cur_step"] = MP_STATE["call"] // 2
        MP_STATE["call"] += 1
        return _orig_model_forward(*a, **kw)
    wan.model.forward = _counting_forward

    for pi, p in enumerate(prompts):
        prompt = p["prompt"]
        seed = p["seed"]
        slug = _slugify(prompt)
        print(f"\n[{pi+1}/{len(prompts)}] prompt={prompt[:80]!r}  seed={seed}", flush=True)

        for mode in modes:
            mp_on = args.bf16_tail > 0 and mode != "bf16"
            tok_on = args.outlier_ratio > 0 and mode != "bf16"
            tag = mode
            if mp_on:
                tag += f"mp{args.bf16_tail}"
            if tok_on:
                tag += f"_tok{args.outlier_ratio:g}t{args.outlier_tail}"
            out_path = os.path.join(args.out_dir, f"{tag}_{slug}_s{seed}.mp4")
            if os.path.exists(out_path):
                print(f"  {tag}: skip (exists)  {out_path}")
                continue

            print(f"  {tag}: generating ...", flush=True)
            restore_bf16()
            apply_patch(wan.model, mode, attn_kernel,
                        cal_dir=args.cal_dir, v7_dir=args.v7_dir,
                        v8_dir=args.v8_dir, v9_dir=args.v9_dir,
                        outlier_ratio=(args.outlier_ratio if tok_on else 0.0),
                        outlier_tail=args.outlier_tail)
            # Configure late-step mixed precision for this generation
            MP_STATE["enabled"] = mp_on
            MP_STATE["call"] = 0
            MP_STATE["cur_step"] = 0
            MP_STATE["total_steps"] = args.steps
            MP_STATE["bf16_tail"] = args.bf16_tail

            t0 = time.time()
            video = wan.generate(
                input_prompt=prompt,
                size=(W, H),
                frame_num=args.frames,
                shift=args.shift,
                sampling_steps=args.steps,
                guide_scale=args.guide_scale,
                seed=seed,
                offload_model=False,
            )
            dt = time.time() - t0
            save_mp4(video, out_path, fps=16)
            print(f"    -> {out_path}  ({dt:.0f}s)", flush=True)

            del video
            torch.cuda.empty_cache()
            gc.collect()

    print(f"\nAll done. Videos in {args.out_dir}")


if __name__ == "__main__":
    main()
