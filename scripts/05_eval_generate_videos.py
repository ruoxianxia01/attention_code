#!/usr/bin/env python3
"""Independent 4-group video generator derived from uploaded eval_wan_gen.py.

Groups generated freshly from scratch (zero reuse of old videos):
  - bf16_d0       : native SDPA BF16, 50-step full CFG (100 DiT forwards)
  - fp4_nocal_d0  : FastVideo FP4 kernel (identity), 50-step full CFG (100 DiT forwards)
  - fp4v8_d0      : fresh post-RoPE v8-t50 per-block weights, 50-step full CFG (100 DiT forwards)
  - fp4v8_d9      : exact same post-RoPE v8-t50 weights, last 9 steps CFG OFF (91 DiT forwards)

Uses Wan native Chinese default negative prompt, FlowUniPCMultistepScheduler (shift=8, steps=50,
guide_scale=6.0, 832x448, 77 frames, fps=16), VAE-only math SDPA safeguard, atomic mp4 saves,
and per-video DiT/VAE/total timing + SHA-256 logging.
"""
import argparse
import gc
import hashlib
import importlib
import importlib.util
import json
import math
import os
import sys
import time
import types
import warnings
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore")

NH = 12
HD = 128
SM = 1.0 / math.sqrt(HD)

GROUP_SPECS = {
    "bf16_d0": {"mode": "bf16", "cfg_drop_tail": 0},
    "fp4_nocal_d0": {"mode": "fp4", "cfg_drop_tail": 0},
    "fp4v8_d0": {"mode": "fp4v8", "cfg_drop_tail": 0},
    "fp4v8_d9": {"mode": "fp4v8", "cfg_drop_tail": 9},
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--code-root", type=str, required=True)
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--n-gpus", type=int, default=2)
    p.add_argument("--model-dir", type=str, required=True)
    p.add_argument("--wan-src", type=str, required=True)
    p.add_argument("--v8-dir", type=str, required=True)
    p.add_argument("--eval-manifest", type=str, required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--groups", type=str, default="bf16_d0,fp4_nocal_d0,fp4v8_d0,fp4v8_d9")
    return p.parse_args()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def append_jsonl(path: Path, rec: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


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
    _load("fastvideo_kernel.triton_kernels.quant_utils", os.path.join(tk_base, "quant_utils.py"))
    return _load("fastvideo_kernel.triton_kernels.attn_qat_train", os.path.join(tk_base, "attn_qat_train.py")).attention


def vae_math_sdpa_ctx():
    if hasattr(torch.nn, "attention") and hasattr(torch.nn.attention, "sdpa_kernel"):
        return torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
    return nullcontext()


def save_mp4_atomic(video: torch.Tensor, path: Path, fps: int = 16):
    import imageio

    v = video.detach().cpu().float()
    if v.min() < -0.01:
        v = (v + 1.0) / 2.0
    v = (v.clamp(0.0, 1.0) * 255.0).to(torch.uint8)
    arr = v.permute(1, 2, 3, 0).contiguous().numpy()  # [T, H, W, C]

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.mp4")
    writer = imageio.get_writer(
        str(tmp),
        fps=fps,
        codec="libx264",
        macro_block_size=1,
        output_params=["-crf", "18", "-preset", "slow", "-pix_fmt", "yuv420p"],
    )
    try:
        for frame in arr:
            writer.append_data(frame)
    finally:
        writer.close()
    tmp.replace(path)


def load_wan_t2v(model_dir: str, wan_src: str):
    for nm, p_ in [
        ("wan", wan_src),
        ("wan.modules", wan_src + "/modules"),
        ("wan.utils", wan_src + "/utils"),
        ("wan.configs", wan_src + "/configs"),
        ("wan.distributed", wan_src + "/distributed"),
    ]:
        if nm not in sys.modules:
            m = types.ModuleType(nm)
            m.__path__ = [p_]
            sys.modules[nm] = m

    text2video_mod = importlib.import_module("wan.text2video")
    model_mod = importlib.import_module("wan.modules.model")

    def _sdpa_flash(q, k, v, q_lens=None, k_lens=None, dropout_p=0.0,
                    softmax_scale=None, q_scale=None, causal=False,
                    window_size=(-1, -1), deterministic=False, dtype=torch.bfloat16,
                    version=None):
        qt = q.transpose(1, 2).to(dtype)
        kt = k.transpose(1, 2).to(dtype)
        vt = v.transpose(1, 2).to(dtype)
        out = F.scaled_dot_product_attention(qt, kt, vt, scale=softmax_scale, is_causal=causal)
        return out.transpose(1, 2).to(q.dtype)

    model_mod.flash_attention = _sdpa_flash

    cfg_mod = importlib.import_module("wan.configs.wan_t2v_1_3B")
    cfg = cfg_mod.t2v_1_3B
    for k, default in [("num_train_timesteps", 1000), ("param_dtype", torch.bfloat16), ("t5_dtype", torch.bfloat16)]:
        if not hasattr(cfg, k):
            setattr(cfg, k, default)

    wan_t2v = text2video_mod.WanT2V(
        config=cfg,
        checkpoint_dir=model_dir,
        device_id=0,
        rank=0,
        t5_fsdp=False,
        dit_fsdp=False,
        use_usp=False,
        t5_cpu=False,
    )
    return wan_t2v, cfg


def make_fp4_forward(attn_kernel, apply_pair_permutation, wan_rope_apply,
                     cal_perm=None, cal_qmat_M=None, cal_vmat_M=None,
                     qk_matrix_position="pre_rope"):
    if qk_matrix_position not in ("pre_rope", "post_rope"):
        raise ValueError(f"Unsupported qk_matrix_position: {qk_matrix_position!r}")
    use_v8 = cal_qmat_M is not None
    use_vmat = cal_vmat_M is not None
    _cached_Mq_inv = torch.linalg.inv(cal_qmat_M) if use_v8 else None
    _cached_Mv_inv = torch.linalg.inv(cal_vmat_M) if use_vmat else None

    def _fwd(self, x, seq_lens, grid_sizes, freqs):
        gs = grid_sizes[0].tolist()
        grid = (int(gs[0]), int(gs[1]), int(gs[2]))
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim

        q = self.norm_q(self.q(x)).view(b, s, n, d).float()
        k = self.norm_k(self.k(x)).view(b, s, n, d).float()
        v = self.v(x).view(b, s, n, d).float()

        if cal_perm is not None and use_v8:
            perm = cal_perm.to(x.device)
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
        else:
            qr = wan_rope_apply(q, grid, freqs).transpose(1, 2).to(torch.bfloat16).contiguous()
            kr = wan_rope_apply(k, grid, freqs).transpose(1, 2).to(torch.bfloat16).contiguous()

        if use_vmat:
            M = cal_vmat_M.to(x.device)
            vh = torch.einsum("bnsd,nde->bnse", v.transpose(1, 2), M).to(torch.bfloat16).contiguous()
        else:
            vh = v.transpose(1, 2).to(torch.bfloat16).contiguous()

        out = attn_kernel(qr, kr, vh, False, SM, True, False, False, True)
        if use_vmat:
            M_inv = _cached_Mv_inv.to(x.device)
            out = torch.einsum("bnsd,nde->bnse", out.float(), M_inv).to(torch.bfloat16)

        x_out = out.transpose(1, 2).flatten(2).to(torch.bfloat16)
        return self.o(x_out)

    return _fwd


@torch.inference_mode()
def generate_one(wan, context_c, context_null, size, frame_num, shift, steps, guide_scale, seed, cfg_drop_tail):
    """Exact native WanT2V UniPC sampling loop with optional cfg_drop_tail (D9 = 9)."""
    from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler

    W, H = size
    F_lat = (frame_num - 1) // wan.vae_stride[0] + 1
    H_lat = H // wan.vae_stride[1]
    W_lat = W // wan.vae_stride[2]
    target_shape = (wan.vae.model.z_dim, F_lat, H_lat, W_lat)
    seq_len = math.ceil((target_shape[2] * target_shape[3]) / (wan.patch_size[1] * wan.patch_size[2]) * target_shape[1])

    seed_g = torch.Generator(device=wan.device).manual_seed(int(seed))
    latents = [
        torch.randn(
            target_shape[0], target_shape[1], target_shape[2], target_shape[3],
            dtype=torch.float32, device=wan.device, generator=seed_g,
        )
    ]

    sched = FlowUniPCMultistepScheduler(num_train_timesteps=wan.num_train_timesteps, shift=1, use_dynamic_shifting=False)
    sched.set_timesteps(steps, device=wan.device, shift=shift)
    timesteps = sched.timesteps

    arg_c = {"context": context_c, "seq_len": seq_len}
    arg_null = {"context": context_null, "seq_len": seq_len}
    cfg_steps = steps - cfg_drop_tail

    torch.cuda.synchronize()
    t_dit0 = time.time()
    dit_calls = 0
    with torch.autocast("cuda", dtype=wan.param_dtype):
        for step_idx, t in enumerate(timesteps):
            ts = torch.stack([t])
            noise_pred_cond = wan.model(latents, t=ts, **arg_c)[0]
            dit_calls += 1
            if step_idx < cfg_steps:
                noise_pred_uncond = wan.model(latents, t=ts, **arg_null)[0]
                dit_calls += 1
                noise_pred = noise_pred_uncond + guide_scale * (noise_pred_cond - noise_pred_uncond)
            else:
                # D9 tail: CFG OFF (conditional branch only, skip uncond forward)
                noise_pred = noise_pred_cond

            temp_x0 = sched.step(
                noise_pred.unsqueeze(0), t, latents[0].unsqueeze(0),
                return_dict=False, generator=seed_g,
            )[0]
            latents = [temp_x0.squeeze(0)]
    torch.cuda.synchronize()
    dit_s = time.time() - t_dit0

    expected_calls = 2 * cfg_steps + cfg_drop_tail
    if dit_calls != expected_calls:
        raise RuntimeError(f"Expected {expected_calls} DiT calls, got {dit_calls}")

    t_vae0 = time.time()
    with torch.autocast("cuda", dtype=wan.param_dtype), vae_math_sdpa_ctx():
        videos = wan.vae.decode(latents)
    torch.cuda.synchronize()
    vae_s = time.time() - t_vae0

    return videos[0], dit_calls, cfg_steps, dit_s, vae_s


def main():
    args = parse_args()
    sys.path.insert(0, args.code_root)
    from rope_qk_calib import apply_pair_permutation, wan_rope_apply

    manifest = json.loads(Path(args.eval_manifest).read_text(encoding="utf-8"))
    samp = manifest["sampling"]
    W, H = int(samp["width"]), int(samp["height"])
    frames = int(samp["frames"])
    steps = int(samp["steps"])
    shift = float(samp["shift"])
    guide_scale = float(samp["guide_scale"])
    fps = int(samp["fps"])

    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    for g in groups:
        if g not in GROUP_SPECS:
            raise ValueError(f"Unknown group {g}")

    all_samples = manifest["samples"]
    my_samples = all_samples[args.rank :: args.n_gpus]
    out_root = Path(args.out_dir)

    # Check if everything assigned to this rank is already done
    todo_count = sum(
        1 for g in groups for s in my_samples if not (out_root / g / f"{s['id']}.mp4").exists()
    )
    print(f"[gen gpu{args.rank}] assigned_prompts={len(my_samples)}, groups={groups}, pending_videos={todo_count}", flush=True)
    if todo_count == 0:
        print(f"[gen gpu{args.rank}] all videos already generated", flush=True)
        return

    attn_kernel = load_attn_kernel(args.code_root)
    wan, cfg = load_wan_t2v(args.model_dir, args.wan_src)

    # Preload calibrated v8-t50 weights and assert post_rope on all 30 layers
    v8_ckpts = []
    if any(GROUP_SPECS[g]["mode"] == "fp4v8" for g in groups):
        for l in range(len(wan.model.blocks)):
            ck = torch.load(Path(args.v8_dir) / f"L{l}_params.pt", map_location="cpu")
            pos = ck.get("qk_matrix_position", "pre_rope")
            if pos != "post_rope":
                raise RuntimeError(f"L{l}_params.pt has qk_matrix_position={pos!r}, expected 'post_rope'")
            v8_ckpts.append(ck)
        print(f"[gen gpu{args.rank}] verified 30/30 post_rope checkpoints from {args.v8_dir}", flush=True)

    # Pre-encode all assigned prompts + Wan official Chinese negative prompt once on T5, then offload T5 to CPU
    print(f"[gen gpu{args.rank}] pre-encoding {len(my_samples)} prompts + native zh neg_prompt with T5 ...", flush=True)
    wan.text_encoder.model.to(wan.device)
    ctx_null = wan.text_encoder([cfg.sample_neg_prompt], wan.device)
    ctx_map = {}
    for s in my_samples:
        ctx_map[s["id"]] = [t.cpu() for t in wan.text_encoder([s["prompt"]], wan.device)]
    ctx_null_cpu = [t.cpu() for t in ctx_null]
    wan.text_encoder.model.cpu()
    torch.cuda.empty_cache()

    orig_forwards = [types.MethodType(type(b.self_attn).forward, b.self_attn) for b in wan.model.blocks]

    def apply_group_mode(mode: str):
        for l, blk in enumerate(wan.model.blocks):
            sa = blk.self_attn
            if mode == "bf16":
                sa.forward = orig_forwards[l]
            elif mode == "fp4":
                sa.forward = types.MethodType(
                    make_fp4_forward(attn_kernel, apply_pair_permutation, wan_rope_apply), sa
                )
            elif mode == "fp4v8":
                ck = v8_ckpts[l]
                sa.forward = types.MethodType(
                    make_fp4_forward(
                        attn_kernel, apply_pair_permutation, wan_rope_apply,
                        cal_perm=ck["perm"], cal_qmat_M=ck["qmat_M"], cal_vmat_M=ck["vmat_M"],
                        qk_matrix_position="post_rope",
                    ),
                    sa,
                )
            else:
                raise ValueError(mode)

    wan.model.to(wan.device)
    ctx_null_dev = [t.to(wan.device) for t in ctx_null_cpu]
    t_all = time.time()

    for group in groups:
        spec = GROUP_SPECS[group]
        apply_group_mode(spec["mode"])
        g_dir = out_root / group
        g_dir.mkdir(parents=True, exist_ok=True)
        timing_path = g_dir / f"timings_gpu{args.rank}.jsonl"

        for idx_s, s in enumerate(my_samples, 1):
            mp4_path = g_dir / f"{s['id']}.mp4"
            if mp4_path.exists():
                continue
            t0 = time.time()
            ctx_c = [t.to(wan.device) for t in ctx_map[s["id"]]]
            video, dit_calls, cfg_steps, dit_s, vae_s = generate_one(
                wan, ctx_c, ctx_null_dev, (W, H), frames, shift, steps, guide_scale,
                s["seed"], spec["cfg_drop_tail"],
            )
            save_mp4_atomic(video, mp4_path, fps=fps)
            total_s = time.time() - t0
            rec = {
                "ts": time.time(),
                "rank": args.rank,
                "group": group,
                "mode": spec["mode"],
                "cfg_drop_tail": spec["cfg_drop_tail"],
                "cfg_steps": cfg_steps,
                "dit_calls": dit_calls,
                "id": s["id"],
                "eval_idx": s["eval_idx"],
                "subset": s["subset"],
                "is_legacy_24": bool(s["is_legacy_24"]),
                "seed": int(s["seed"]),
                "dit_s": round(dit_s, 3),
                "vae_s": round(vae_s, 3),
                "total_s": round(total_s, 3),
                "sha256": sha256_file(mp4_path),
            }
            append_jsonl(timing_path, rec)
            print(
                f"[gen gpu{args.rank}] {group} {idx_s}/{len(my_samples)} id={s['id']} "
                f"calls={dit_calls} dit={dit_s:.1f}s vae={vae_s:.1f}s total={total_s:.1f}s",
                flush=True,
            )
            del video, ctx_c
            torch.cuda.empty_cache()
            gc.collect()

    print(f"[gen gpu{args.rank}] DONE total={time.time()-t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
