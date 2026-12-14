#!/usr/bin/env python3
"""Path 1 data preparation: T5 contexts + 50-step BF16 Wan UniPC clean x0 ONLY.

Explicitly saves ONLY clean x0 ([16,20,56,104] fp16, ~7.1 MiB) + T5 ctx (~1.1 MiB),
WITHOUT saving 542 MiB/sample trajectories. Resumable, atomic saves, live JSONL progress.
"""
import argparse
import gc
import hashlib
import importlib
import json
import os
import sys
import time
import types
import warnings
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

warnings.filterwarnings("ignore")

GRID = (20, 28, 52)
SEQ = GRID[0] * GRID[1] * GRID[2]
SHIFT = 8.0
SAMPLING_STEPS = 50
GUIDE_SCALE = 6.0

NEG_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，"
    "整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，"
    "画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，"
    "静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)


def atomic_torch_save(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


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


def register_wan(wan_src: str):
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


def load_wan_model(wan_src: str, model_dir: str, device: str = "cuda"):
    register_wan(wan_src)
    mod = importlib.import_module("wan.modules.model")

    def sdpa_attn(q, k, v, *a, **kw):
        dt = torch.bfloat16
        return F.scaled_dot_product_attention(
            q.transpose(1, 2).to(dt),
            k.transpose(1, 2).to(dt),
            v.transpose(1, 2).to(dt),
        ).transpose(1, 2).to(q.dtype)

    mod.flash_attention = sdpa_attn
    cfg = dict(
        model_type="t2v",
        patch_size=(1, 2, 2),
        text_len=512,
        in_dim=16,
        dim=1536,
        ffn_dim=8960,
        freq_dim=256,
        text_dim=4096,
        out_dim=16,
        num_heads=12,
        num_layers=30,
        qk_norm=True,
        cross_attn_norm=True,
        eps=1e-6,
    )
    old_dt = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    with torch.device(device):
        model = mod.WanModel(**cfg)
    torch.set_default_dtype(old_dt)
    model.eval().requires_grad_(False)
    pd = dict(model.named_parameters())
    pd.update(dict(model.named_buffers()))
    shard = os.path.join(model_dir, "diffusion_pytorch_model.safetensors")
    with safe_open(shard, framework="pt", device=device) as f:
        for k_ in f.keys():
            if k_ in pd:
                with torch.no_grad():
                    pd[k_].copy_(f.get_tensor(k_))
    return model


@torch.inference_mode()
def run_ctx_stage(args):
    register_wan(args.wan_src)
    from wan.modules.t5 import T5EncoderModel

    manifest = json.loads(Path(args.prompts_json).read_text(encoding="utf-8"))
    rows = [{"name": "negative", "caption": NEG_PROMPT, "split": "negative", "source": "wan_zh_default"}]
    rows.extend(manifest["train"])
    rows.extend(manifest["held"])

    ctx_dir = Path(args.ctx_dir)
    ctx_dir.mkdir(parents=True, exist_ok=True)
    pending = [r for r in rows if not (ctx_dir / f"{r['name']}.pt").exists()]
    print(f"[ctx] total={len(rows)}, pending={len(pending)}", flush=True)

    if pending:
        t0 = time.time()
        t5 = T5EncoderModel(
            text_len=512,
            dtype=torch.bfloat16,
            device=torch.device("cuda"),
            checkpoint_path=os.path.join(args.model_dir, "models_t5_umt5-xxl-enc-bf16.pth"),
            tokenizer_path=os.path.join(args.model_dir, "google/umt5-xxl"),
        )
        for i in range(0, len(pending), 4):
            batch = pending[i : i + 4]
            embs = t5([r["caption"] for r in batch], torch.device("cuda"))
            for r, emb in zip(batch, embs):
                t = emb.detach().cpu().to(torch.bfloat16).contiguous()
                if not (t.ndim == 2 and 0 < t.shape[0] <= 512 and t.shape[1] == 4096 and torch.isfinite(t).all().item()):
                    raise ValueError(f"Invalid T5 context for {r['name']}: shape={tuple(t.shape)}")
                atomic_torch_save(t, ctx_dir / f"{r['name']}.pt")
            done = len(list(ctx_dir.glob("*.pt")))
            if i % 32 == 0 or i + 4 >= len(pending):
                print(f"[ctx] saved {done}/{len(rows)} ({time.time()-t0:.1f}s)", flush=True)
        del t5
        gc.collect()
        torch.cuda.empty_cache()

    meta = {
        "n_train": manifest["n_train"],
        "n_held": manifest["n_held"],
        "neg_prompt_mode": "wan_native_zh_default",
        "neg_prompt_sha256": hashlib.sha256(NEG_PROMPT.encode("utf-8")).hexdigest(),
        "prompts_json_sha256": sha256_file(Path(args.prompts_json)),
    }
    meta_path = ctx_dir / "meta.json"
    tmp = meta_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(meta_path)
    print(f"[ctx] DONE meta={meta}", flush=True)


@torch.inference_mode()
def run_x0_stage(args):
    manifest = json.loads(Path(args.prompts_json).read_text(encoding="utf-8"))
    all_items = list(manifest["train"]) + list(manifest["held"])
    my_items = all_items[args.rank :: args.n_gpus]
    ctx_dir = Path(args.ctx_dir)
    x0_dir = Path(args.x0_dir)
    x0_dir.mkdir(parents=True, exist_ok=True)
    prog_path = x0_dir / f"progress_rank{args.rank}.jsonl"

    pending = [r for r in my_items if not (x0_dir / f"{r['name']}.pt").exists()]
    print(f"[x0 gpu{args.rank}] assigned={len(my_items)}, pending={len(pending)}", flush=True)
    if not pending:
        print(f"[x0 gpu{args.rank}] all items already exist", flush=True)
        return

    model = load_wan_model(args.wan_src, args.model_dir, "cuda")
    from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler

    ctx_null = torch.load(ctx_dir / "negative.pt", map_location="cuda")
    t_start = time.time()

    for idx_in_pending, item in enumerate(pending, 1):
        name = item["name"]
        out_path = x0_dir / f"{name}.pt"
        if out_path.exists():
            continue

        t0 = time.time()
        ctx = torch.load(ctx_dir / f"{name}.pt", map_location="cuda")
        sched = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1, use_dynamic_shifting=False)
        sched.set_timesteps(args.steps, device="cuda", shift=args.shift)
        timesteps = sched.timesteps

        gen = torch.Generator(device="cuda").manual_seed(int(item["path1_seed"]))
        latents = torch.randn(16, 20, 56, 104, dtype=torch.float32, device="cuda", generator=gen)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            for t in timesteps:
                ts = torch.stack([t])
                v_cond = model([latents], t=ts, context=[ctx], seq_len=SEQ)[0]
                v_uncond = model([latents], t=ts, context=[ctx_null], seq_len=SEQ)[0]
                noise_pred = v_uncond + args.guide_scale * (v_cond - v_uncond)
                temp_x0 = sched.step(
                    noise_pred.unsqueeze(0),
                    t,
                    latents.unsqueeze(0),
                    return_dict=False,
                    generator=gen,
                )[0]
                latents = temp_x0.squeeze(0)

        x0 = latents.detach().to(torch.float16).cpu().contiguous()
        if not (tuple(x0.shape) == (16, 20, 56, 104) and torch.isfinite(x0).all().item()):
            raise RuntimeError(f"Non-finite or bad shape x0 for {name}: {tuple(x0.shape)}")
        atomic_torch_save(x0, out_path)
        dt = time.time() - t0
        xf = x0.float()
        rec = {
            "ts": time.time(),
            "rank": args.rank,
            "name": name,
            "split": item["split"],
            "source": item["source"],
            "seed": int(item["path1_seed"]),
            "elapsed_s": round(dt, 2),
            "l2_norm": round(float(xf.norm().item()), 3),
            "std": round(float(xf.std().item()), 4),
            "abs_max": round(float(xf.abs().max().item()), 4),
            "sha256": sha256_file(out_path),
        }
        append_jsonl(prog_path, rec)
        print(
            f"[x0 gpu{args.rank}] {idx_in_pending}/{len(pending)} {name} ({item['source']}) "
            f"{dt:.1f}s  norm={rec['l2_norm']}  std={rec['std']}  total={time.time()-t_start:.0f}s",
            flush=True,
        )
        del ctx, latents, x0, xf, sched
        gc.collect()
        torch.cuda.empty_cache()

    print(f"[x0 gpu{args.rank}] DONE total={time.time()-t_start:.0f}s", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["ctx", "x0"], required=True)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--n-gpus", type=int, default=2)
    p.add_argument("--model-dir", type=str, required=True)
    p.add_argument("--wan-src", type=str, required=True)
    p.add_argument("--prompts-json", type=str, required=True)
    p.add_argument("--ctx-dir", type=str, required=True)
    p.add_argument("--x0-dir", type=str, required=True)
    p.add_argument("--steps", type=int, default=SAMPLING_STEPS)
    p.add_argument("--shift", type=float, default=SHIFT)
    p.add_argument("--guide-scale", type=float, default=GUIDE_SCALE)
    args = p.parse_args()

    if args.stage == "ctx":
        run_ctx_stage(args)
    else:
        run_x0_stage(args)


if __name__ == "__main__":
    main()
