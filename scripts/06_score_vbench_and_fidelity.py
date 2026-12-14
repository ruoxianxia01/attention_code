#!/usr/bin/env python3
"""Offline 8-dim VBench 1.0 + paired reference fidelity (PSNR/SSIM/MSE/HF-MSE) + latency aggregation.

100% offline using configured local VBench assets:
  - 6 base dims via vbench_original_cfg_20261114/{bench-src, eval-env, cache}
  - 2 semantic dims (scene via Tag2Text, overall_consistency via ViCLIP) via vbench1_semantic_7groups_20261126/assets
  - Paired PSNR, SSIM (11x11 Gaussian), Pixel MSE, and 4x4 high-pass HF-MSE vs same-run bf16_d0
"""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean, median

import cv2
import numpy as np

VB_BASE = Path(os.environ.get("WAN_VBENCH_DIR", "./assets/vbench"))
VB_REPO = VB_BASE / "bench-src"
VB_PY = Path(os.environ.get("WAN_EVAL_PY", str(VB_BASE / "eval-env/bin/python")))
VB_CACHE = VB_BASE / "cache"
VB_INFO = VB_REPO / "vbench/VBench_full_info.json"

SEM_ROOT = Path(os.environ.get("WAN_VBENCH_SEM_DIR", "./assets/vbench_semantic"))
SEM_ASSETS = SEM_ROOT / "assets"

BASE_6_DIMS = [
    "subject_consistency",
    "background_consistency",
    "motion_smoothness",
    "dynamic_degree",
    "aesthetic_quality",
    "imaging_quality",
]
ALL_8_DIMS = BASE_6_DIMS + ["scene", "overall_consistency"]
GROUPS = ["bf16_d0", "fp4_nocal_d0", "fp4v8_d0", "fp4v8_d9"]

EVAL_BASE_CODE = r"""
import sys, torch
metadata, videos, output, dimension, gpu = sys.argv[1:]
torch.cuda.set_device(int(gpu))
from vbench import VBench
bench = VBench(torch.device("cuda", int(gpu)), metadata, output)
bench.evaluate(
    videos, dimension, dimension_list=[dimension], mode="custom_input",
    local=True, imaging_quality_preprocessing_mode="longer",
)
"""

EVAL_SEM_CODE = r"""
import json, os, sys, torch
metric, input_json, output_json, gpu = sys.argv[1:]
torch.set_num_threads(2)
torch.manual_seed(0)
device = torch.device("cuda", int(gpu))
from vbench.utils import init_submodules
if metric == "scene":
    from vbench.scene import compute_scene as compute
    from check_tag2text_coverage import load_with_coverage_check, local_initialization
    local_initialization()
    load_with_coverage_check()
    ckpt = os.environ["TAG2TEXT_INFERENCE_CHECKPOINT"]
    submodules = {"pretrained": ckpt, "image_size": 384, "vit": "swin_b"}
else:
    from vbench.overall_consistency import compute_overall_consistency as compute
    submodules = init_submodules([metric], local=True)[metric]
with torch.inference_mode():
    overall, individual = compute(input_json, device, submodules)
tmp = output_json + ".tmp"
with open(tmp, "w", encoding="utf-8") as f:
    json.dump({metric: [overall, individual]}, f, indent=2)
os.replace(tmp, output_json)
"""


def atomic_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_video_frames_rgb01(path: Path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video {path}")
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        frames.append(rgb)
    cap.release()
    if not frames:
        raise RuntimeError(f"Empty video {path}")
    return np.stack(frames, axis=0)  # [T, H, W, 3]


def ssim_frame_rgb(a: np.ndarray, b: np.ndarray) -> float:
    """Wang et al. (2004) 11x11 Gaussian sigma=1.5 SSIM averaged over RGB channels."""
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    vals = []
    for ch in range(3):
        x = a[..., ch]
        y = b[..., ch]
        mu_x = cv2.GaussianBlur(x, (11, 11), 1.5)
        mu_y = cv2.GaussianBlur(y, (11, 11), 1.5)
        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y
        sig_x2 = cv2.GaussianBlur(x * x, (11, 11), 1.5) - mu_x2
        sig_y2 = cv2.GaussianBlur(y * y, (11, 11), 1.5) - mu_y2
        sig_xy = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mu_xy
        num = (2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)
        den = (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
        vals.append(float(np.mean(num / (den + 1e-12))))
    return sum(vals) / 3.0


def high_pass_4x4(frames: np.ndarray) -> np.ndarray:
    """4x4 spatial high-pass residual matching mosaic-band diagnostic."""
    t, h, w, c = frames.shape
    h4, w4 = (h // 4) * 4, (w // 4) * 4
    crop = frames[:, :h4, :w4, :]
    low = crop.reshape(t, h4 // 4, 4, w4 // 4, 4, c).mean(axis=(2, 4), keepdims=True)
    low_up = np.broadcast_to(low, (t, h4 // 4, 4, w4 // 4, 4, c)).reshape(t, h4, w4, c)
    return crop - low_up


def compute_paired_fidelity(manifest, videos_dir: Path, out_csv: Path):
    if out_csv.exists() and out_csv.stat().st_size > 100:
        with out_csv.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        expected = len(manifest["samples"]) * (len(GROUPS) - 1)
        if len(rows) == expected:
            print(f"[fidelity] reusing complete {out_csv} ({len(rows)} rows)", flush=True)
            return rows

    print("[fidelity] computing paired PSNR / SSIM / Pixel-MSE / HF-MSE vs same-run bf16_d0 ...", flush=True)
    rows = []
    cmp_groups = [g for g in GROUPS if g != "bf16_d0"]
    for idx, s in enumerate(manifest["samples"], 1):
        sid = s["id"]
        ref_frames = read_video_frames_rgb01(videos_dir / "bf16_d0" / f"{sid}.mp4")
        ref_hp = high_pass_4x4(ref_frames)
        for g in cmp_groups:
            cand_frames = read_video_frames_rgb01(videos_dir / g / f"{sid}.mp4")
            n_f = min(len(ref_frames), len(cand_frames))
            rf, cf = ref_frames[:n_f], cand_frames[:n_f]
            mse = float(np.mean((cf - rf) ** 2))
            psnr = 10.0 * math.log10(1.0 / max(mse, 1e-12))
            # Sample every 4th frame for SSIM (~20 frames/video) for accuracy + speed
            ssim_vals = [ssim_frame_rgb(cf[i], rf[i]) for i in range(0, n_f, 4)]
            ssim_v = float(sum(ssim_vals) / len(ssim_vals))
            cf_hp = high_pass_4x4(cf)
            hf_mse = float(np.mean((cf_hp - ref_hp[:n_f]) ** 2))
            rows.append({
                "id": sid,
                "subset": s["subset"],
                "is_legacy_24": str(bool(s["is_legacy_24"])),
                "group": g,
                "frames": n_f,
                "pixel_mse": f"{mse:.8f}",
                "psnr": f"{psnr:.4f}",
                "ssim": f"{ssim_v:.6f}",
                "hf_mse": f"{hf_mse:.8f}",
            })
        if idx % 12 == 0 or idx == len(manifest["samples"]):
            print(f"[fidelity] {idx}/{len(manifest['samples'])} videos paired", flush=True)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_csv.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(out_csv)
    return rows


def clean_env(extra: dict):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    env.update(extra)
    return env


def run_vbench_base_job(dim: str, cohort: str, group: str, ids: list, videos_dir: Path, raw_dir: Path, gpu_slot: int):
    job_dir = raw_dir / "base6" / cohort / dim / group
    dest = job_dir / f"{dim}_eval_results.json"
    if dest.exists() and dest.stat().st_size > 10:
        return dest

    inp_dir = job_dir / "inputs"
    inp_dir.mkdir(parents=True, exist_ok=True)
    for sid in ids:
        src = (videos_dir / group / f"{sid}.mp4").resolve(strict=True)
        link = inp_dir / src.name
        if not link.is_symlink():
            link.symlink_to(src)

    env = clean_env({
        "PYTHONPATH": str(VB_REPO),
        "VBENCH_CACHE_DIR": str(VB_CACHE),
        "TORCH_HOME": str(VB_CACHE / "torch"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
    })
    log_path = job_dir / "eval.log"
    with log_path.open("w", encoding="utf-8") as lf:
        subprocess.run(
            [str(VB_PY), "-Bu", "-c", EVAL_BASE_CODE, str(VB_INFO), str(inp_dir), str(job_dir), dim, str(gpu_slot)],
            cwd=str(VB_REPO),
            env=env,
            stdout=lf,
            stderr=subprocess.STDOUT,
            check=True,
        )
    if not dest.exists():
        raise RuntimeError(f"Expected {dest} not created; see {log_path}")
    return dest


def run_vbench_semantic_job(metric: str, tag: str, entries: list, raw_dir: Path, gpu_slot: int):
    job_dir = raw_dir / "semantic" / f"{metric}_{tag}"
    job_dir.mkdir(parents=True, exist_ok=True)
    inp_json = job_dir / "input.json"
    out_json = job_dir / "results.json"
    if out_json.exists() and out_json.stat().st_size > 10:
        return out_json

    atomic_json(inp_json, entries)
    tag2text_ckpt = SEM_ASSETS / "caption_model/tag2text_swin_14m.pth"
    if not tag2text_ckpt.exists() or tag2text_ckpt.stat().st_size < 4_000_000_000:
        tag2text_ckpt = SEM_ASSETS / "caption_model/tag2text_official_model_only.pth"

    env = clean_env({
        "PYTHONPATH": f"{SEM_ASSETS / 'python'}:{VB_REPO}:{SEM_ROOT}",
        "VBENCH_CACHE_DIR": str(SEM_ASSETS),
        "HF_HOME": str(SEM_ASSETS / "hf"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "TAG2TEXT_INFERENCE_CHECKPOINT": str(tag2text_ckpt),
        "TAG2TEXT_SKIP_REDUNDANT_BERT_INIT": "1",
    })
    log_path = job_dir / "eval.log"
    with log_path.open("w", encoding="utf-8") as lf:
        subprocess.run(
            [str(VB_PY), "-Bu", "-c", EVAL_SEM_CODE, metric, str(inp_json), str(out_json), str(gpu_slot)],
            cwd=str(SEM_ROOT),
            env=env,
            stdout=lf,
            stderr=subprocess.STDOUT,
            check=True,
        )
    return out_json


def to_pct(dim: str, val: float) -> float:
    # VBench imaging_quality raw per-video values can be 0..100 while overall can be 0..1 or 0..100
    if dim == "imaging_quality" and val > 1.5:
        return float(val)
    if val <= 1.5:
        return float(val) * 100.0
    return float(val)


def parse_base_results(path: Path, dim: str):
    data = json.loads(path.read_text(encoding="utf-8"))
    overall, rows = data[dim]
    per_id = {}
    for r in rows:
        vp = r.get("video_path")
        vr = r.get("video_results")
        if isinstance(vp, str) and isinstance(vr, (int, float)) and math.isfinite(vr) and vr != -1:
            per_id[Path(vp).stem] = to_pct(dim, float(vr))
    return per_id


def parse_semantic_results(path: Path, metric: str):
    data = json.loads(path.read_text(encoding="utf-8"))
    _, rows = data[metric]
    # video_path format: .../videos/{group}/{id}.mp4
    out = {g: {} for g in GROUPS}
    for r in rows:
        vp = Path(r["video_path"])
        g = vp.parent.name
        sid = vp.stem
        vr = r["video_results"]
        if g in out and isinstance(vr, (int, float)) and math.isfinite(vr) and vr != -1:
            out[g][sid] = to_pct(metric, float(vr))
    return out


def collect_latencies(videos_dir: Path, out_csv: Path):
    rows = []
    by_group = {g: [] for g in GROUPS}
    for g in GROUPS:
        seen = {}
        for p in sorted((videos_dir / g).glob("timings_gpu*.jsonl")):
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                seen[rec["id"]] = rec
        for sid, rec in sorted(seen.items()):
            rows.append(rec)
            by_group[g].append(rec)

    if rows:
        tmp = out_csv.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        tmp.replace(out_csv)

    summary = {}
    for g in GROUPS:
        items = by_group[g]
        if not items:
            continue
        dit_vals = [x["dit_s"] for x in items]
        vae_vals = [x["vae_s"] for x in items]
        tot_vals = [x["total_s"] for x in items]
        summary[g] = {
            "count": len(items),
            "dit_calls": int(items[0]["dit_calls"]),
            "cfg_steps": int(items[0]["cfg_steps"]),
            "dit_mean_s": round(mean(dit_vals), 3),
            "dit_median_s": round(median(dit_vals), 3),
            "vae_mean_s": round(mean(vae_vals), 3),
            "total_mean_s": round(mean(tot_vals), 3),
            "total_median_s": round(median(tot_vals), 3),
        }
    if "fp4v8_d0" in summary and "fp4v8_d9" in summary:
        d0_dit = summary["fp4v8_d0"]["dit_mean_s"]
        d9_dit = summary["fp4v8_d9"]["dit_mean_s"]
        d0_tot = summary["fp4v8_d0"]["total_mean_s"]
        d9_tot = summary["fp4v8_d9"]["total_mean_s"]
        summary["d9_vs_d0_speedup"] = {
            "dit_time_reduction_pct": round((1.0 - d9_dit / d0_dit) * 100.0, 2),
            "dit_speedup_x": round(d0_dit / d9_dit, 4),
            "e2e_time_reduction_pct": round((1.0 - d9_tot / d0_tot) * 100.0, 2),
            "e2e_speedup_x": round(d0_tot / d9_tot, 4),
        }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-manifest", type=Path, required=True)
    ap.add_argument("--videos-dir", type=Path, required=True)
    ap.add_argument("--scores-dir", type=Path, required=True)
    ap.add_argument("--n-gpus", type=int, default=2)
    args = ap.parse_args()

    t0 = time.time()
    manifest = json.loads(args.eval_manifest.read_text(encoding="utf-8"))
    raw_dir = args.scores_dir / "vbench1_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # 1. Paired fidelity (PSNR, SSIM, Pixel-MSE, HF-MSE vs bf16_d0)
    fidelity_rows = compute_paired_fidelity(manifest, args.videos_dir, args.scores_dir / "fidelity_paired.csv")

    # 2. VBench 1.0 base 6 dimensions (parallelized across 2 GPUs)
    cohorts = manifest["cohorts"]
    base_jobs = []
    for cohort_name in ["vbench1_64", "held_long_8"]:
        ids = cohorts[cohort_name]
        for dim in BASE_6_DIMS:
            for g in GROUPS:
                base_jobs.append((dim, cohort_name, g, ids))

    print(f"[vbench] running {len(base_jobs)} base-6 jobs across {args.n_gpus} GPUs ...", flush=True)
    base_scores = {"vbench1_64": {d: {} for d in BASE_6_DIMS}, "held_long_8": {d: {} for d in BASE_6_DIMS}}
    import queue as _q
    gpu_slots = _q.Queue()
    for gi in range(args.n_gpus):
        gpu_slots.put(gi)

    def _run_base(job):
        dim, cohort_name, g, ids = job
        gpu_slot = gpu_slots.get()
        try:
            dest = run_vbench_base_job(dim, cohort_name, g, ids, args.videos_dir, raw_dir, gpu_slot)
            return dim, cohort_name, g, parse_base_results(dest, dim)
        finally:
            gpu_slots.put(gpu_slot)

    with ThreadPoolExecutor(max_workers=args.n_gpus) as pool:
        futs = [pool.submit(_run_base, job) for job in base_jobs]
        done = 0
        for fut in as_completed(futs):
            dim, cohort_name, g, per_id = fut.result()
            base_scores[cohort_name][dim][g] = per_id
            done += 1
            if done % 6 == 0 or done == len(base_jobs):
                print(f"[vbench] base-6 progress {done}/{len(base_jobs)} ({time.time()-t0:.0f}s)", flush=True)

    # 3. VBench 1.0 semantic 2 dimensions (scene on 20 matched, overall_consistency on 20 matched + all 64 + 8 held)
    samples_by_id = {s["id"]: s for s in manifest["samples"]}
    scene_entries = []
    for sid in cohorts["scene"]:
        s = samples_by_id[sid]
        scene_entries.append({
            "prompt_en": s["prompt"],
            "dimension": ["scene"],
            "auxiliary_info": {"scene": s["auxiliary_info"]["scene"]},
            "video_list": [str((args.videos_dir / g / f"{sid}.mp4").resolve()) for g in GROUPS],
        })

    overall_all_entries = []
    for sid in cohorts["vbench1_64"] + cohorts["held_long_8"]:
        s = samples_by_id[sid]
        overall_all_entries.append({
            "prompt_en": s["prompt"],
            "dimension": ["overall_consistency"],
            "video_list": [str((args.videos_dir / g / f"{sid}.mp4").resolve()) for g in GROUPS],
        })

    print(f"[vbench] running semantic dims in parallel: scene ({len(scene_entries)} prompts, gpu0) & overall_consistency ({len(overall_all_entries)} prompts, gpu1) ...", flush=True)
    with ThreadPoolExecutor(max_workers=min(2, args.n_gpus)) as pool:
        f_scene = pool.submit(run_vbench_semantic_job, "scene", "matched20", scene_entries, raw_dir, 0)
        f_overall = pool.submit(run_vbench_semantic_job, "overall_consistency", "all72", overall_all_entries, raw_dir, min(1, args.n_gpus - 1))
        scene_out = parse_semantic_results(f_scene.result(), "scene")
        overall_out = parse_semantic_results(f_overall.result(), "overall_consistency")

    # 4. Aggregate VBench scores for 3 views: vbench1_64 (full), legacy_24 (compatible slice), held_long_8
    legacy_set = set(cohorts["legacy_24"])
    scene_64_ids = list(cohorts["scene"])
    scene_24_ids = [sid for sid in scene_64_ids if sid in legacy_set]
    overall_64_matched_ids = list(cohorts["overall_consistency"])
    overall_24_matched_ids = [sid for sid in overall_64_matched_ids if sid in legacy_set]
    vb64_ids = list(cohorts["vbench1_64"])
    held8_ids = list(cohorts["held_long_8"])

    def summarize_vbench_view(id_list, scene_ids, overall_ids, cohort_key="vbench1_64"):
        table = {}
        for g in GROUPS:
            row = {}
            for d in BASE_6_DIMS:
                vals = [base_scores[cohort_key][d][g][sid] for sid in id_list if sid in base_scores[cohort_key][d][g]]
                row[d] = round(mean(vals), 4) if vals else None
            if scene_ids:
                s_vals = [scene_out[g][sid] for sid in scene_ids if sid in scene_out[g]]
                row["scene"] = round(mean(s_vals), 4) if s_vals else None
            else:
                row["scene"] = None
            o_vals = [overall_out[g][sid] for sid in overall_ids if sid in overall_out[g]]
            row["overall_consistency"] = round(mean(o_vals), 4) if o_vals else None
            o_all_vals = [overall_out[g][sid] for sid in id_list if sid in overall_out[g]]
            row["overall_consistency_all_videos"] = round(mean(o_all_vals), 4) if o_all_vals else None

            base6_vals = [row[d] for d in BASE_6_DIMS if row[d] is not None]
            all8_vals = [row[d] for d in ALL_8_DIMS if row[d] is not None]
            row["avg_6dim"] = round(mean(base6_vals), 4) if len(base6_vals) == 6 else None
            row["avg_8dim"] = round(mean(all8_vals), 4) if len(all8_vals) == 8 else None
            table[g] = row

        # Paired D9 - D0 per-dimension delta on exact shared video IDs
        d9_minus_d0 = {}
        for d in BASE_6_DIMS:
            shared = [sid for sid in id_list if sid in base_scores[cohort_key][d]["fp4v8_d0"] and sid in base_scores[cohort_key][d]["fp4v8_d9"]]
            d9_minus_d0[d] = round(mean([base_scores[cohort_key][d]["fp4v8_d9"][sid] - base_scores[cohort_key][d]["fp4v8_d0"][sid] for sid in shared]), 4) if shared else None
        if scene_ids:
            shared_s = [sid for sid in scene_ids if sid in scene_out["fp4v8_d0"] and sid in scene_out["fp4v8_d9"]]
            d9_minus_d0["scene"] = round(mean([scene_out["fp4v8_d9"][sid] - scene_out["fp4v8_d0"][sid] for sid in shared_s]), 4) if shared_s else None
        shared_o = [sid for sid in overall_ids if sid in overall_out["fp4v8_d0"] and sid in overall_out["fp4v8_d9"]]
        d9_minus_d0["overall_consistency"] = round(mean([overall_out["fp4v8_d9"][sid] - overall_out["fp4v8_d0"][sid] for sid in shared_o]), 4) if shared_o else None
        if table["fp4v8_d9"]["avg_6dim"] is not None and table["fp4v8_d0"]["avg_6dim"] is not None:
            d9_minus_d0["avg_6dim"] = round(table["fp4v8_d9"]["avg_6dim"] - table["fp4v8_d0"]["avg_6dim"], 4)
        if table["fp4v8_d9"]["avg_8dim"] is not None and table["fp4v8_d0"]["avg_8dim"] is not None:
            d9_minus_d0["avg_8dim"] = round(table["fp4v8_d9"]["avg_8dim"] - table["fp4v8_d0"]["avg_8dim"], 4)

        return {
            "counts": {"videos": len(id_list), "scene_videos": len(scene_ids), "overall_consistency_videos": len(overall_ids)},
            "groups": table,
            "paired_d9_minus_d0": d9_minus_d0,
        }

    # Per-video CSV for all 72 videos x 4 groups
    pv_rows = []
    for s in manifest["samples"]:
        sid = s["id"]
        ck = s["subset"]
        for g in GROUPS:
            row = {
                "id": sid,
                "eval_idx": s["eval_idx"],
                "subset": ck,
                "is_legacy_24": bool(s["is_legacy_24"]),
                "group": g,
            }
            for d in BASE_6_DIMS:
                row[d] = base_scores[ck][d][g].get(sid, "")
            row["scene"] = scene_out[g].get(sid, "")
            row["overall_consistency"] = overall_out[g].get(sid, "")
            pv_rows.append(row)

    pv_csv = args.scores_dir / "vbench1_per_video.csv"
    tmp_pv = pv_csv.with_suffix(".tmp")
    with tmp_pv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pv_rows[0].keys()))
        w.writeheader()
        w.writerows(pv_rows)
    tmp_pv.replace(pv_csv)

    # Summarize paired fidelity by subset and group
    def summarize_fidelity(subset_filter=None, legacy_only=False):
        out = {}
        for g in ["fp4_nocal_d0", "fp4v8_d0", "fp4v8_d9"]:
            sub = [
                r for r in fidelity_rows
                if r["group"] == g
                and (subset_filter is None or r["subset"] == subset_filter)
                and (not legacy_only or r["is_legacy_24"] == "True")
            ]
            if not sub:
                continue
            out[g] = {
                "count": len(sub),
                "psnr_mean": round(mean(float(r["psnr"]) for r in sub), 4),
                "ssim_mean": round(mean(float(r["ssim"]) for r in sub), 5),
                "pixel_mse_mean": round(mean(float(r["pixel_mse"]) for r in sub), 6),
                "hf_mse_mean": round(mean(float(r["hf_mse"]) for r in sub), 7),
            }
        return out

    latency_summary = collect_latencies(args.videos_dir, args.scores_dir / "latency_summary.csv")

    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol": manifest["protocol"],
        "vbench1_64_full": summarize_vbench_view(vb64_ids, scene_64_ids, overall_64_matched_ids, "vbench1_64"),
        "vbench1_24_legacy_slice": summarize_vbench_view(list(cohorts["legacy_24"]), scene_24_ids, overall_24_matched_ids, "vbench1_64"),
        "held_long_8": summarize_vbench_view(held8_ids, [], held8_ids, "held_long_8"),
        "paired_fidelity_vs_bf16_d0": {
            "all_72": summarize_fidelity(None, False),
            "vbench1_64": summarize_fidelity("vbench1_64", False),
            "legacy_24": summarize_fidelity("vbench1_64", True),
            "held_long_8": summarize_fidelity("held_long_8", False),
        },
        "latency": latency_summary,
        "scoring_elapsed_s": round(time.time() - t0, 1),
    }
    atomic_json(args.scores_dir / "summary_all_metrics.json", summary)
    print(f"[vbench] ALL SCORING DONE in {time.time()-t0:.1f}s -> {args.scores_dir / 'summary_all_metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
