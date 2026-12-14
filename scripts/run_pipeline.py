#!/usr/bin/env python3
"""End-to-end independent pipeline orchestrator for Wan2.1 post-RoPE v8-t50 (512+64).

Strictly honors all guardrails:
  - Writes ONLY inside EXP_DIR (configured via WAN_EXP_DIR).
  - Source model/data/code directories remain strictly read-only.
  - Zero reuse of old latents, contexts, perms, weights, or videos.
  - Waits for 2 sustained-idle RTX A6000 GPUs (0 compute apps, <=512 MiB, <=5% util for 3 consecutive 30s checks).
  - Live HTML monitor runs continuously from start through completion, then generates final PNG+HTML visualizations.
"""
import argparse
import csv
import fcntl
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

EXP_DIR = Path(os.environ.get("WAN_EXP_DIR", "./outputs/wan_v8t50_post_rope"))
REPO_ROOT = Path(__file__).resolve().parent.parent
CODE_ROOT = Path(os.environ.get("WAN_CODE_ROOT", str(REPO_ROOT)))
WAN_SRC = Path(os.environ.get("WAN_SRC_DIR", str(CODE_ROOT / "third_party/Wan2.1/wan")))
MODEL_DIR = Path(os.environ.get("WAN_MODEL_DIR", "./models/Wan2.1-T2V-1.3B"))
REPRO_PY = Path(os.environ.get("WAN_REPRO_PY", sys.executable))
EVAL_PY = Path(os.environ.get("WAN_EVAL_PY", sys.executable))

sys.path.insert(0, str(Path(__file__).resolve().parent))
viz_mod = importlib.import_module("07_build_monitor_and_viz")


def atomic_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def set_stage(exp_dir: Path, stage: str, detail: str = "", locked_gpus=None, **extra):
    payload = {
        "stage": stage,
        "detail": detail,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "updated_unix": time.time(),
        "pid": os.getpid(),
    }
    if locked_gpus is not None:
        payload["locked_gpus"] = locked_gpus
    payload.update(extra)
    atomic_json(exp_dir / "stage.json", payload)
    print(f"[pipeline] STAGE={stage} | {detail}", flush=True)
    try:
        viz_mod.write_monitor_snapshot(exp_dir)
    except Exception as e:
        print(f"[pipeline] monitor snapshot warn: {e}", flush=True)


def query_idle_a6000():
    def _q(kind, fields):
        out = subprocess.check_output(
            ["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"],
            text=True, timeout=10,
        )
        return [[c.strip() for c in row] for row in csv.reader(out.splitlines()) if row]

    busy_uuids = {r[0] for r in _q("compute-apps", "gpu_uuid,pid") if r}
    idle = []
    all_gpus = []
    for idx, uuid, name, mem, util in _q("gpu", "index,uuid,name,memory.used,utilization.gpu"):
        rec = {
            "index": int(idx),
            "uuid": uuid,
            "name": name,
            "mem_mib": int(mem),
            "util_pct": int(util),
            "busy": uuid in busy_uuids,
        }
        all_gpus.append(rec)
        if "RTX A6000" in name and (not rec["busy"]) and rec["mem_mib"] <= 512 and rec["util_pct"] <= 5:
            idle.append(rec)
    return idle, all_gpus


def wait_for_two_idle_gpus(exp_dir: Path, preferred_uuids=None, poll_s=30, confirm_streak=3):
    """Wait until >=2 A6000 GPUs are completely idle for `confirm_streak` consecutive checks."""
    streak = 0
    candidate_pair = None
    while True:
        idle, all_g = query_idle_a6000()
        idle_by_uuid = {g["uuid"]: g for g in idle}

        chosen = None
        if preferred_uuids and all(u in idle_by_uuid for u in preferred_uuids):
            chosen = tuple(preferred_uuids)
        elif len(idle) >= 2:
            chosen = tuple(g["uuid"] for g in sorted(idle, key=lambda x: x["index"])[:2])

        if chosen is not None:
            if chosen == candidate_pair:
                streak += 1
            else:
                candidate_pair = chosen
                streak = 1
            idx_list = [idle_by_uuid[u]["index"] for u in chosen]
            set_stage(
                exp_dir,
                "confirming_2_idle_gpus",
                f"GPU {idx_list} idle streak {streak}/{confirm_streak}",
                locked_gpus=idx_list,
            )
            if streak >= confirm_streak:
                print(f"[pipeline] Acquired 2 sustained-idle GPUs: idx={idx_list}, uuids={list(chosen)}", flush=True)
                return list(chosen), idx_list
        else:
            streak = 0
            candidate_pair = None
            busy_summary = ", ".join(
                f"GPU{g['index']}:{'BUSY' if g['busy'] else 'FREE'}({g['mem_mib']}M/{g['util_pct']}%)"
                for g in all_g
            )
            set_stage(
                exp_dir,
                "waiting_for_2_idle_gpus",
                f"need 2 idle GPUs, currently {len(idle)} idle | {busy_summary}",
            )
        time.sleep(poll_s)


def base_env(cuda_visible: str):
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": cuda_visible,
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "PYTHONUNBUFFERED": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    return env


def run_parallel_two_workers(exp_dir: Path, tag: str, cmd0: list, cmd1: list, uuids: list):
    logs_dir = exp_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log0 = (logs_dir / f"{tag}_rank0.log").open("a", encoding="utf-8")
    log1 = (logs_dir / f"{tag}_rank1.log").open("a", encoding="utf-8")
    p0 = subprocess.Popen(cmd0, env=base_env(uuids[0]), stdout=log0, stderr=subprocess.STDOUT)
    p1 = subprocess.Popen(cmd1, env=base_env(uuids[1]), stdout=log1, stderr=subprocess.STDOUT)
    print(f"[pipeline] launched {tag}: rank0 pid={p0.pid} ({uuids[0]}), rank1 pid={p1.pid} ({uuids[1]})", flush=True)
    rc0 = p0.wait()
    rc1 = p1.wait()
    log0.close()
    log1.close()
    if rc0 != 0 or rc1 != 0:
        raise RuntimeError(f"{tag} failed: rank0 rc={rc0}, rank1 rc={rc1} (see logs/{tag}_rank*.log)")


def run_single(exp_dir: Path, tag: str, cmd: list, cuda_visible: str):
    logs_dir = exp_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    with (logs_dir / f"{tag}.log").open("a", encoding="utf-8") as lf:
        print(f"[pipeline] running {tag} on CUDA_VISIBLE_DEVICES={cuda_visible}", flush=True)
        subprocess.run(cmd, env=base_env(cuda_visible), stdout=lf, stderr=subprocess.STDOUT, check=True)


def ensure_monitor_running(exp_dir: Path):
    mon_dir = exp_dir / "monitor"
    mon_dir.mkdir(parents=True, exist_ok=True)
    pid_file = mon_dir / "monitor.pid"
    if pid_file.exists():
        try:
            pid = int(pid_file.read_text().strip())
            os.kill(pid, 0)
            return
        except Exception:
            pass
    log_f = (mon_dir / "monitor.log").open("a", encoding="utf-8")
    subprocess.Popen(
        [str(REPRO_PY), "-u", str(exp_dir / "scripts/monitor_server.py"), "--exp-dir", str(exp_dir), "--interval", "15"],
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    time.sleep(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-dir", type=Path, default=EXP_DIR)
    ap.add_argument("--poll-s", type=int, default=30)
    ap.add_argument("--confirm-streak", type=int, default=3)
    args = ap.parse_args()
    exp_dir = args.exp_dir
    exp_dir.mkdir(parents=True, exist_ok=True)

    lock_f = (exp_dir / "pipeline.lock").open("w")
    try:
        fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("[pipeline] another pipeline instance already holds pipeline.lock", flush=True)
        return
    (exp_dir / "pipeline.pid").write_text(f"{os.getpid()}\n", encoding="utf-8")

    ensure_monitor_running(exp_dir)
    scripts = exp_dir / "scripts"
    data_dir = exp_dir / "data"
    ctx_dir = data_dir / "contexts"
    x0_dir = data_dir / "latents"
    p1_dir = exp_dir / "calibration/phase1_perm"
    p2_dir = exp_dir / "calibration/phase2_v8t50_post_rope"
    vid_dir = exp_dir / "videos"
    score_dir = exp_dir / "scores"

    prompts_json = data_dir / "prompts_512_64.json"
    eval_manifest = data_dir / "eval_prompts_64vbench_8held.json"
    if not prompts_json.exists() or not eval_manifest.exists():
        set_stage(exp_dir, "building_manifests", "creating 512+64 dataset & 64+8 eval manifests")
        subprocess.run([str(REPRO_PY), "-u", str(scripts / "01_build_manifests.py"), "--out-dir", str(data_dir)], check=True)

    uuids, idxs = None, None
    try:
        # ---- Stage 1a: T5 contexts (577 files) ----
        if len(list(ctx_dir.glob("*.pt"))) < 577 or not (ctx_dir / "meta.json").exists():
            uuids, idxs = wait_for_two_idle_gpus(exp_dir, uuids, args.poll_s, args.confirm_streak)
            set_stage(exp_dir, "stage1a_t5_contexts", "encoding 512 train + 64 held + zh negative T5 contexts", locked_gpus=idxs)
            run_single(
                exp_dir, "stage1a_ctx",
                [str(REPRO_PY), "-u", str(scripts / "02_prepare_path1_x0_ctx.py"),
                 "--stage", "ctx", "--model-dir", str(MODEL_DIR), "--wan-src", str(WAN_SRC),
                 "--prompts-json", str(prompts_json), "--ctx-dir", str(ctx_dir), "--x0-dir", str(x0_dir)],
                uuids[0],
            )

        # ---- Stage 1b: Path-1 BF16 clean x0 ONLY (576 files, 2 GPUs) ----
        if len(list(x0_dir.glob("*.pt"))) < 576:
            uuids, idxs = wait_for_two_idle_gpus(exp_dir, uuids, args.poll_s, args.confirm_streak)
            set_stage(exp_dir, "stage1b_path1_x0", "generating 576 clean x0 latents (ONLY x0+ctx, 2 GPUs)", locked_gpus=idxs)
            base_cmd = [
                str(REPRO_PY), "-u", str(scripts / "02_prepare_path1_x0_ctx.py"),
                "--stage", "x0", "--n-gpus", "2", "--model-dir", str(MODEL_DIR), "--wan-src", str(WAN_SRC),
                "--prompts-json", str(prompts_json), "--ctx-dir", str(ctx_dir), "--x0-dir", str(x0_dir),
            ]
            run_parallel_two_workers(exp_dir, "stage1b_x0", base_cmd + ["--rank", "0"], base_cmd + ["--rank", "1"], uuids)
        if len(list(x0_dir.glob("*.pt"))) != 576:
            raise RuntimeError(f"Expected 576 x0 latents, found {len(list(x0_dir.glob('*.pt')))}")

        # ---- Stage 2a: Phase 1 fresh perm (30 layers, 2 GPUs) ----
        if len(list(p1_dir.glob("L*_params.pt"))) < 30:
            uuids, idxs = wait_for_two_idle_gpus(exp_dir, uuids, args.poll_s, args.confirm_streak)
            set_stage(exp_dir, "stage2a_phase1_perm", "searching fresh 30-layer perm on disjoint held_0..63 (2 GPUs)", locked_gpus=idxs)
            base_cmd = [
                str(REPRO_PY), "-u", str(scripts / "03_calibrate_phase1_perm.py"),
                "--code-root", str(CODE_ROOT), "--n-gpus", "2", "--sub-batch-layers", "2",
                "--model-dir", str(MODEL_DIR), "--wan-src", str(WAN_SRC),
                "--ctx-dir", str(ctx_dir), "--x0-dir", str(x0_dir), "--out-dir", str(p1_dir),
            ]
            run_parallel_two_workers(exp_dir, "stage2a_perm", base_cmd + ["--rank", "0"], base_cmd + ["--rank", "1"], uuids)
        if len(list(p1_dir.glob("L*_params.pt"))) != 30:
            raise RuntimeError("Phase 1 perm did not produce 30 layers")

        # ---- Stage 2b: Phase 2 post-RoPE v8-t50 per-block calibration (30 layers, 2 GPUs, NO E2E) ----
        if len(list(p2_dir.glob("L*_params.pt"))) < 30 or not (p2_dir / "results_rank0.json").exists() or not (p2_dir / "results_rank1.json").exists():
            uuids, idxs = wait_for_two_idle_gpus(exp_dir, uuids, args.poll_s, args.confirm_streak)
            set_stage(exp_dir, "stage2b_phase2_v8t50_post_rope", "30-layer post-RoPE v8-t50 calibration (512 train / 64 disjoint held, 2x15L)", locked_gpus=idxs)
            base_cmd = [
                str(REPRO_PY), "-u", str(scripts / "04_calibrate_phase2_v8t50.py"),
                "--code-root", str(CODE_ROOT), "--n-gpus", "2",
                "--model-dir", str(MODEL_DIR), "--wan-src", str(WAN_SRC),
                "--ctx-dir", str(ctx_dir), "--x0-dir", str(x0_dir),
                "--perm-dir", str(p1_dir), "--out-dir", str(p2_dir),
                "--n-train-steps", "400", "--batch-size", "16", "--n-train-prompts", "512",
                "--eval-interval", "50", "--n-held-t", "50", "--n-held-per-t", "2",
            ]
            run_parallel_two_workers(exp_dir, "stage2b_v8t50", base_cmd + ["--rank", "0"], base_cmd + ["--rank", "1"], uuids)

        # ---- Stage 3a: Generate 4 groups x 72 videos = 288 videos (D0 + D9 + baselines) ----
        groups = ["bf16_d0", "fp4_nocal_d0", "fp4v8_d0", "fp4v8_d9"]
        need_vids = any(len(list((vid_dir / g).glob("*.mp4"))) < 72 for g in groups)
        if need_vids:
            uuids, idxs = wait_for_two_idle_gpus(exp_dir, uuids, args.poll_s, args.confirm_streak)
            set_stage(exp_dir, "stage3a_video_generation", "generating 4 groups x 72 videos (bf16_d0, fp4_nocal_d0, fp4v8_d0, fp4v8_d9)", locked_gpus=idxs)
            base_cmd = [
                str(REPRO_PY), "-u", str(scripts / "05_eval_generate_videos.py"),
                "--code-root", str(CODE_ROOT), "--n-gpus", "2",
                "--model-dir", str(MODEL_DIR), "--wan-src", str(WAN_SRC),
                "--v8-dir", str(p2_dir), "--eval-manifest", str(eval_manifest),
                "--out-dir", str(vid_dir), "--groups", ",".join(groups),
            ]
            run_parallel_two_workers(exp_dir, "stage3a_videos", base_cmd + ["--rank", "0"], base_cmd + ["--rank", "1"], uuids)

        # ---- Stage 3b: Offline 8-dim VBench 1.0 + paired PSNR/SSIM/MSE/HF-MSE scoring ----
        if not (score_dir / "summary_all_metrics.json").exists():
            uuids, idxs = wait_for_two_idle_gpus(exp_dir, uuids, args.poll_s, args.confirm_streak)
            set_stage(exp_dir, "stage3b_offline_scoring", "scoring offline 8-dim VBench 1.0 + paired fidelity + latency (2 GPUs)", locked_gpus=idxs)
            run_single(
                exp_dir, "stage3b_score",
                [str(REPRO_PY), "-u", str(scripts / "06_score_vbench_and_fidelity.py"),
                 "--eval-manifest", str(eval_manifest), "--videos-dir", str(vid_dir),
                 "--scores-dir", str(score_dir), "--n-gpus", "2"],
                f"{uuids[0]},{uuids[1]}",
            )

        # ---- Stage 4: Final PNG + HTML + Markdown Visualizations ----
        set_stage(exp_dir, "stage4_final_visualization", "rendering 5 high-DPI PNG charts + final_report.html + FINAL_REPORT.md", locked_gpus=idxs)
        run_single(
            exp_dir, "stage4_viz",
            [str(EVAL_PY), "-u", str(scripts / "07_build_monitor_and_viz.py"),
             "--exp-dir", str(exp_dir), "--mode", "final"],
            "",
        )

        set_stage(exp_dir, "complete", "all calibration, 4-group D0/D9 video gen, offline scoring & visualizations complete", locked_gpus=idxs)
        print("[pipeline] ALL STAGES COMPLETED SUCCESSFULLY!", flush=True)
    except Exception as e:
        set_stage(exp_dir, "failed", f"{type(e).__name__}: {e}", locked_gpus=idxs)
        raise


if __name__ == "__main__":
    main()
