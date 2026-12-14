# Wan2.1-T2V-1.3B Post-RoPE `v8-t50` FP4 Attention Calibration & D0/D9 Evaluation Pipeline

Clean, self-contained experiment pipeline for independent per-block **post-RoPE `v8-t50`** NVFP4 attention calibration and 4-group (`bf16_d0`, `fp4_nocal_d0`, `fp4v8_d0`, `fp4v8_d9`) video evaluation on **Wan2.1-T2V-1.3B** (`832×448`, `77` frames, `50` UniPC steps, `shift=8.0`, `guide_scale=6.0`, `fps=16`).

## Method Overview

- **Post-RoPE Dense Transform (`v8-t50`)**:
  - **Q/K path**: `norm_q/norm_k` -> fixed Phase 1 `pair_permutation` -> 3D `wan_rope_apply` -> per-head learnable dense matrix `M_q` (`[12, 128, 128]`) on Q and `M_q^{-T}` on K -> FastVideo Triton NVFP4 fake-quant attention kernel (`smooth_k=True`, `two_level_quant_P=True`).
  - **V/O path**: `V @ M_v` before FP4 kernel, `Out @ M_v^{-1}` after FP4 kernel (`DenseInvertibleTransform`).
  - Placing dense `M_q / M_q^{-T}` **after** RoPE strictly preserves exact relative-position inner products $(Q'_m)^T K'_n = (R_m q_m)^T M_q M_q^{-1} (R_n k_n) = (R_m q_m)^T (R_n k_n)$ across all token positions $(m, n)$.
- **Zero-Leakage Stratified Calibration Dataset (`512 train + 64 disjoint held`)**:
  - Balanced 50/50 OpenVidHD + VideoUFO (`256 + 256` train, `32 + 32` strictly disjoint held; 0 source-video overlap, 0 VideoUFO topic overlap, 0 VBench prompt overlap).
  - Path-1 clean latent `x0` + T5 `ctx` only (no bulky multi-step trajectory caches).
- **4-Group Video Evaluation & Offline Scoring**:
  - `bf16_d0`: Native SDPA BF16, 50-step full CFG (`100` DiT forwards).
  - `fp4_nocal_d0`: Identity FastVideo NVFP4 kernel, 50-step full CFG (`100` DiT forwards).
  - `fp4v8_d0`: Calibrated post-RoPE `v8-t50` weights, 50-step full CFG (`100` DiT forwards).
  - `fp4v8_d9`: Same post-RoPE `v8-t50` weights with CFG disabled on the final 9 steps (`91` DiT forwards).
  - Evaluates `72` prompts/group (`64` stratified VBench 1.0 + `8` independent held long captions = `288` videos total) with offline 8-dim VBench 1.0 + paired `PSNR / SSIM / Pixel-MSE / 4×4 HF-MSE` vs same-run `bf16_d0`.

## Repository Structure

```text
.
├── patches/
│   └── nvfp4_utils_sm86.diff          # Software E4M3FN RTNE scale rounding fallback for SM86 GPUs (e.g. RTX A6000)
└── scripts/
    ├── 01_build_manifests.py          # Stratified 512 train / 64 disjoint held & 72-prompt eval manifest builder
    ├── 02_prepare_path1_x0_ctx.py     # T5 text contexts + Path-1 BF16 clean latent x0 generation (2 GPUs)
    ├── 03_calibrate_phase1_perm.py    # Fresh 30-layer Phase 1 pair permutation search on disjoint held_0..63
    ├── 04_calibrate_phase2_v8t50.py   # 30-layer Phase 2 post-RoPE v8-t50 calibration (400 steps, batch 16, 50-t held)
    ├── 05_eval_generate_videos.py     # 4-group video generator (bf16_d0 / fp4_nocal_d0 / fp4v8_d0 / fp4v8_d9)
    ├── 06_score_vbench_and_fidelity.py# Offline 8-dim VBench 1.0 + paired PSNR/SSIM/MSE/HF-MSE + latency aggregator
    ├── 07_build_monitor_and_viz.py    # Live HTML dashboard snapshot builder + 5 high-DPI matplotlib charts & report
    ├── monitor_server.py              # Lightweight localhost HTTP monitor server (auto-refreshing dashboard)
    ├── run_pipeline.py                # End-to-end 2-GPU orchestrator with sustained-idle GPU guard & resumability
    └── make_compare_2x2.py            # Native 1:1 (1668x1016) 2x2 side-by-side comparison MP4 builder (CPU ffmpeg)
```

## Configuration & Usage

All environment paths are configurable via environment variables (no hardcoded private paths):

| Environment Variable | Default | Purpose |
| :--- | :--- | :--- |
| `WAN_EXP_DIR` | `./outputs/wan_v8t50_post_rope` | Output directory for manifests, latents, checkpoints, videos, scores, logs |
| `WAN_CODE_ROOT` | `./third_party/attention_qat_rotate` | Upstream `attention_qat_rotate` codebase (containing `Wan2.1/wan`, `rope_qk_calib`, `FastVideo`) |
| `WAN_MODEL_DIR` | `./models/Wan2.1-T2V-1.3B` | Local Wan2.1-T2V-1.3B checkpoint directory |
| `WAN_RAW_DATA_DIR` | `./data/raw` | Directory with `openvidhd_prefix.csv` & `videoufo_prefix.csv` |
| `WAN_VBENCH_DIR` | `./assets/vbench` | Offline VBench 1.0 base repo/cache/env (`bench-src`, `cache`, `eval-env`) |
| `WAN_VBENCH_SEM_DIR` | `./assets/vbench_semantic` | Offline semantic evaluator weights (`Tag2Text` for `scene`, `ViCLIP` for `overall_consistency`) |
| `WAN_LEGACY_24_REF` | *(optional)* | Optional `protocol.json` to anchor a 24-prompt legacy comparison slice inside the 64-video VBench set |
| `WAN_REPRO_PY` | current Python | Python binary for Wan2.1 calibration & video generation |
| `WAN_EVAL_PY` | current Python | Python binary for offline VBench 1.0 & visualization rendering |

### SM86 (RTX A6000 / Ampere) Compatibility Patch

FastVideo's original `nvfp4_utils.py` casts E4M3FN scales with hardware `tl.float8e4nv` (requiring SM89+ Ada/Hopper). On SM86 GPUs, copy `triton_kernels/` into `$WAN_EXP_DIR/kernels/triton_kernels/` and apply `patches/nvfp4_utils_sm86.diff`:

```bash
mkdir -p "$WAN_EXP_DIR/kernels"
cp -r "$WAN_CODE_ROOT/FastVideo/fastvideo-kernel/python/fastvideo_kernel/triton_kernels" "$WAN_EXP_DIR/kernels/"
patch -d "$WAN_EXP_DIR/kernels/triton_kernels" -p5 < patches/nvfp4_utils_sm86.diff
```

`03_calibrate_phase1_perm.py`, `04_calibrate_phase2_v8t50.py`, and `05_eval_generate_videos.py` automatically prefer `$WAN_EXP_DIR/kernels/triton_kernels/` when present while leaving `$WAN_CODE_ROOT` untouched.

### Running the Full Pipeline

```bash
export WAN_EXP_DIR=/path/to/exp_out
export WAN_CODE_ROOT=/path/to/attention_qat_rotate
export WAN_MODEL_DIR=/path/to/Wan2.1-T2V-1.3B
export WAN_RAW_DATA_DIR=/path/to/raw_csvs
export WAN_VBENCH_DIR=/path/to/vbench_offline
export WAN_VBENCH_SEM_DIR=/path/to/vbench_semantic

python scripts/run_pipeline.py
```

Or run individual stages (`01` through `07` and `make_compare_2x2.py`) directly via their CLI flags (`--help`).
