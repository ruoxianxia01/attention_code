# Wan2.1-T2V-1.3B Post-RoPE `v8-t50` FP4 Attention Calibration & D0/D9 Evaluation Pipeline

Self-contained codebase for independent per-block **post-RoPE `v8-t50`** NVFP4 attention calibration and 4-group (`bf16_d0`, `fp4_nocal_d0`, `fp4v8_d0`, `fp4v8_d9`) video evaluation on **Wan2.1-T2V-1.3B** (`832×448`, `77` frames, `50` UniPC steps, `shift=8.0`, `guide_scale=6.0`, `fps=16`).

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
├── rope_qk_calib/                     # Core RoPE-pair permutation, 3D Wan RoPE, DenseInvertibleTransform & fusion ops
│   ├── __init__.py
│   ├── calibrate_perm.py
│   ├── fuse_weights.py
│   ├── llm_rope.py
│   ├── pair_ops.py
│   ├── params.py
│   ├── vmatrix.py
│   └── wan_rope.py
├── kernels/
│   └── triton_kernels/                # FastVideo NVFP4 attention Triton kernels (SM89+ hardware FP8 & SM86 RTNE fallback)
│       ├── attn_qat_train.py
│       ├── nvfp4_utils.py
│       └── quant_utils.py
├── patches/
│   └── nvfp4_utils_sm86.diff          # Exact diff applied to nvfp4_utils.py for SM86 Ampere compatibility (RTX A6000)
├── scripts/                           # Independent 512/64 experiment pipeline actually executed end-to-end
│   ├── 01_build_manifests.py          # Stratified 512 train / 64 disjoint held & 72-prompt eval manifest builder
│   ├── 02_prepare_path1_x0_ctx.py     # T5 text contexts + Path-1 BF16 clean latent x0 generation (2 GPUs)
│   ├── 03_calibrate_phase1_perm.py    # Fresh 30-layer Phase 1 pair permutation search on disjoint held_0..63
│   ├── 04_calibrate_phase2_v8t50.py   # 30-layer Phase 2 post-RoPE v8-t50 calibration (400 steps, batch 16, 50-t held)
│   ├── 05_eval_generate_videos.py     # 4-group video generator (bf16_d0 / fp4_nocal_d0 / fp4v8_d0 / fp4v8_d9)
│   ├── 06_score_vbench_and_fidelity.py# Offline 8-dim VBench 1.0 + paired PSNR/SSIM/MSE/HF-MSE + latency aggregator
│   ├── 07_build_monitor_and_viz.py    # Live HTML dashboard snapshot builder + 5 high-DPI matplotlib charts & report
│   ├── monitor_server.py              # Lightweight localhost HTTP monitor server (auto-refreshing dashboard)
│   ├── run_pipeline.py                # End-to-end 2-GPU orchestrator with sustained-idle GPU guard & resumability
│   └── make_compare_2x2.py            # Native 1:1 (1668x1016) 2x2 side-by-side comparison MP4 builder (CPU ffmpeg)
└── upstream_v8t50_post_rope/          # Reference post-RoPE v8-t50 & pre-RoPE per-pair (v7/v13) scripts from source bundle
    ├── calibrate_wan_v8_t50.py
    ├── calibrate_wan_v7.py
    ├── calibrate_wan_v13.py
    ├── calibrate_wan_late_init.py
    ├── diagnose_mosaic.py
    ├── eval_wan_gen.py
    ├── finetune_wan_e2e.py
    └── finetune_wan_e2e_late.py
```

## External Dependencies (Not Bundled)

Only the standard upstream repositories and pretrained model weights need to be supplied externally:
1. Official **Wan2.1** inference repository (`Wan2.1/wan`), pointed to by `WAN_SRC_DIR`.
2. Pretrained **Wan2.1-T2V-1.3B** weights, pointed to by `WAN_MODEL_DIR`.
3. OpenVidHD & VideoUFO metadata CSVs (`openvidhd_prefix.csv`, `videoufo_prefix.csv`), pointed to by `WAN_RAW_DATA_DIR`.
4. Offline **VBench 1.0** repo/cache + semantic evaluator weights (`Tag2Text`, `ViCLIP`), pointed to by `WAN_VBENCH_DIR` and `WAN_VBENCH_SEM_DIR`.

## Configuration & Usage

All environment paths are configurable via environment variables (no hardcoded private paths):

| Environment Variable | Default | Purpose |
| :--- | :--- | :--- |
| `WAN_EXP_DIR` | `./outputs/wan_v8t50_post_rope` | Output directory for manifests, latents, checkpoints, videos, scores, logs |
| `WAN_CODE_ROOT` | *(repository root)* | Root directory containing `rope_qk_calib/` and `kernels/triton_kernels/` |
| `WAN_SRC_DIR` | `./third_party/Wan2.1/wan` | Path to official `Wan2.1/wan` Python package |
| `WAN_MODEL_DIR` | `./models/Wan2.1-T2V-1.3B` | Local Wan2.1-T2V-1.3B checkpoint directory |
| `WAN_RAW_DATA_DIR` | `./data/raw` | Directory with `openvidhd_prefix.csv` & `videoufo_prefix.csv` |
| `WAN_VBENCH_DIR` | `./assets/vbench` | Offline VBench 1.0 base repo/cache/env (`bench-src`, `cache`, `eval-env`) |
| `WAN_VBENCH_SEM_DIR` | `./assets/vbench_semantic` | Offline semantic evaluator weights (`Tag2Text` for `scene`, `ViCLIP` for `overall_consistency`) |
| `WAN_LEGACY_24_REF` | *(optional)* | Optional `protocol.json` to anchor a 24-prompt legacy slice inside the 64-video VBench set |
| `WAN_REPRO_PY` | current Python | Python binary for Wan2.1 calibration & video generation |
| `WAN_EVAL_PY` | current Python | Python binary for offline VBench 1.0 & visualization rendering |

### SM86 (RTX A6000 / Ampere) Compatibility

`kernels/triton_kernels/nvfp4_utils.py` already includes the `cuda_capability_geq(8, 9)` guard (see `patches/nvfp4_utils_sm86.diff`):
- On **SM89+ (Ada / Hopper / Blackwell)**, it executes the native hardware `tl.float8e4nv` scale path unchanged.
- On **SM86 (Ampere, e.g. RTX A6000)**, it falls back to bit-identical software RTNE E4M3FN scale rounding in FP32.

### Running the Full Pipeline

```bash
export WAN_EXP_DIR=/path/to/exp_out
export WAN_SRC_DIR=/path/to/Wan2.1/wan
export WAN_MODEL_DIR=/path/to/Wan2.1-T2V-1.3B
export WAN_RAW_DATA_DIR=/path/to/raw_csvs
export WAN_VBENCH_DIR=/path/to/vbench_offline
export WAN_VBENCH_SEM_DIR=/path/to/vbench_semantic

python scripts/run_pipeline.py
```

Or run individual stages (`scripts/01` through `scripts/07` and `scripts/make_compare_2x2.py`) directly via their CLI flags (`--help`).
