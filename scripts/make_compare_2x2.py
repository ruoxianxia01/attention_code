#!/usr/bin/env python3
"""Select 8 balanced representative cases and synthesize 1:1 native-res 2x2 comparison MP4s (CPU-only)."""
import csv
import json
import os
import subprocess
from pathlib import Path
from statistics import median
from PIL import Image, ImageDraw, ImageFont

EXP = Path(os.environ.get("WAN_EXP_DIR", "./outputs/wan_v8t50_post_rope"))
OUT_DIR = EXP / "visualizations/compare_2x2_selected"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_font(size: int, bold: bool = False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf" if bold else "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def load_eval_prompts():
    raw = json.loads((EXP / "data/eval_prompts_64vbench_8held.json").read_text(encoding="utf-8"))
    items = []
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, dict):
        for k in ("samples", "items", "prompts", "records", "eval_items", "videos", "data"):
            if k in raw and isinstance(raw[k], list):
                items = raw[k]
                break
        if not items:
            # Maybe id -> dict
            for k, v in raw.items():
                if isinstance(v, dict) and ("prompt" in v or "text" in v):
                    rec = dict(v)
                    rec.setdefault("id", k)
                    items.append(rec)
    id2prompt = {}
    for it in items:
        if isinstance(it, dict):
            vid = str(it.get("id", it.get("video_id", "")))
            if vid:
                id2prompt[vid] = it.get("prompt", it.get("text", it.get("caption", "")))
    return id2prompt


def build_records():
    id2prompt = load_eval_prompts()
    vb_rows = list(csv.DictReader((EXP / "scores/vbench1_per_video.csv").open(encoding="utf-8")))
    fid_rows = list(csv.DictReader((EXP / "scores/fidelity_paired.csv").open(encoding="utf-8")))
    vmap = {(r["group"], r["id"]): r for r in vb_rows}
    fmap = {(r["group"], r["id"]): r for r in fid_rows}

    ids = [r["id"] for r in vb_rows if r["group"] == "bf16_d0"]
    recs = []
    for vid in ids:
        rb = vmap[("bf16_d0", vid)]
        rnc = vmap[("fp4_nocal_d0", vid)]
        rd0 = vmap[("fp4v8_d0", vid)]
        rd9 = vmap[("fp4v8_d9", vid)]
        fnc = fmap[("fp4_nocal_d0", vid)]
        fd0 = fmap[("fp4v8_d0", vid)]
        fd9 = fmap[("fp4v8_d9", vid)]

        def fv(d, k):
            v = d.get(k, "")
            return float(v) if v not in ("", None, "None") else None

        recs.append({
            "id": vid,
            "subset": rb.get("subset", ""),
            "is_legacy_24": str(rb.get("is_legacy_24", "")).lower() in ("1", "true", "yes"),
            "is_held": vid.startswith("held_"),
            "prompt": id2prompt.get(vid, ""),
            "psnr_nc": float(fnc["psnr"]),
            "psnr_d0": float(fd0["psnr"]),
            "psnr_d9": float(fd9["psnr"]),
            "ssim_nc": float(fnc["ssim"]),
            "ssim_d0": float(fd0["ssim"]),
            "ssim_d9": float(fd9["ssim"]),
            "hf_nc": float(fnc["hf_mse"]),
            "hf_d0": float(fd0["hf_mse"]),
            "hf_d9": float(fd9["hf_mse"]),
            "aes_bf": fv(rb, "aesthetic_quality"),
            "aes_nc": fv(rnc, "aesthetic_quality"),
            "aes_d0": fv(rd0, "aesthetic_quality"),
            "aes_d9": fv(rd9, "aesthetic_quality"),
            "img_bf": fv(rb, "imaging_quality"),
            "img_nc": fv(rnc, "imaging_quality"),
            "img_d0": fv(rd0, "imaging_quality"),
            "img_d9": fv(rd9, "imaging_quality"),
            "dyn_bf": fv(rb, "dynamic_degree"),
            "dyn_nc": fv(rnc, "dynamic_degree"),
            "dyn_d0": fv(rd0, "dynamic_degree"),
            "dyn_d9": fv(rd9, "dynamic_degree"),
            "sub_bf": fv(rb, "subject_consistency"),
            "sub_nc": fv(rnc, "subject_consistency"),
            "sub_d0": fv(rd0, "subject_consistency"),
            "sub_d9": fv(rd9, "subject_consistency"),
        })
    return recs


def select_8_cases(recs):
    used = set()
    selected = []

    def pick(tag, title, pool, key_fn, reverse=True):
        cands = [r for r in pool if r["id"] not in used]
        if not cands:
            cands = [r for r in recs if r["id"] not in used]
        best = sorted(cands, key=key_fn, reverse=reverse)[0]
        used.add(best["id"])
        selected.append((tag, title, best))

    vb = [r for r in recs if not r["is_held"]]
    leg = [r for r in vb if r["is_legacy_24"]]
    nonleg = [r for r in vb if not r["is_legacy_24"]]
    held = [r for r in recs if r["is_held"]]

    # 1. Legacy-24 D9 dynamic + aesthetic recovery
    pool1 = [r for r in leg if r["dyn_bf"] == 100 and r["dyn_d9"] == 100 and r["dyn_d0"] == 0] or leg
    pick("01_d9_leap_legacy24", "D9 Dynamic+Aesthetic Recovery (Legacy24)", pool1,
         lambda r: (r["aes_d9"] - r["aes_d0"]) + 2.0 * (r["psnr_d9"] - r["psnr_nc"]), reverse=True)

    # 2. VBench64 D9 dynamic + aesthetic recovery
    pool2 = [r for r in nonleg if r["dyn_bf"] == 100 and r["dyn_d9"] == 100 and r["dyn_d0"] == 0] or nonleg
    pick("02_d9_leap_vbench64", "D9 Dynamic+Aesthetic Recovery (VBench64)", pool2,
         lambda r: (r["aes_d9"] - r["aes_d0"]) + 1.5 * (r["img_d9"] - r["img_nc"]), reverse=True)

    # 3. Pure Post-RoPE calibration PSNR gain (v8_d0 vs nocal)
    pool3 = [r for r in vb if (r["psnr_d0"] - r["psnr_nc"]) > 0 and (r["psnr_d9"] >= r["psnr_d0"])] or vb
    pick("03_cal_gain_psnr", "Post-RoPE Calibration PSNR Gain (D0 vs NoCal)", pool3,
         lambda r: r["psnr_d0"] - r["psnr_nc"], reverse=True)

    # 4. Pure Post-RoPE calibration Imaging Quality gain
    pool4 = [r for r in vb if (r["psnr_d0"] - r["psnr_nc"]) > 0.3 and (r["img_d0"] - r["img_nc"]) > 2.0] or vb
    pick("04_cal_gain_imgq", "Post-RoPE Calibration Imaging Quality Gain", pool4,
         lambda r: (r["img_d0"] - r["img_nc"]) + 3.0 * (r["psnr_d0"] - r["psnr_nc"]), reverse=True)

    # 5. Held long prompt: strongest HF-MSE mosaic suppression
    pick("05_held_long_hfmse", "Independent Held Long Prompt (Best HF-MSE Drop)", held,
         lambda r: (r["hf_d9"] / r["hf_nc"] - 1.0), reverse=False)

    # 6. Held long prompt: typical / strong aesthetic gain
    pick("06_held_long_aes", "Independent Held Long Prompt (Aesthetic+ImgQ)", held,
         lambda r: (r["aes_d9"] - r["aes_nc"]) + (r["img_d9"] - r["img_nc"]), reverse=True)

    # 7. Median / everyday average VBench64 case
    med_psnr = median([r["psnr_d9"] for r in vb])
    med_da = median([r["aes_d9"] - r["aes_d0"] for r in vb])
    pick("07_vbench_median", "Median / Everyday Average Case (VBench64)", vb,
         lambda r: abs(r["psnr_d9"] - med_psnr) / 2.0 + abs((r["aes_d9"] - r["aes_d0"]) - med_da) / 8.0, reverse=False)

    # 8. Honest hard / remaining-gap case vs BF16
    pool8 = [r for r in vb if r["dyn_bf"] == 100 and r["dyn_d9"] == 0 and r["img_bf"] >= 70] or vb
    pick("08_hard_gap_honest", "Honest Limitation Case (Remaining Gap vs BF16)", pool8,
         lambda r: (r["img_bf"] - r["img_d9"]) + 0.5 * (r["aes_bf"] - r["aes_d9"]), reverse=True)

    return selected


def render_canvas_png(out_png: Path, tag: str, title: str, r: dict):
    W, H = 1668, 1016
    img = Image.new("RGB", (W, H), (13, 19, 34))
    draw = ImageDraw.Draw(img)

    f_title = load_font(19, bold=True)
    f_sub = load_font(14, bold=False)
    f_quad = load_font(15, bold=True)
    f_stat = load_font(13, bold=False)

    # Top header banner (0..55)
    draw.rectangle([0, 0, W, 55], fill=(17, 25, 46))
    draw.line([0, 55, W, 55], fill=(42, 58, 92), width=1)
    head_txt = f"[{tag[:2]}] {title}  |  ID: {r['id']}"
    draw.text((14, 7), head_txt, fill=(238, 244, 255), font=f_title)
    prompt_clean = " ".join((r["prompt"] or "").split())
    if len(prompt_clean) > 155:
        prompt_clean = prompt_clean[:152] + "..."
    draw.text((14, 33), f"Prompt: {prompt_clean}", fill=(164, 181, 210), font=f_sub)

    # Quadrant definitions: (x0, y_bar, accent_rgb, title, stats_str)
    quads = [
        (
            0, 56, (148, 163, 184),
            "bf16_d0 (Ref, 100f)",
            f"Aes {r['aes_bf']:.1f}  |  ImgQ {r['img_bf']:.1f}  |  Subj {r['sub_bf']:.1f}  |  Dyn {int(r['dyn_bf'])}"
        ),
        (
            836, 56, (248, 113, 113),
            "fp4_nocal_d0 (NoCal, 100f)",
            f"PSNR {r['psnr_nc']:.2f}  SSIM {r['ssim_nc']:.3f}  HF {r['hf_nc']*1e3:.2f}e-3  |  Aes {r['aes_nc']:.1f}  ImgQ {r['img_nc']:.1f}  Dyn {int(r['dyn_nc'])}"
        ),
        (
            0, 538, (45, 212, 191),
            "fp4v8_d0 (Cal+D0, 100f)",
            f"PSNR {r['psnr_d0']:.2f}  SSIM {r['ssim_d0']:.3f}  HF {r['hf_d0']*1e3:.2f}e-3  |  Aes {r['aes_d0']:.1f}  ImgQ {r['img_d0']:.1f}  Dyn {int(r['dyn_d0'])}"
        ),
        (
            836, 538, (96, 165, 250),
            "fp4v8_d9 (Cal+D9, 91f)",
            f"PSNR {r['psnr_d9']:.2f}  SSIM {r['ssim_d9']:.3f}  HF {r['hf_d9']*1e3:.2f}e-3  |  Aes {r['aes_d9']:.1f}  ImgQ {r['img_d9']:.1f}  Dyn {int(r['dyn_d9'])}"
        ),
    ]

    for x0, yb, col, qtitle, qstat in quads:
        draw.rectangle([x0, yb, x0 + 831, yb + 29], fill=(22, 33, 58))
        draw.rectangle([x0, yb, x0 + 6, yb + 29], fill=col)
        draw.text((x0 + 14, yb + 6), qtitle, fill=col, font=f_quad)
        # Right-align stats
        bbox = draw.textbbox((0, 0), qstat, font=f_stat)
        tw = bbox[2] - bbox[0]
        draw.text((x0 + 824 - tw, yb + 7), qstat, fill=(226, 234, 248), font=f_stat)

    # Dividers
    draw.rectangle([832, 56, 835, H], fill=(35, 49, 80))
    draw.rectangle([0, 534, W, 537], fill=(35, 49, 80))

    img.save(out_png)


def main():
    recs = build_records()
    selected = select_8_cases(recs)
    manifest_out = []

    for tag, title, r in selected:
        vid = r["id"]
        v_bf = EXP / "videos/bf16_d0" / f"{vid}.mp4"
        v_nc = EXP / "videos/fp4_nocal_d0" / f"{vid}.mp4"
        v_d0 = EXP / "videos/fp4v8_d0" / f"{vid}.mp4"
        v_d9 = EXP / "videos/fp4v8_d9" / f"{vid}.mp4"
        for p in (v_bf, v_nc, v_d0, v_d9):
            assert p.exists(), f"Missing video: {p}"

        bg_png = OUT_DIR / f".bg_{tag}.png"
        out_mp4 = OUT_DIR / f"{tag}_{vid[:12]}.mp4"
        render_canvas_png(bg_png, tag, title, r)

        cmd = [
            "ffmpeg", "-nostdin", "-y", "-hide_banner", "-loglevel", "error",
            "-threads", "8",
            "-loop", "1", "-framerate", "16", "-i", str(bg_png),
            "-i", str(v_bf),
            "-i", str(v_nc),
            "-i", str(v_d0),
            "-i", str(v_d9),
            "-filter_complex",
            "[0:v][1:v]overlay=0:86:shortest=1[a];"
            "[a][2:v]overlay=836:86:shortest=1[b];"
            "[b][3:v]overlay=0:568:shortest=1[c];"
            "[c][4:v]overlay=836:568:shortest=1[out]",
            "-map", "[out]",
            "-c:v", "libx264", "-crf", "18", "-preset", "fast",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(out_mp4),
        ]
        subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL)
        bg_png.unlink(missing_ok=True)
        sz_mb = out_mp4.stat().st_size / (1024 * 1024)
        print(f"BUILT {out_mp4.name} ({sz_mb:.2f} MB) | PSNR {r['psnr_nc']:.2f}->{r['psnr_d0']:.2f}->{r['psnr_d9']:.2f} | Aes {r['aes_bf']:.1f}/{r['aes_nc']:.1f}/{r['aes_d0']:.1f}/{r['aes_d9']:.1f} | Dyn {int(r['dyn_bf'])}/{int(r['dyn_nc'])}/{int(r['dyn_d0'])}/{int(r['dyn_d9'])}", flush=True)
        manifest_out.append({
            "file": out_mp4.name,
            "size_mb": round(sz_mb, 2),
            "tag": tag,
            "title": title,
            **r,
        })

    (OUT_DIR / "selected_8_manifest.json").write_text(
        json.dumps(manifest_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"ALL_8_DONE -> {OUT_DIR}")


if __name__ == "__main__":
    main()
