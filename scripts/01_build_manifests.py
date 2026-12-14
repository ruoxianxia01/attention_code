#!/usr/bin/env python3
"""Build strictly independent 512 train + 64 held dataset and 64 VBench + 8 held eval manifests.

All source data are read-only from configured local paths. No old latents, contexts, perms,
weights, or videos are reused.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

RAW_DIR = Path(os.environ.get("WAN_RAW_DATA_DIR", "./data/raw"))
VBENCH_DIR = Path(os.environ.get("WAN_VBENCH_DIR", "./assets/vbench"))
OFFICIAL_VBENCH = Path(os.environ.get("WAN_OFFICIAL_VBENCH_JSON", str(VBENCH_DIR / "bench-src/vbench/VBench_full_info.json")))
_LEGACY_ENV = os.environ.get("WAN_LEGACY_24_REF", "").strip()
LEGACY_24_REF = Path(_LEGACY_ENV) if _LEGACY_ENV else None

SEED = 20261203

STOPWORDS = {
    "the","a","an","is","are","was","were","be","been","being","in","on","at","to","of","for","with",
    "and","or","by","from","as","into","that","this","it","its","his","her","their","they","he","she",
    "we","you","there","here","has","have","had","do","does","did","will","would","can","could","may",
    "might","must","not","no","but","if","then","than","so","up","down","out","off","over","under",
    "again","further","once","during","while","through","about","around","between","against","among",
    "video","scene","clip","shows","showing","seen","appears","appearing","captured","capturing",
    "background","foreground","frame","frames","overall","style","view","shot","camera","begins",
    "opens","ends","progresses","throughout","various","several","some","very","also","which","who",
    "where","when","what","how","all","both","each","few","more","most","other","such","only","own",
    "same","just","now","like","well","still","even","creating","suggesting","indicating","likely",
}

DOMAINS = {
    "human_portrait": re.compile(r"\b(man|woman|person|people|girl|boy|child|face|portrait|elderly|couple|crowd|actor|singer|chef|worker)\b", re.I),
    "animal_wildlife": re.compile(r"\b(dog|cat|bird|horse|fish|animal|wildlife|lion|tiger|bear|elephant|monkey|deer|wolf|fox|butterfly|insect|whale|shark|duck|eagle|cow|sheep|rabbit|panda)\b", re.I),
    "urban_architecture": re.compile(r"\b(city|street|building|skyscraper|bridge|architecture|urban|downtown|house|room|interior|office|store|cafe|alley|tower|castle)\b", re.I),
    "nature_landscape": re.compile(r"\b(ocean|sea|waterfall|forest|mountain|flower|river|beach|lake|snow|tree|sky|cloud|sunset|sunrise|desert|valley|island|garden|rain|wave|meadow)\b", re.I),
    "vehicle_transport": re.compile(r"\b(car|truck|train|boat|ship|airplane|plane|motorcycle|bicycle|bus|taxi|vehicle|helicopter|rocket|spaceship|yacht|traffic|highway|road)\b", re.I),
    "food_cooking": re.compile(r"\b(food|cook|cooking|kitchen|dish|meal|plate|fruit|vegetable|coffee|tea|drink|bread|cake|pizza|burger|restaurant|eat|eating|pour|pouring)\b", re.I),
    "sports_action": re.compile(r"\b(sport|run|running|jump|jumping|dance|dancing|swim|swimming|play|playing|basketball|soccer|football|tennis|skate|ski|climb|fight|martial|gym|workout|race)\b", re.I),
    "camera_dynamic": re.compile(r"\b(pan|panning|tilt|tilting|zoom|zooming|tracking|dolly|aerial|drone|orbit|sweeping|handheld|slow motion|timelapse|time-lapse|close-up|wide shot|low angle|high angle)\b", re.I),
    "lighting_cinematic": re.compile(r"\b(lighting|cinematic|sunlight|moonlight|neon|glow|glowing|shadow|shadows|golden hour|dramatic|bokeh|reflection|reflections|dark|bright|vibrant|silhouette)\b", re.I),
    "art_3d_nonreal": re.compile(r"\b(3d|animation|animated|cartoon|anime|cgi|render|rendered|painting|illustration|digital art|pixel|abstract|surreal|sci-fi|fantasy|cyberpunk|futuristic|robot|alien|dragon)\b", re.I),
}

OVERLAYS = re.compile(
    r"news ticker|split[\s-]screen|text overlay|slideshow|montage of|text on the screen|"
    r"video is titled|first frame|second frame|third frame|scene transitions|fades to|"
    r"watermark|logo appears|subscribe|youtube|subtitle|captions? on screen|collage|screen recording",
    re.I,
)
NON_ASCII = re.compile(r"[^\x00-\x7F]")
BAD_TOPICS = {
    "mia khalifa", "bikini", "logo", "trailer", "meme", "notification", "emoji",
    "screen", "youtube", "trump", "putin", "arte", "tema", "niño", "jugando",
    "mar", "caminar",
}


def tokenize(text: str):
    return [w for w in re.findall(r"[a-zA-Z]{3,}", (text or "").lower()) if w not in STOPWORDS]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def norm_caption(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def build_clean_pools(vbench_norm_set):
    # --- OpenVidHD ---
    ov_csv = RAW_DIR / "openvidhd_prefix.csv"
    ov_by_v = defaultdict(list)
    with ov_csv.open(encoding="utf-8", newline="") as f:
        for idx, r in enumerate(csv.DictReader(f)):
            r["_row"] = idx
            vk = r["video"].rsplit("_", 2)[0]
            ov_by_v[vk].append(r)

    ov_clean = []
    for vk, rows in sorted(ov_by_v.items()):
        kept = []
        for r in rows:
            cap = re.sub(r"\s+", " ", r["caption"].strip())
            if norm_caption(cap) in vbench_norm_set:
                continue
            w = len(cap.split())
            if OVERLAYS.search(cap) or len(NON_ASCII.findall(cap)) > 3 or not (45 <= w <= 260):
                continue
            if float(r["aesthetic score"]) < 5.5 or float(r["motion score"]) < 1.8 or float(r["temporal consistency score"]) < 0.993:
                continue
            kept.append((cap, w, r))
        if kept:
            kept.sort(key=lambda x: (x[2]["camera motion"] != "static", float(x[2]["aesthetic score"]), float(x[2]["motion score"])), reverse=True)
            cap, w, r0 = kept[0]
            doms = sorted(k for k, rx in DOMAINS.items() if rx.search(cap))
            ov_clean.append({
                "source": "OpenVidHD",
                "source_id": r0["video"],
                "video_key": f"ov:{vk}",
                "raw_video_key": vk,
                "csv_row": r0["_row"],
                "caption": cap,
                "word_count": w,
                "camera_motion": r0["camera motion"],
                "motion_score": round(float(r0["motion score"]), 4),
                "aesthetic_score": round(float(r0["aesthetic score"]), 4),
                "temporal_consistency": round(float(r0["temporal consistency score"]), 5),
                "topic": None,
                "dynamic_degree": None,
                "domains": doms,
                "is_non_human": "human_portrait" not in doms,
            })

    # --- VideoUFO ---
    ufo_csv = RAW_DIR / "videoufo_prefix.csv"
    ufo_by_v = defaultdict(list)
    with ufo_csv.open(encoding="utf-8", newline="") as f:
        for idx, r in enumerate(csv.DictReader(f)):
            r["_row"] = idx
            vk = r["ID"].rsplit(".", 1)[0]
            ufo_by_v[vk].append(r)

    ufo_clean = []
    for vk, rows in sorted(ufo_by_v.items()):
        kept = []
        for r in rows:
            cap = re.sub(r"\s+", " ", r["Detailed Caption"].strip())
            topic = r["Topic"].strip().lower()
            if norm_caption(cap) in vbench_norm_set:
                continue
            if topic in BAD_TOPICS or len(NON_ASCII.findall(topic)) > 0 or len(topic) < 2:
                continue
            w = len(cap.split())
            if OVERLAYS.search(cap) or len(NON_ASCII.findall(cap)) > 3 or not (50 <= w <= 280):
                continue
            if float(r["Aesthetic Quality"]) < 0.35 or float(r["Imaging Quality"]) < 0.42 or float(r["Motion Smoothness"]) < 0.975:
                continue
            kept.append((cap, w, topic, r))
        if kept:
            kept.sort(key=lambda x: (x[3]["Dynamic Degree"] == "1", float(x[3]["Aesthetic Quality"]) + float(x[3]["Imaging Quality"])), reverse=True)
            cap, w, topic, r0 = kept[0]
            doms = sorted(k for k, rx in DOMAINS.items() if rx.search(cap))
            ufo_clean.append({
                "source": "VideoUFO",
                "source_id": r0["ID"],
                "video_key": f"ufo:{vk}",
                "raw_video_key": vk,
                "csv_row": r0["_row"],
                "caption": cap,
                "word_count": w,
                "camera_motion": None,
                "motion_score": None,
                "aesthetic_score": round(float(r0["Aesthetic Quality"]), 4),
                "imaging_quality": round(float(r0["Imaging Quality"]), 4),
                "motion_smoothness": round(float(r0["Motion Smoothness"]), 5),
                "topic": topic,
                "dynamic_degree": int(r0["Dynamic Degree"]),
                "domains": doms,
                "is_non_human": "human_portrait" not in doms,
            })

    return ov_clean, ufo_clean


def sample_openvid(ov_clean, n_train=256, n_held=32, rng=None):
    """Stratified OpenVidHD: reserve ~18% static (46 train + 6 held), rest across all non-static cams."""
    n_tot = n_train + n_held  # 288
    n_static_train, n_static_held = 46, 6  # 52 / 288 = 18.06%
    n_static = n_static_train + n_static_held
    n_dyn = n_tot - n_static  # 236

    static_pool = [x for x in ov_clean if x["camera_motion"] == "static"]
    dyn_pool = [x for x in ov_clean if x["camera_motion"] != "static"]

    # Static: prefer non-human & animal/nature/vehicle balance (70% non-human, 30% human)
    st_non_h = [x for x in static_pool if x["is_non_human"]]
    st_hum = [x for x in static_pool if not x["is_non_human"]]
    rng.shuffle(st_non_h)
    rng.shuffle(st_hum)
    # Prioritize animal/art/nature among non-human static
    st_non_h.sort(key=lambda x: ("animal_wildlife" in x["domains"] or "art_3d_nonreal" in x["domains"], rng.random()), reverse=True)
    n_st_nh = min(len(st_non_h), int(round(n_static * 0.70)))
    sel_static = st_non_h[:n_st_nh] + st_hum[: (n_static - n_st_nh)]
    rng.shuffle(sel_static)
    static_held = sel_static[:n_static_held]
    static_train = sel_static[n_static_held:n_static]

    # Non-static: round-robin across (camera_motion, is_non_human) buckets
    buckets = defaultdict(list)
    for x in dyn_pool:
        buckets[(x["camera_motion"], x["is_non_human"])].append(x)
    for k in buckets:
        rng.shuffle(buckets[k])
        buckets[k].sort(key=lambda x: ("animal_wildlife" in x["domains"] or "art_3d_nonreal" in x["domains"], rng.random()), reverse=True)
    keys = list(buckets.keys())
    rng.shuffle(keys)
    # Put non-human buckets first in round-robin ordering
    keys.sort(key=lambda k: k[1], reverse=True)

    sel_dyn = []
    idx = defaultdict(int)
    while len(sel_dyn) < n_dyn:
        progressed = False
        for k in keys:
            if idx[k] < len(buckets[k]):
                sel_dyn.append(buckets[k][idx[k]])
                idx[k] += 1
                progressed = True
                if len(sel_dyn) == n_dyn:
                    break
        if not progressed:
            break

    # Interleave held out of dyn evenly across camera motions
    dyn_held = []
    dyn_train = []
    n_dyn_held = n_held - n_static_held  # 26
    # Take every floor(len/n_dyn_held) item to spread across camera motions
    held_indices = {round(i * (len(sel_dyn) - 1) / (n_dyn_held - 1)) for i in range(n_dyn_held)}
    for i, item in enumerate(sel_dyn):
        if i in held_indices and len(dyn_held) < n_dyn_held:
            dyn_held.append(item)
        else:
            dyn_train.append(item)

    train_ov = static_train + dyn_train
    held_ov = static_held + dyn_held
    rng.shuffle(train_ov)
    rng.shuffle(held_ov)
    assert len(train_ov) == n_train and len(held_ov) == n_held
    return train_ov, held_ov


def sample_videoufo(ufo_clean, n_train=256, n_held=32, rng=None):
    """Stratified VideoUFO: 288 unique fine topics (256 train + 32 held), 1 clip/topic, dynamic & non-human boosted."""
    n_tot = n_train + n_held  # 288
    by_topic = defaultdict(list)
    for x in ufo_clean:
        by_topic[x["topic"]].append(x)

    # Pick the single best diverse clip per topic (favor non-human, dynamic=1, animal/art/nature, high aesthetic)
    topic_reps = []
    for topic, items in sorted(by_topic.items()):
        rng.shuffle(items)
        items.sort(
            key=lambda x: (
                x["dynamic_degree"] == 1,
                "animal_wildlife" in x["domains"],
                x["is_non_human"],
                x["aesthetic_score"] + x["imaging_quality"],
            ),
            reverse=True,
        )
        topic_reps.append(items[0])

    # Balance across non-human / animal / general topics
    rng.shuffle(topic_reps)
    animal_reps = [x for x in topic_reps if "animal_wildlife" in x["domains"]]
    non_h_reps = [x for x in topic_reps if x["is_non_human"] and "animal_wildlife" not in x["domains"]]
    other_reps = [x for x in topic_reps if not x["is_non_human"] and "animal_wildlife" not in x["domains"]]

    # Target ~45 animal/wildlife topics (out of ~130+), ~135 non-human topics, ~108 human/action topics
    sel = []
    sel.extend(animal_reps[:45])
    rem = n_tot - len(sel)
    n_nh = min(len(non_h_reps), int(round(rem * 0.58)))
    sel.extend(non_h_reps[:n_nh])
    sel.extend(other_reps[: (n_tot - len(sel))])
    rng.shuffle(sel)

    assert len(sel) == n_tot
    assert len({x["topic"] for x in sel}) == n_tot
    held_ufo = sel[:n_held]
    train_ufo = sel[n_held:]
    assert len(train_ufo) == n_train and len(held_ufo) == n_held
    return train_ufo, held_ufo


def compute_diversity_report(train_recs, held_recs, vb_info):
    vb_counts = Counter()
    for x in vb_info:
        vb_counts.update(set(tokenize(x["prompt_en"])))
    vb_all = set(vb_counts.keys())
    vb_f2 = {w for w, c in vb_counts.items() if c >= 2}

    def summarize(name, recs):
        v = set()
        bigs = set()
        for r in recs:
            toks = tokenize(r["caption"])
            v.update(toks)
            bigs.update(zip(toks, toks[1:]))
        ov = [r for r in recs if r["source"] == "OpenVidHD"]
        ufo = [r for r in recs if r["source"] == "VideoUFO"]
        cams = Counter(r["camera_motion"] for r in ov)
        tops = Counter(r["topic"] for r in ufo)
        dom_pct = {
            k: round(100.0 * sum(1 for r in recs if k in r["domains"]) / len(recs), 1)
            for k in DOMAINS
        }
        non_hum_pct = round(100.0 * sum(1 for r in recs if r["is_non_human"]) / len(recs), 1)
        words = sorted(r["word_count"] for r in recs)
        return {
            "name": name,
            "count": len(recs),
            "openvidhd_count": len(ov),
            "videoufo_count": len(ufo),
            "unique_video_keys": len({r["video_key"] for r in recs}),
            "vocab_size": len(v),
            "bigram_size": len(bigs),
            "vbench_all_cov_pct": round(100.0 * len(v & vb_all) / len(vb_all), 2),
            "vbench_core_f2_cov_pct": round(100.0 * len(v & vb_f2) / len(vb_f2), 2),
            "openvidhd_static_count": cams.get("static", 0),
            "openvidhd_static_pct": round(100.0 * cams.get("static", 0) / max(1, len(ov)), 1),
            "openvidhd_distinct_cams": len(cams),
            "openvidhd_cams_ge5": sum(1 for c in cams.values() if c >= 5),
            "openvidhd_top_cams": cams.most_common(12),
            "videoufo_distinct_topics": len(tops),
            "videoufo_dynamic1_pct": round(100.0 * sum(1 for r in ufo if r["dynamic_degree"] == 1) / max(1, len(ufo)), 1),
            "non_human_pct": non_hum_pct,
            "domain_pct": dom_pct,
            "word_count_min_p50_max": [words[0], words[len(words) // 2], words[-1]],
        }

    vb_dom_pct = {
        k: round(100.0 * sum(1 for x in vb_info if rx.search(x["prompt_en"])) / len(vb_info), 1)
        for k, rx in DOMAINS.items()
    }
    return {
        "seed": SEED,
        "vbench_reference": {
            "count": len(vb_info),
            "vocab_all": len(vb_all),
            "vocab_f2": len(vb_f2),
            "domain_pct": vb_dom_pct,
        },
        "train": summarize("train_512", train_recs),
        "held": summarize("held_64", held_recs),
        "combined": summarize("all_576", train_recs + held_recs),
    }


def build_eval_manifest(vb_info, held_recs):
    """Build 64 VBench 1.0 (incl. all 24 legacy prompts+seeds) + 8 held long prompts = 72 eval prompts."""
    official_by_prompt = {row["prompt_en"].strip(): row for row in vb_info}
    legacy_samples = []
    if LEGACY_24_REF is not None and LEGACY_24_REF.exists():
        legacy_proto = json.loads(LEGACY_24_REF.read_text(encoding="utf-8"))
        legacy_samples = legacy_proto["samples"]

    eval_samples = []
    used_prompts = set()

    # 1. Include all 24 legacy VBench prompts with their exact official metadata and seeds
    for s in legacy_samples:
        p = s["prompt"].strip()
        row = official_by_prompt[p]
        used_prompts.add(p)
        eval_samples.append({
            "eval_idx": len(eval_samples),
            "id": s["id"],
            "prompt": p,
            "seed": int(s["seed"]),
            "subset": "vbench1_64",
            "is_legacy_24": True,
            "vbench_dimensions": list(row["dimension"]),
            "auxiliary_info": row.get("auxiliary_info", {}),
            "source": "VBench-1.0",
        })

    # Count current scene and overall_consistency in legacy 24
    cur_scene = sum(1 for x in eval_samples if "scene" in x["vbench_dimensions"])
    cur_overall = sum(1 for x in eval_samples if "overall_consistency" in x["vbench_dimensions"])

    rng = random.Random(SEED + 999)

    def pick_from_dim(dim_name, target_add):
        cands = [
            row for row in vb_info
            if dim_name in row["dimension"] and row["prompt_en"].strip() not in used_prompts
        ]
        cands.sort(key=lambda r: r["prompt_en"])
        rng.shuffle(cands)
        chosen = cands[:target_add]
        for row in chosen:
            p = row["prompt_en"].strip()
            used_prompts.add(p)
            sid = hashlib.sha256(p.encode("utf-8")).hexdigest()[:20]
            eval_samples.append({
                "eval_idx": len(eval_samples),
                "id": sid,
                "prompt": p,
                "seed": 19100 + (len(eval_samples) - 24),
                "subset": "vbench1_64",
                "is_legacy_24": False,
                "vbench_dimensions": list(row["dimension"]),
                "auxiliary_info": row.get("auxiliary_info", {}),
                "source": "VBench-1.0",
            })

    # Expand scene to 20 total (+12), overall_consistency to 20 total (+12)
    pick_from_dim("scene", max(0, 20 - cur_scene))
    pick_from_dim("overall_consistency", max(0, 20 - cur_overall))

    # Fill remaining to reach 64 across diverse VBench motion/action/object/style dims
    extra_dims = [
        ("dynamic_degree", 3),
        ("human_action", 3),
        ("multiple_objects", 3),
        ("object_class", 2),
        ("appearance_style", 2),
        ("spatial_relationship", 2),
        ("temporal_style", 1),
    ]
    for dim_name, cnt in extra_dims:
        rem = 64 - len(eval_samples)
        if rem <= 0:
            break
        pick_from_dim(dim_name, min(cnt, rem))

    assert len(eval_samples) == 64, f"Expected 64 VBench prompts, got {len(eval_samples)}"

    # 2. Add 8 independent held long prompts (held_0..7: 4 OpenVidHD + 4 VideoUFO)
    for i in range(8):
        hrec = held_recs[i]
        sid = f"held_{i}_{hashlib.sha256(hrec['caption'].encode('utf-8')).hexdigest()[:12]}"
        eval_samples.append({
            "eval_idx": len(eval_samples),
            "id": sid,
            "prompt": hrec["caption"],
            "seed": 19200 + i,
            "subset": "held_long_8",
            "is_legacy_24": False,
            "vbench_dimensions": [],
            "auxiliary_info": {},
            "source": hrec["source"],
            "held_name": hrec["name"],
            "camera_motion": hrec["camera_motion"],
            "topic": hrec["topic"],
        })

    assert len(eval_samples) == 72
    assert len({x["id"] for x in eval_samples}) == 72
    assert len({x["seed"] for x in eval_samples}) == 72

    scene_ids = [x["id"] for x in eval_samples if x["subset"] == "vbench1_64" and "scene" in x["vbench_dimensions"]]
    overall_ids = [x["id"] for x in eval_samples if x["subset"] == "vbench1_64" and "overall_consistency" in x["vbench_dimensions"]]
    legacy_ids = [x["id"] for x in eval_samples if x["is_legacy_24"]]
    vbench64_ids = [x["id"] for x in eval_samples if x["subset"] == "vbench1_64"]
    held8_ids = [x["id"] for x in eval_samples if x["subset"] == "held_long_8"]

    return {
        "protocol": "independent_vbench1_64_plus_held8_native_wan_zh_neg",
        "seed": SEED,
        "sampling": {
            "width": 832,
            "height": 448,
            "frames": 77,
            "steps": 50,
            "shift": 8.0,
            "guide_scale": 6.0,
            "fps": 16,
            "negative_prompt_mode": "wan_native_zh_default",
        },
        "groups": ["bf16_d0", "fp4_nocal_d0", "fp4v8_d0", "fp4v8_d9"],
        "counts": {
            "total_per_group": len(eval_samples),
            "vbench1_64": len(vbench64_ids),
            "legacy_24_slice": len(legacy_ids),
            "scene_matched": len(scene_ids),
            "overall_consistency_matched": len(overall_ids),
            "held_long_8": len(held8_ids),
        },
        "cohorts": {
            "vbench1_64": vbench64_ids,
            "legacy_24": legacy_ids,
            "scene": scene_ids,
            "overall_consistency": overall_ids,
            "held_long_8": held8_ids,
        },
        "official_vbench_sha256": sha256_file(OFFICIAL_VBENCH),
        "samples": eval_samples,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    vb_info = json.loads(OFFICIAL_VBENCH.read_text(encoding="utf-8"))
    vbench_norm_set = {norm_caption(x["prompt_en"]) for x in vb_info}

    ov_clean, ufo_clean = build_clean_pools(vbench_norm_set)
    rng = random.Random(SEED)
    train_ov, held_ov = sample_openvid(ov_clean, 256, 32, rng)
    train_ufo, held_ufo = sample_videoufo(ufo_clean, 256, 32, rng)

    # Interleave: even = OpenVidHD, odd = VideoUFO
    train_recs = []
    for i in range(256):
        ov_r = dict(train_ov[i], split="train", index=2 * i, name=f"train_{2 * i}", path1_seed=SEED + 2 * i)
        ufo_r = dict(train_ufo[i], split="train", index=2 * i + 1, name=f"train_{2 * i + 1}", path1_seed=SEED + 2 * i + 1)
        train_recs.extend([ov_r, ufo_r])

    held_recs = []
    for i in range(32):
        ov_r = dict(held_ov[i], split="held", index=2 * i, name=f"held_{2 * i}", path1_seed=SEED + 10000 + 2 * i)
        ufo_r = dict(held_ufo[i], split="held", index=2 * i + 1, name=f"held_{2 * i + 1}", path1_seed=SEED + 10000 + 2 * i + 1)
        held_recs.extend([ov_r, ufo_r])

    # Strict invariants
    all_recs = train_recs + held_recs
    assert len(train_recs) == 512 and len(held_recs) == 64
    assert len({r["video_key"] for r in all_recs}) == 576
    assert not ({r["video_key"] for r in train_recs} & {r["video_key"] for r in held_recs})
    assert all(norm_caption(r["caption"]) not in vbench_norm_set for r in all_recs)
    assert len({r["topic"] for r in all_recs if r["source"] == "VideoUFO"}) == 288

    prompts_manifest = {
        "schema_version": "independent_512train_64held_v1",
        "seed": SEED,
        "clean_pool_counts": {"openvidhd": len(ov_clean), "videoufo": len(ufo_clean)},
        "source_csv_sha256": {
            "openvidhd_prefix.csv": sha256_file(RAW_DIR / "openvidhd_prefix.csv"),
            "videoufo_prefix.csv": sha256_file(RAW_DIR / "videoufo_prefix.csv"),
        },
        "n_train": 512,
        "n_held": 64,
        "train": train_recs,
        "held": held_recs,
    }
    div_report = compute_diversity_report(train_recs, held_recs, vb_info)
    eval_manifest = build_eval_manifest(vb_info, held_recs)

    atomic_write_json(args.out_dir / "prompts_512_64.json", prompts_manifest)
    atomic_write_json(args.out_dir / "dataset_diversity_report.json", div_report)
    atomic_write_json(args.out_dir / "eval_prompts_64vbench_8held.json", eval_manifest)

    print("Manifests generated successfully:")
    print(f"  Train 512: VB_all={div_report['train']['vbench_all_cov_pct']}%, "
          f"VB_f2={div_report['train']['vbench_core_f2_cov_pct']}%, "
          f"OV_static={div_report['train']['openvidhd_static_pct']}%, "
          f"OV_cams={div_report['train']['openvidhd_distinct_cams']}, "
          f"UFO_topics={div_report['train']['videoufo_distinct_topics']}, "
          f"non_human={div_report['train']['non_human_pct']}%, "
          f"animal={div_report['train']['domain_pct']['animal_wildlife']}%")
    print(f"  Held 64:   VB_all={div_report['held']['vbench_all_cov_pct']}%, "
          f"VB_f2={div_report['held']['vbench_core_f2_cov_pct']}%, "
          f"OV_static={div_report['held']['openvidhd_static_pct']}%, "
          f"UFO_topics={div_report['held']['videoufo_distinct_topics']}")
    print(f"  Eval:      {eval_manifest['counts']}")


if __name__ == "__main__":
    main()
