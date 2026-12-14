#!/usr/bin/env python3
"""Live HTML monitor snapshot builder AND post-run visualization generator.

Modes:
  --mode snapshot : refreshes monitor/dashboard_data.json & self-contained monitor/index.html
                    (zero external CDN, works via HTTP server OR offline file:// open).
  --mode final    : renders 5 high-DPI PNG plots (using eval-env matplotlib) + standalone
                    visualizations/final_report.html + visualizations/FINAL_REPORT.md.
"""
import argparse
import base64
import csv
import json
import math
import os
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean


def read_json_safe(path: Path, default=None):
    try:
        if path.exists() and path.stat().st_size > 0:
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return default


def read_jsonl_safe(path: Path):
    rows = []
    try:
        if path.exists():
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except Exception:
                        pass
    except Exception:
        pass
    return rows


def atomic_write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def query_gpu_snapshot():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.total,temperature.gpu",
             "--format=csv,noheader,nounits"],
            text=True, timeout=6,
        )
        apps_out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
             "--format=csv,noheader,nounits"],
            text=True, timeout=6,
        )
        apps_by_uuid = defaultdict(list)
        for line in apps_out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                apps_by_uuid[parts[0]].append({
                    "pid": parts[1],
                    "proc": parts[2].split("/")[-1],
                    "mem_mib": parts[3],
                })
        gpus = []
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 7:
                gpus.append({
                    "index": int(parts[0]),
                    "uuid": parts[1],
                    "name": parts[2],
                    "util_pct": int(parts[3]),
                    "mem_used_mib": int(parts[4]),
                    "mem_total_mib": int(parts[5]),
                    "temp_c": int(parts[6]),
                    "apps": apps_by_uuid.get(parts[1], []),
                })
        return gpus
    except Exception as e:
        return [{"error": str(e)}]


def collect_dashboard_data(exp_dir: Path):
    stage = read_json_safe(exp_dir / "stage.json", {"stage": "initializing"})
    div = read_json_safe(exp_dir / "data/dataset_diversity_report.json", {})
    eval_m = read_json_safe(exp_dir / "data/eval_prompts_64vbench_8held.json", {})
    scores = read_json_safe(exp_dir / "scores/summary_all_metrics.json", {})

    # Path 1 ctx & x0 progress
    ctx_dir = exp_dir / "data/contexts"
    x0_dir = exp_dir / "data/latents"
    ctx_count = len(list(ctx_dir.glob("*.pt"))) if ctx_dir.exists() else 0
    x0_count = len(list(x0_dir.glob("*.pt"))) if x0_dir.exists() else 0
    x0_events = []
    for p in sorted(x0_dir.glob("progress_rank*.jsonl")) if x0_dir.exists() else []:
        x0_events.extend(read_jsonl_safe(p))
    x0_events.sort(key=lambda r: r.get("ts", 0))
    x0_recent = x0_events[-20:]
    x0_speed_s = round(mean([r["elapsed_s"] for r in x0_events[-20:]]), 1) if x0_recent else None
    x0_norm_stats = None
    if x0_events:
        norms = [r["l2_norm"] for r in x0_events if "l2_norm" in r]
        stds = [r["std"] for r in x0_events if "std" in r]
        x0_norm_stats = {
            "count": len(x0_events),
            "mean_l2_norm": round(mean(norms), 2) if norms else None,
            "mean_std": round(mean(stds), 4) if stds else None,
            "train_done": sum(1 for r in x0_events if r.get("split") == "train"),
            "held_done": sum(1 for r in x0_events if r.get("split") == "held"),
            "ov_done": sum(1 for r in x0_events if r.get("source") == "OpenVidHD"),
            "ufo_done": sum(1 for r in x0_events if r.get("source") == "VideoUFO"),
        }

    # Phase 1 perm progress
    p1_dir = exp_dir / "calibration/phase1_perm"
    p1_layers = {}
    p1_done = len(list(p1_dir.glob("L*_params.pt"))) if p1_dir.exists() else 0
    for p in sorted(p1_dir.glob("metrics_rank*.jsonl")) if p1_dir.exists() else []:
        for r in read_jsonl_safe(p):
            l = str(r["layer"])
            p1_layers.setdefault(l, []).append({
                "round": r["round"],
                "nocal": r["nocal_qk_mse"],
                "best": r["best_qk_mse"],
                "red_pct": r["reduction_vs_nocal_pct"],
            })

    # Phase 2 post-RoPE v8-t50 progress & full loss curves
    p2_dir = exp_dir / "calibration/phase2_v8t50_post_rope"
    p2_step_curves = defaultdict(list)  # layer -> [[step, train_loss], ...]
    p2_eval_curves = defaultdict(list)  # layer -> [[step, held, best], ...]
    p2_summary_layers = {}
    p2_rank_status = {}
    for p in sorted(p2_dir.glob("metrics_rank*.jsonl")) if p2_dir.exists() else []:
        for r in read_jsonl_safe(p):
            rk = str(r.get("rank", 0))
            ev = r.get("event")
            if ev == "step":
                st = int(r["step"])
                p2_rank_status[rk] = {
                    "step": st,
                    "total_steps": int(r.get("total_steps", 400)),
                    "step_s": r.get("step_s"),
                    "mean_train_loss": r.get("mean_train_loss"),
                    "vram_gb": r.get("vram_gb"),
                    "elapsed_s": r.get("elapsed_s"),
                }
                for l, lv in r.get("train_loss", {}).items():
                    p2_step_curves[l].append([st, lv])
            elif ev == "eval":
                st = int(r["step"])
                nocal_d = r.get("nocal", {})
                perm_d = r.get("perm_only", {})
                held_d = r.get("held", {})
                best_d = r.get("best", {})
                lrs_d = r.get("layer_lrs", {})
                for l, hv in held_d.items():
                    bv = best_d.get(l, hv)
                    p2_eval_curves[l].append([st, round(hv, 6), round(bv, 6)])
                    nc = nocal_d.get(l)
                    pm = perm_d.get(l)
                    prev = p2_summary_layers.get(l, {})
                    p2_summary_layers[l] = {
                        "layer": int(l),
                        "nocal": nc if nc is not None else prev.get("nocal"),
                        "perm_only": pm if pm is not None else prev.get("perm_only"),
                        "held_latest": hv,
                        "best": bv,
                        "lr": lrs_d.get(l, prev.get("lr")),
                        "reduction_pct": round((bv / nc - 1.0) * 100.0, 2) if nc else None,
                        "perm_gain_pct": round((pm / nc - 1.0) * 100.0, 2) if (nc and pm) else None,
                        "last_eval_step": st,
                    }

    # Merge final results_rank*.json if available
    for p in sorted(p2_dir.glob("results_rank*.json")) if p2_dir.exists() else []:
        rd = read_json_safe(p, {})
        for l, v in rd.items():
            p2_summary_layers[l] = {
                "layer": int(l),
                "nocal": v["nocal"],
                "perm_only": v["perm_only"],
                "held_latest": v["final"],
                "best": v["final"],
                "lr": v.get("lr"),
                "reduction_pct": round(v["reduction_pct"], 2),
                "perm_gain_pct": round(v["perm_gain_pct"], 2),
                "qv_extra_pct": round(v["qv_extra_pct"], 2),
                "last_eval_step": 400,
                "finalized": True,
            }

    # Video generation progress
    vid_root = exp_dir / "videos"
    groups = ["bf16_d0", "fp4_nocal_d0", "fp4v8_d0", "fp4v8_d9"]
    vid_prog = {}
    for g in groups:
        gd = vid_root / g
        n_mp4 = len([x for x in gd.glob("*.mp4") if not x.name.startswith(".")]) if gd.exists() else 0
        timings = []
        for tp in sorted(gd.glob("timings_gpu*.jsonl")) if gd.exists() else []:
            timings.extend(read_jsonl_safe(tp))
        vid_prog[g] = {
            "done": n_mp4,
            "target": eval_m.get("counts", {}).get("total_per_group", 72),
            "dit_mean_s": round(mean([x["dit_s"] for x in timings]), 1) if timings else None,
            "total_mean_s": round(mean([x["total_s"] for x in timings]), 1) if timings else None,
        }

    # Tail of pipeline.log
    log_tail = []
    plog = exp_dir / "pipeline.log"
    if plog.exists():
        lines = plog.read_text(encoding="utf-8", errors="replace").splitlines()
        log_tail = lines[-45:]

    return {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "updated_unix": time.time(),
        "exp_dir": str(exp_dir),
        "stage": stage,
        "gpus": query_gpu_snapshot(),
        "dataset": div,
        "data_prep": {
            "ctx_done": ctx_count,
            "ctx_target": 577,
            "x0_done": x0_count,
            "x0_target": 576,
            "x0_recent_s_per_clip": x0_speed_s,
            "x0_stats": x0_norm_stats,
        },
        "phase1_perm": {
            "layers_done": p1_done,
            "layers_target": 30,
            "layers": p1_layers,
        },
        "phase2_v8t50": {
            "layers_finalized": len(list(p2_dir.glob("L*_params.pt"))) if p2_dir.exists() else 0,
            "rank_status": p2_rank_status,
            "layers_summary": [p2_summary_layers[str(i)] for i in range(30) if str(i) in p2_summary_layers],
            "step_curves": dict(p2_step_curves),
            "eval_curves": dict(p2_eval_curves),
        },
        "videos": vid_prog,
        "scores": scores,
        "log_tail": log_tail,
    }


LIVE_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Wan2.1 Post-RoPE v8-t50 校准与评测实时监控</title>
<style>
  :root {
    --bg:#0b1020; --card:#121933; --border:#253159; --text:#e8eefc; --muted:#95a5cc;
    --accent:#4ea8ff; --green:#3ddc97; --amber:#f7b955; --red:#ff6b6b; --purple:#b794f4;
  }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); }
  header { padding:16px 24px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; background:#0e152b; }
  h1 { margin:0; font-size:19px; letter-spacing:0.2px; }
  .badge { padding:4px 10px; border-radius:999px; font-size:12px; font-weight:600; background:#1c2952; color:var(--accent); border:1px solid #304785; }
  .badge.ok { background:#11382a; color:var(--green); border-color:#1f6e52; }
  .badge.wait { background:#3a2c11; color:var(--amber); border-color:#785719; }
  main { max-width:1460px; margin:0 auto; padding:18px 20px 40px; display:grid; gap:16px; }
  .grid-4 { display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:14px; }
  .grid-2 { display:grid; grid-template-columns:repeat(auto-fit,minmax(500px,1fr)); gap:16px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }
  .card h2 { margin:0 0 12px; font-size:15px; color:#d4e2ff; display:flex; justify-content:space-between; align-items:center; }
  .kpi-val { font-size:26px; font-weight:700; margin:4px 0; }
  .kpi-sub { font-size:12px; color:var(--muted); }
  .bar-bg { width:100%; height:8px; background:#1d2748; border-radius:99px; overflow:hidden; margin-top:8px; }
  .bar-fg { height:100%; background:linear-gradient(90deg,var(--accent),var(--green)); transition:width .4s ease; }
  table { width:100%; border-collapse:collapse; font-size:12.5px; }
  th, td { padding:6px 8px; border-bottom:1px solid #1e294a; text-align:right; }
  th:first-child, td:first-child { text-align:left; }
  th { color:var(--muted); font-weight:600; }
  .mono { font-family:ui-monospace,SFMono-Regular,Consolas,monospace; }
  select, button { background:#192345; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:4px 10px; font-size:12.5px; cursor:pointer; }
  svg { width:100%; height:auto; display:block; }
  pre { background:#090d1a; border:1px solid #1c2647; border-radius:8px; padding:12px; font-size:11.5px; color:#b8c7eb; overflow-x:auto; max-height:280px; margin:0; }
  .pill { display:inline-block; padding:2px 7px; border-radius:6px; font-size:11px; background:#1b264a; margin-right:5px; }
</style>
</head>
<body>
<header>
  <div>
    <h1>Wan2.1-T2V-1.3B · Post-RoPE v8-t50 (512+64 独立校准 &amp; D0/D9 评测监控)</h1>
    <div class="kpi-sub mono" id="exp-dir"></div>
  </div>
  <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
    <span class="badge" id="stage-badge">loading...</span>
    <span class="kpi-sub" id="updated-at">--</span>
    <button onclick="refreshNow()">立即刷新</button>
  </div>
</header>

<main>
  <section class="grid-4" id="kpi-cards"></section>

  <section class="grid-2">
    <div class="card">
      <h2><span>GPU 实时状态（等待/锁定 2×A6000）</span><span class="kpi-sub" id="gpu-note"></span></h2>
      <div id="gpu-table"></div>
    </div>
    <div class="card">
      <h2><span>校准数据分布（512 train + 64 held 独立清洗分层池）</span><span class="kpi-sub" id="data-note"></span></h2>
      <div id="dataset-panel"></div>
    </div>
  </section>

  <section class="grid-2">
    <div class="card">
      <h2>
        <span>Phase 2 逐层 Train / Disjoint-Held Loss 实时曲线</span>
        <span>
          <label class="kpi-sub">查看层：</label>
          <select id="layer-select" onchange="renderLossChart()"></select>
        </span>
      </h2>
      <div id="loss-chart"></div>
    </div>
    <div class="card">
      <h2><span>30 层校准降幅总览（nocal vs perm vs post-RoPE v8-t50）</span><span class="kpi-sub" id="layer-avg-note"></span></h2>
      <div id="bar30-chart"></div>
    </div>
  </section>

  <section class="grid-2">
    <div class="card">
      <h2><span>Phase 1 Perm &amp; Phase 2 逐层明细表</span></h2>
      <div style="max-height:330px;overflow-y:auto;" id="layer-table"></div>
    </div>
    <div class="card">
      <h2><span>4 组视频生成（72 条/组）与离线 VBench / 保真评分</span></h2>
      <div id="video-score-panel"></div>
    </div>
  </section>

  <section class="card">
    <h2><span>Orchestrator 实时日志尾部（pipeline.log）</span></h2>
    <pre class="mono" id="log-tail"></pre>
  </section>
</main>

<script>
const EMBEDDED_FALLBACK = __EMBEDDED_DATA__;
let DATA = EMBEDDED_FALLBACK;

function fmt(v, d=4) {
  if (v === null || v === undefined || Number.isNaN(v)) return "--";
  return Number(v).toFixed(d);
}
function fmtSci(v) {
  if (v === null || v === undefined) return "--";
  return Number(v).toExponential(3);
}

function renderAll() {
  const d = DATA;
  document.getElementById("exp-dir").textContent = d.exp_dir || "";
  document.getElementById("updated-at").textContent = "更新时间: " + (d.updated_at || "--");

  const st = d.stage || {};
  const badge = document.getElementById("stage-badge");
  badge.textContent = (st.stage || "unknown") + (st.detail ? " · " + st.detail : "");
  badge.className = "badge " + (st.stage === "complete" ? "ok" : (String(st.stage).includes("wait") ? "wait" : ""));

  // KPI cards
  const dp = d.data_prep || {};
  const p1 = d.phase1_perm || {};
  const p2 = d.phase2_v8t50 || {};
  const vids = d.videos || {};
  const vidDone = Object.values(vids).reduce((a, b) => a + (b.done || 0), 0);
  const vidTot = Object.values(vids).reduce((a, b) => a + (b.target || 72), 0);
  const p2Ranks = Object.values(p2.rank_status || {});
  const p2StepAvg = p2Ranks.length ? Math.round(p2Ranks.reduce((a,b)=>a+(b.step||0),0)/p2Ranks.length) : 0;
  const p2Tot = p2Ranks.length ? (p2Ranks[0].total_steps || 400) : 400;

  const etaX0 = (dp.x0_recent_s_per_clip && dp.x0_done < dp.x0_target)
    ? `约 ${((dp.x0_target - dp.x0_done) * dp.x0_recent_s_per_clip / 2 / 3600).toFixed(1)}h (2卡)`
    : (dp.x0_done >= dp.x0_target ? "已完成" : "等待中");

  const kpis = [
    { t:"阶段 1 · 路径 1 clean x0 + ctx", v:`${dp.x0_done||0} / ${dp.x0_target||576}`, sub:`T5 ctx: ${dp.ctx_done||0}/${dp.ctx_target||577} · ${etaX0}`, pct:100*(dp.x0_done||0)/(dp.x0_target||576) },
    { t:"阶段 2a · Phase 1 新 Perm (30层)", v:`${p1.layers_done||0} / 30`, sub:`独立 held_0..63 QK-MSE 搜索`, pct:100*(p1.layers_done||0)/30 },
    { t:"阶段 2b · Phase 2 Post-RoPE v8-t50", v:`${p2StepAvg} / ${p2Tot} 步`, sub:`已定稿层: ${p2.layers_finalized||0}/30 · 2×15层`, pct: p2.layers_finalized>=30 ? 100 : 100*p2StepAvg/p2Tot },
    { t:"阶段 3 · 4组视频 (D0/D9) & 打分", v:`${vidDone} / ${vidTot}`, sub: d.scores && d.scores.vbench1_64_full ? "离线8维VBench已完成" : "每组 64 VBench + 8 held", pct:100*vidDone/Math.max(1,vidTot) },
  ];
  document.getElementById("kpi-cards").innerHTML = kpis.map(k => `
    <div class="card">
      <div class="kpi-sub">${k.t}</div>
      <div class="kpi-val">${k.v}</div>
      <div class="kpi-sub">${k.sub}</div>
      <div class="bar-bg"><div class="bar-fg" style="width:${Math.min(100,k.pct).toFixed(1)}%"></div></div>
    </div>`).join("");

  // GPU table
  const gpus = d.gpus || [];
  document.getElementById("gpu-note").textContent = st.locked_gpus ? ("已锁定 GPU: " + st.locked_gpus.join(",")) : "检测空卡中";
  document.getElementById("gpu-table").innerHTML = `<table><thead><tr><th>GPU</th><th>利用率</th><th>显存 (MiB)</th><th>温度</th><th>进程</th></tr></thead><tbody>` +
    gpus.map(g => {
      if (g.error) return `<tr><td colspan="5">${g.error}</td></tr>`;
      const apps = (g.apps || []).map(a => `${a.proc}(${a.pid}:${a.mem_mib}M)`).join(" ");
      return `<tr><td class="mono">GPU ${g.index}</td><td>${g.util_pct}%</td><td class="mono">${g.mem_used_mib} / ${g.mem_total_mib}</td><td>${g.temp_c}°C</td><td style="text-align:left;font-size:11px;color:#9eb0d8">${apps || '<span style="color:#3ddc97">空闲</span>'}</td></tr>`;
    }).join("") + `</tbody></table>`;

  // Dataset panel
  const ds = d.dataset || {};
  const tr = ds.train || {};
  const hd = ds.held || {};
  const xs = dp.x0_stats || {};
  document.getElementById("data-note").textContent = xs.count ? `已生成 x0 均值 L2=${xs.mean_l2_norm}, std=${xs.mean_std}` : "仅存 x0 + ctx";
  document.getElementById("dataset-panel").innerHTML = tr.count ? `
    <div style="margin-bottom:8px;">
      <span class="pill">Train: ${tr.count} (${tr.openvidhd_count} OV + ${tr.videoufo_count} UFO)</span>
      <span class="pill">Held: ${hd.count} (${hd.openvidhd_count} OV + ${hd.videoufo_count} UFO)</span>
      <span class="pill">VBench核心词覆盖: ${tr.vbench_core_f2_cov_pct}%</span>
      <span class="pill">UFO独立主题: ${tr.videoufo_distinct_topics}+${hd.videoufo_distinct_topics}</span>
      <span class="pill">OV静态占比: ${tr.openvidhd_static_pct}%</span>
      <span class="pill">非人像占比: ${tr.non_human_pct}%</span>
    </div>
    <table><thead><tr><th>视觉域</th><th>VBench(946)</th><th>Train(512)</th><th>Held(64)</th></tr></thead><tbody>` +
    Object.keys((ds.vbench_reference || {}).domain_pct || {}).map(k =>
      `<tr><td>${k}</td><td>${ds.vbench_reference.domain_pct[k]}%</td><td>${(tr.domain_pct||{})[k]}%</td><td>${(hd.domain_pct||{})[k]}%</td></tr>`
    ).join("") + `</tbody></table>` : `<div class="kpi-sub">等待生成数据清单...</div>`;

  // Layer selector
  const sel = document.getElementById("layer-select");
  const curSel = sel.value || "mean";
  const availLayers = Object.keys(p2.step_curves || {}).sort((a,b)=>Number(a)-Number(b));
  const opts = [`<option value="mean">30层均值 (Mean)</option>`].concat(availLayers.map(l => `<option value="${l}">Layer ${l}</option>`));
  sel.innerHTML = opts.join("");
  sel.value = (curSel === "mean" || availLayers.includes(curSel)) ? curSel : "mean";

  renderLossChart();
  renderBar30();
  renderLayerTable();
  renderVideoScore();
  document.getElementById("log-tail").textContent = (d.log_tail || []).join("\n") || "(暂无日志)";
}

function renderLossChart() {
  const p2 = DATA.phase2_v8t50 || {};
  const target = document.getElementById("loss-chart");
  const choice = document.getElementById("layer-select").value || "mean";
  let trPts = [], hdPts = [];

  if (choice === "mean") {
    const byStep = {};
    Object.values(p2.step_curves || {}).forEach(arr => arr.forEach(([s, v]) => { (byStep[s] = byStep[s] || []).push(v); }));
    trPts = Object.keys(byStep).map(Number).sort((a,b)=>a-b).map(s => [s, byStep[s].reduce((a,b)=>a+b,0)/byStep[s].length]);
    const hByStep = {};
    Object.values(p2.eval_curves || {}).forEach(arr => arr.forEach(([s, h]) => { (hByStep[s] = hByStep[s] || []).push(h); }));
    hdPts = Object.keys(hByStep).map(Number).sort((a,b)=>a-b).map(s => [s, hByStep[s].reduce((a,b)=>a+b,0)/hByStep[s].length]);
  } else {
    trPts = (p2.step_curves || {})[choice] || [];
    hdPts = ((p2.eval_curves || {})[choice] || []).map(([s, h]) => [s, h]);
  }

  if (!trPts.length && !hdPts.length) {
    target.innerHTML = `<div class="kpi-sub" style="padding:40px 0;text-align:center;">等待 Phase 2 逐层校准启动后自动绘制实时 Loss 曲线...</div>`;
    return;
  }
  const W = 580, H = 250, PL = 56, PR = 18, PT = 16, PB = 32;
  const allY = trPts.map(p=>p[1]).concat(hdPts.map(p=>p[1])).filter(v=>v>0);
  const allX = trPts.map(p=>p[0]).concat(hdPts.map(p=>p[0]));
  const minY = Math.min(...allY) * 0.92, maxY = Math.max(...allY) * 1.05;
  const maxX = Math.max(400, ...allX);
  const sx = x => PL + (x / maxX) * (W - PL - PR);
  const sy = y => PT + (1 - (y - minY) / Math.max(1e-9, maxY - minY)) * (H - PT - PB);
  const poly = pts => pts.map(p => `${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join(" ");

  let grid = "";
  for (let i = 0; i <= 4; i++) {
    const yv = minY + (i / 4) * (maxY - minY);
    const yp = sy(yv);
    grid += `<line x1="${PL}" y1="${yp}" x2="${W-PR}" y2="${yp}" stroke="#1f2b4d" stroke-dasharray="3,3"/>`;
    grid += `<text x="${PL-6}" y="${yp+4}" fill="#8fa0c7" font-size="10" text-anchor="end">${yv.toExponential(2)}</text>`;
  }
  for (let x = 0; x <= maxX; x += 100) {
    const xp = sx(x);
    grid += `<text x="${xp}" y="${H-10}" fill="#8fa0c7" font-size="10" text-anchor="middle">${x}</text>`;
  }
  const dots = hdPts.map(p => `<circle cx="${sx(p[0]).toFixed(1)}" cy="${sy(p[1]).toFixed(1)}" r="3.5" fill="#3ddc97"/>`).join("");
  target.innerHTML = `<svg viewBox="0 0 ${W} ${H}">
    ${grid}
    ${trPts.length ? `<polyline fill="none" stroke="#4ea8ff" stroke-width="1.8" points="${poly(trPts)}"/>` : ""}
    ${hdPts.length ? `<polyline fill="none" stroke="#3ddc97" stroke-width="2.2" points="${poly(hdPts)}"/>` : ""}
    ${dots}
    <text x="${W-PR}" y="14" fill="#4ea8ff" font-size="11" text-anchor="end">─ Train NMSE   ● Disjoint Held NMSE</text>
  </svg>`;
}

function renderBar30() {
  const rows = (DATA.phase2_v8t50 || {}).layers_summary || [];
  const target = document.getElementById("bar30-chart");
  if (!rows.length) {
    target.innerHTML = `<div class="kpi-sub" style="padding:40px 0;text-align:center;">等待 Phase 2 评估完成后显示 30 层相对降幅柱状图...</div>`;
    return;
  }
  const avgRed = rows.reduce((a, r) => a + (r.reduction_pct || 0), 0) / rows.length;
  document.getElementById("layer-avg-note").textContent = `当前 ${rows.length} 层平均降幅: ${avgRed.toFixed(2)}%`;

  const W = 580, H = 250, PL = 44, PR = 14, PT = 16, PB = 28;
  const maxAbs = Math.max(40, ...rows.map(r => Math.abs(r.reduction_pct || 0)));
  const y0 = PT + 12;
  const bw = (W - PL - PR) / 30;
  let bars = `<line x1="${PL}" y1="${y0}" x2="${W-PR}" y2="${y0}" stroke="#394b7a"/>`;
  rows.forEach(r => {
    const x = PL + r.layer * bw + 2;
    const red = -(r.reduction_pct || 0); // positive means better reduction
    const h = Math.max(2, (Math.max(0, red) / maxAbs) * (H - y0 - PB));
    const col = red >= 25 ? "#3ddc97" : (red >= 10 ? "#4ea8ff" : "#f7b955");
    bars += `<rect x="${x.toFixed(1)}" y="${y0}" width="${(bw-4).toFixed(1)}" height="${h.toFixed(1)}" fill="${col}" rx="2"><title>L${r.layer}: ${r.reduction_pct}%</title></rect>`;
    if (r.layer % 3 === 0) {
      bars += `<text x="${(x+(bw-4)/2).toFixed(1)}" y="${H-8}" fill="#8fa0c7" font-size="9.5" text-anchor="middle">L${r.layer}</text>`;
    }
  });
  bars += `<text x="${PL-6}" y="${y0+4}" fill="#8fa0c7" font-size="10" text-anchor="end">0%</text>`;
  bars += `<text x="${PL-6}" y="${H-PB}" fill="#8fa0c7" font-size="10" text-anchor="end">-${maxAbs.toFixed(0)}%</text>`;
  target.innerHTML = `<svg viewBox="0 0 ${W} ${H}">${bars}</svg>`;
}

function renderLayerTable() {
  const rows = (DATA.phase2_v8t50 || {}).layers_summary || [];
  const p1 = (DATA.phase1_perm || {}).layers || {};
  const el = document.getElementById("layer-table");
  if (!rows.length && !Object.keys(p1).length) {
    el.innerHTML = `<div class="kpi-sub">尚未进入校准阶段...</div>`;
    return;
  }
  const byL = {};
  rows.forEach(r => { byL[r.layer] = r; });
  let html = `<table><thead><tr><th>Layer</th><th>P1 Perm</th><th>nocal</th><th>perm</th><th>v8-t50 best</th><th>总降幅</th><th>LR</th></tr></thead><tbody>`;
  for (let l = 0; l < 30; l++) {
    const r = byL[l];
    const p1Arr = p1[String(l)] || [];
    const p1Last = p1Arr.length ? p1Arr[p1Arr.length - 1] : null;
    if (!r && !p1Last) continue;
    html += `<tr>
      <td class="mono">L${l}</td>
      <td class="mono">${p1Last ? (p1Last.red_pct + "%") : "--"}</td>
      <td class="mono">${r ? fmtSci(r.nocal) : "--"}</td>
      <td class="mono">${r ? fmtSci(r.perm_only) : "--"}</td>
      <td class="mono">${r ? fmtSci(r.best) : "--"}</td>
      <td class="mono" style="color:#3ddc97">${r && r.reduction_pct != null ? (r.reduction_pct + "%") : "--"}</td>
      <td class="mono">${r && r.lr ? Number(r.lr).toExponential(0) : "--"}</td>
    </tr>`;
  }
  html += `</tbody></table>`;
  el.innerHTML = html;
}

function renderVideoScore() {
  const vids = DATA.videos || {};
  const sc = DATA.scores || {};
  const el = document.getElementById("video-score-panel");
  let html = `<table><thead><tr><th>实验组</th><th>已生成</th><th>DiT均值(s)</th><th>总耗时均值(s)</th></tr></thead><tbody>`;
  ["bf16_d0","fp4_nocal_d0","fp4v8_d0","fp4v8_d9"].forEach(g => {
    const v = vids[g] || {};
    html += `<tr><td class="mono">${g}</td><td class="mono">${v.done||0}/${v.target||72}</td><td class="mono">${v.dit_mean_s ?? "--"}</td><td class="mono">${v.total_mean_s ?? "--"}</td></tr>`;
  });
  html += `</tbody></table>`;

  if (sc.vbench1_64_full) {
    const gs = sc.vbench1_64_full.groups;
    html += `<h3 style="font-size:13px;margin:14px 0 6px;color:#d4e2ff">VBench 1.0 64条全量结果（0–100%）</h3>`;
    html += `<table><thead><tr><th>组别</th><th>6维均值</th><th>8维均值</th><th>DynDeg</th><th>Aes</th><th>ImgQ</th><th>Scene</th><th>Overall</th></tr></thead><tbody>`;
    ["bf16_d0","fp4_nocal_d0","fp4v8_d0","fp4v8_d9"].forEach(g => {
      const r = gs[g] || {};
      html += `<tr><td class="mono">${g}</td><td class="mono">${fmt(r.avg_6dim,2)}</td><td class="mono" style="color:#3ddc97;font-weight:700">${fmt(r.avg_8dim,2)}</td>
        <td class="mono">${fmt(r.dynamic_degree,2)}</td><td class="mono">${fmt(r.aesthetic_quality,2)}</td><td class="mono">${fmt(r.imaging_quality,2)}</td>
        <td class="mono">${fmt(r.scene,2)}</td><td class="mono">${fmt(r.overall_consistency,2)}</td></tr>`;
    });
    html += `</tbody></table>`;
  }
  el.innerHTML = html;
}

async function refreshNow() {
  try {
    const res = await fetch("dashboard_data.json?t=" + Date.now(), {cache: "no-store"});
    if (res.ok) {
      DATA = await res.json();
      renderAll();
    }
  } catch (e) { /* offline file:// fallback keeps EMBEDDED_FALLBACK */ }
}

renderAll();
setInterval(refreshNow, 10000);
</script>
</body>
</html>
"""


def write_monitor_snapshot(exp_dir: Path):
    data = collect_dashboard_data(exp_dir)
    mon_dir = exp_dir / "monitor"
    mon_dir.mkdir(parents=True, exist_ok=True)
    data_str = json.dumps(data, ensure_ascii=False, indent=2)
    atomic_write(mon_dir / "dashboard_data.json", data_str + "\n")
    html = LIVE_HTML_TEMPLATE.replace("__EMBEDDED_DATA__", json.dumps(data, ensure_ascii=False))
    atomic_write(mon_dir / "index.html", html)
    return data


def build_final_visualizations(exp_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 160

    data = write_monitor_snapshot(exp_dir)
    viz_dir = exp_dir / "visualizations"
    viz_dir.mkdir(parents=True, exist_ok=True)
    charts = []

    # 1. Dataset diversity & domain coverage
    ds = data.get("dataset", {})
    if ds.get("train"):
        doms = list(ds["vbench_reference"]["domain_pct"].keys())
        vb_v = [ds["vbench_reference"]["domain_pct"][k] for k in doms]
        tr_v = [ds["train"]["domain_pct"][k] for k in doms]
        hd_v = [ds["held"]["domain_pct"][k] for k in doms]
        fig, ax = plt.subplots(figsize=(11, 5.2))
        x = np.arange(len(doms))
        w = 0.26
        ax.bar(x - w, vb_v, w, label="VBench 1.0 (946)", color="#6c7a89")
        ax.bar(x, tr_v, w, label=f"Train (512, VB_f2={ds['train']['vbench_core_f2_cov_pct']}%)", color="#2b7de9")
        ax.bar(x + w, hd_v, w, label=f"Held (64, disjoint)", color="#2eb872")
        ax.set_xticks(x)
        ax.set_xticklabels(doms, rotation=28, ha="right", fontsize=9)
        ax.set_ylabel("Domain Share (%)")
        ax.set_title("OpenVidHD + VideoUFO Stratified Clean Dataset vs VBench 1.0 Visual Domains")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        p1 = viz_dir / "01_dataset_diversity_coverage.png"
        fig.savefig(p1)
        plt.close(fig)
        charts.append(("01 · 数据集多样性与语义域覆盖", p1))

    # 2. 30-layer NMSE calibration overview
    layers = data.get("phase2_v8t50", {}).get("layers_summary", [])
    if layers:
        layers = sorted(layers, key=lambda r: r["layer"])
        ls = [r["layer"] for r in layers]
        nocal = [r["nocal"] for r in layers]
        perm = [r["perm_only"] for r in layers]
        final = [r["best"] for r in layers]
        red = [-(r["reduction_pct"] or 0.0) for r in layers]

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7.6), sharex=True)
        ax1.plot(ls, nocal, "o-", label="FP4 NoCal", color="#e05a47")
        ax1.plot(ls, perm, "s--", label="Phase 1 Fresh Perm", color="#f0a202")
        ax1.plot(ls, final, "^-", label="Phase 2 Post-RoPE v8-t50", color="#1b9e77", linewidth=2)
        ax1.set_yscale("log")
        ax1.set_ylabel("Disjoint Held Attention NMSE (log)")
        ax1.set_title("30-Layer Per-Block Calibration (512 Train / 64 Disjoint Held, Post-RoPE Direct Dense)")
        ax1.legend()
        ax1.grid(True, alpha=0.25)

        ax2.bar(ls, red, color=["#1b9e77" if v >= 20 else "#2b7de9" for v in red])
        ax2.axhline(mean(red), color="#e05a47", linestyle="--", label=f"30-Layer Mean Reduction: -{mean(red):.2f}%")
        ax2.set_ylabel("NMSE Reduction vs NoCal (%)")
        ax2.set_xlabel("Wan2.1 DiT Block Index (L0 - L29)")
        ax2.set_xticks(ls)
        ax2.legend()
        ax2.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        p2 = viz_dir / "02_calibration_30layer_nmse.png"
        fig.savefig(p2)
        plt.close(fig)
        charts.append(("02 · 30 层逐 Block 校准 NMSE 与相对降幅", p2))

    # 3. 30-layer Phase 2 loss curves (5x6 grid)
    sc_map = data.get("phase2_v8t50", {}).get("step_curves", {})
    ec_map = data.get("phase2_v8t50", {}).get("eval_curves", {})
    if sc_map or ec_map:
        fig, axes = plt.subplots(5, 6, figsize=(16, 11), sharex=True)
        for l in range(30):
            ax = axes[l // 6][l % 6]
            trp = sc_map.get(str(l), [])
            hdp = ec_map.get(str(l), [])
            if trp:
                ax.plot([x[0] for x in trp], [x[1] for x in trp], color="#4ea8ff", alpha=0.6, linewidth=1.0, label="Train")
            if hdp:
                ax.plot([x[0] for x in hdp], [x[1] for x in hdp], "o-", color="#1b9e77", markersize=3, linewidth=1.5, label="Held")
            ax.set_title(f"L{l}", fontsize=9)
            ax.tick_params(labelsize=7)
            ax.grid(True, alpha=0.2)
        handles, labels = axes[0][0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc="upper right")
        fig.suptitle("Phase 2 Post-RoPE v8-t50 Training & Disjoint-Held Loss Curves (All 30 Layers)", fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        p3 = viz_dir / "03_calibration_loss_curves.png"
        fig.savefig(p3)
        plt.close(fig)
        charts.append(("03 · 全部 30 层训练与独立 Held 收敛曲线", p3))

    # 4. VBench 1.0 8-dim comparison (64 full + 24 legacy slice)
    scores = data.get("scores", {})
    if scores.get("vbench1_64_full"):
        dims = ["subject_consistency", "background_consistency", "motion_smoothness", "dynamic_degree",
                "aesthetic_quality", "imaging_quality", "scene", "overall_consistency", "avg_6dim", "avg_8dim"]
        short = ["Subj", "Bg", "MotSm", "DynDeg", "Aes", "ImgQ", "Scene", "Overall", "Avg6", "Avg8"]
        groups = ["bf16_d0", "fp4_nocal_d0", "fp4v8_d0", "fp4v8_d9"]
        colors = ["#4c566a", "#e05a47", "#2b7de9", "#1b9e77"]

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8.2))
        for ax, key, title in [
            (ax1, "vbench1_64_full", "VBench 1.0 Full 64-Video Stratified Suite (Scene=20, Overall=20)"),
            (ax2, "vbench1_24_legacy_slice", "VBench 1.0 Legacy 24-Video Compatible Slice (Scene=8, Overall=8)"),
        ]:
            gd = scores[key]["groups"]
            x = np.arange(len(dims))
            w = 0.2
            for gi, g in enumerate(groups):
                vals = [gd[g].get(d) or 0.0 for d in dims]
                ax.bar(x + (gi - 1.5) * w, vals, w, label=g, color=colors[gi])
            ax.set_xticks(x)
            ax.set_xticklabels(short, fontsize=9.5)
            ax.set_ylabel("Score (0 - 100)")
            ax.set_ylim(0, 108)
            ax.set_title(title)
            ax.legend(ncol=4, fontsize=9)
            ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        p4 = viz_dir / "04_vbench1_8dim_comparison.png"
        fig.savefig(p4)
        plt.close(fig)
        charts.append(("04 · 4 组 VBench 1.0 八维评分对比（64 全量 + 24 兼容切片）", p4))

    # 5. Paired fidelity vs BF16 D0 + latency speedup
    fid = scores.get("paired_fidelity_vs_bf16_d0", {}).get("all_72", {})
    lat = scores.get("latency", {})
    if fid and lat:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
        c_groups = ["fp4_nocal_d0", "fp4v8_d0", "fp4v8_d9"]
        c_cols = ["#e05a47", "#2b7de9", "#1b9e77"]

        axes[0].bar(c_groups, [fid[g]["psnr_mean"] for g in c_groups], color=c_cols)
        axes[0].set_title("Paired PSNR vs BF16 D0 (Higher Better)")
        axes[0].set_ylabel("PSNR (dB)")
        axes[0].grid(axis="y", alpha=0.25)

        axes[1].bar(c_groups, [fid[g]["hf_mse_mean"] * 1e4 for g in c_groups], color=c_cols)
        axes[1].set_title("High-Freq Mosaic Band HF-MSE x1e4 (Lower Better)")
        axes[1].set_ylabel("HF-MSE (x 1e-4)")
        axes[1].grid(axis="y", alpha=0.25)

        l_groups = ["bf16_d0", "fp4_nocal_d0", "fp4v8_d0", "fp4v8_d9"]
        axes[2].bar(l_groups, [lat[g]["dit_mean_s"] for g in l_groups if g in lat], color=["#4c566a"] + c_cols)
        axes[2].set_title("Measured Mean DiT Denoise Time (s/video)")
        axes[2].set_ylabel("Seconds")
        axes[2].tick_params(axis="x", rotation=15)
        axes[2].grid(axis="y", alpha=0.25)

        fig.tight_layout()
        p5 = viz_dir / "05_d9_vs_d0_paired_and_fidelity.png"
        fig.savefig(p5)
        plt.close(fig)
        charts.append(("05 · 配对保真指标（PSNR / 高频 HF-MSE）与 DiT 实测耗时", p5))

    # Standalone final_report.html (embeds base64 PNGs + summary tables)
    imgs_html = []
    for title, path in charts:
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        imgs_html.append(f"<section class='card'><h2>{title}</h2><img src='data:image/png;base64,{b64}' style='width:100%;border-radius:8px;'/></section>")

    summary_json_str = json.dumps(scores, ensure_ascii=False, indent=2)
    report_html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>Wan2.1 Post-RoPE v8-t50 最终实验可视化报告</title>
<style>
body{{font-family:system-ui,sans-serif;background:#0b1020;color:#e8eefc;margin:0;padding:24px;}}
.wrap{{max-width:1280px;margin:0 auto;display:grid;gap:18px;}}
.card{{background:#121933;border:1px solid #253159;border-radius:12px;padding:18px;}}
h1,h2{{margin:0 0 12px;}}
pre{{background:#090d1a;padding:12px;border-radius:8px;overflow:auto;font-size:12px;max-height:460px;}}
</style></head><body><div class="wrap">
<div class="card"><h1>Wan2.1-T2V-1.3B · Post-RoPE v8-t50 逐 Block 校准与 D0/D9 评测可视化报告</h1>
<p>实验目录：<code>{exp_dir}</code> · 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}</p></div>
{''.join(imgs_html)}
<div class="card"><h2>完整量化指标汇总 JSON</h2><pre>{summary_json_str}</pre></div>
</div></body></html>"""
    atomic_write(viz_dir / "final_report.html", report_html)

    # Clean FINAL_REPORT.md
    md_lines = [
        "# Wan2.1-T2V-1.3B · Post-RoPE v8-t50 独立逐 Block 校准与 D0/D9 评测报告",
        "",
        f"- **完成时间**：{time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **独立实验目录**：`{exp_dir}`",
        "- **协议口径**：主推档 `512 train + 64 held`（仅存 `x0 + ctx`，严格零泄漏）、新搜 30 层 Phase 1 `perm` + Post-RoPE 直接稠密 Phase 2 `v8-t50`（不做 E2E）、原生 Wan 中文负向词、4 组全新生成（`bf16_d0` / `fp4_nocal_d0` / `fp4v8_d0` / `fp4v8_d9`，每组 64 条 VBench 1.0 + 8 条 held 长文 = 72 条，共 288 条）。",
        "",
    ]
    if layers:
        reds = [r["reduction_pct"] for r in layers if r.get("reduction_pct") is not None]
        md_lines.append(f"## 一、30 层逐 Block 校准摘要\n- 30 层独立 held 注意力 NMSE 平均相对 `nocal` 变化：**`{mean(reds):+.2f}%`**\n")
    if scores.get("vbench1_64_full"):
        md_lines.append("## 二、VBench 1.0 八维评分（64 条全量）\n")
        md_lines.append("| 组别 | Subj | Bg | MotSm | DynDeg | Aes | ImgQ | Scene(20) | Overall(20) | 6维均值 | 8维均值 |")
        md_lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for g in ["bf16_d0", "fp4_nocal_d0", "fp4v8_d0", "fp4v8_d9"]:
            r = scores["vbench1_64_full"]["groups"][g]
            md_lines.append(
                f"| `{g}` | {r['subject_consistency']:.2f} | {r['background_consistency']:.2f} | "
                f"{r['motion_smoothness']:.2f} | {r['dynamic_degree']:.2f} | {r['aesthetic_quality']:.2f} | "
                f"{r['imaging_quality']:.2f} | {r['scene']:.2f} | {r['overall_consistency']:.2f} | "
                f"**{r['avg_6dim']:.2f}** | **{r['avg_8dim']:.2f}** |"
            )
        md_lines.append("")
        md_lines.append("## 三、VBench 1.0 原 24 条兼容切片\n")
        md_lines.append("| 组别 | 6维均值 | 8维均值 | DynDeg | Aes | ImgQ | Scene(8) | Overall(8) |")
        md_lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for g in ["bf16_d0", "fp4_nocal_d0", "fp4v8_d0", "fp4v8_d9"]:
            r = scores["vbench1_24_legacy_slice"]["groups"][g]
            md_lines.append(
                f"| `{g}` | **{r['avg_6dim']:.2f}** | **{r['avg_8dim']:.2f}** | {r['dynamic_degree']:.2f} | "
                f"{r['aesthetic_quality']:.2f} | {r['imaging_quality']:.2f} | {r['scene']:.2f} | {r['overall_consistency']:.2f} |"
            )
        md_lines.append("")
    if fid:
        md_lines.append("## 四、配对保真（vs 同批 `bf16_d0`，全部 72 条）与实测耗时\n")
        md_lines.append("| 组别 | PSNR (dB) | SSIM | Pixel MSE | HF-MSE (马赛克频带) | DiT 均值 (s) | 总耗时均值 (s) |")
        md_lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for g in ["bf16_d0", "fp4_nocal_d0", "fp4v8_d0", "fp4v8_d9"]:
            fr = fid.get(g, {})
            lr = lat.get(g, {})
            md_lines.append(
                f"| `{g}` | {fr.get('psnr_mean','--')} | {fr.get('ssim_mean','--')} | "
                f"{fr.get('pixel_mse_mean','--')} | {fr.get('hf_mse_mean','--')} | "
                f"{lr.get('dit_mean_s','--')} | {lr.get('total_mean_s','--')} |"
            )
        md_lines.append("")
    md_lines.append("## 五、可视化产物清单\n")
    for title, path in charts:
        md_lines.append(f"- {title}: `{path}`")
    md_lines.append(f"- 独立离线交互报告: `{viz_dir / 'final_report.html'}`")
    atomic_write(viz_dir / "FINAL_REPORT.md", "\n".join(md_lines) + "\n")
    print(f"[viz] generated {len(charts)} PNGs + final_report.html + FINAL_REPORT.md in {viz_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=["snapshot", "final"], required=True)
    args = ap.parse_args()
    if args.mode == "snapshot":
        write_monitor_snapshot(args.exp_dir)
    else:
        build_final_visualizations(args.exp_dir)


if __name__ == "__main__":
    main()
