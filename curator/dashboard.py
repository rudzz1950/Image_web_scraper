"""Standalone offline Efficiency & Continuous-Learning HTML Dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def generate_efficiency_dashboard(
    metrics: dict[str, Any],
    output_path: Path,
) -> Path:
    """Render a zero-CDN interactive efficiency_dashboard.html from compute_efficiency_metrics()."""
    safe_json = json.dumps(metrics, ensure_ascii=False).replace("</", "<\\/")

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Quality Control Efficiency Dashboard</title>
<style>
  :root {{
    --bg: #0d1017;
    --panel: #151923;
    --panel-2: #1d2331;
    --border: #2a3244;
    --text: #e8ecf4;
    --muted: #93a0b8;
    --green: #22c55e;
    --blue: #60a5fa;
    --amber: #f59e0b;
    --red: #ef4444;
    --purple: #a78bfa;
    --cyan: #22d3ee;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
  }}
  header {{
    padding: 20px 28px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }}
  header h1 {{ margin: 0; font-size: 20px; font-weight: 600; }}
  header .sub {{ font-size: 13px; color: var(--muted); margin-top: 2px; }}
  .badge {{
    display: inline-block;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    background: #172554;
    color: #93c5fd;
    border: 1px solid #1d4ed8;
  }}
  main {{ max-width: 1460px; margin: 0 auto; padding: 20px 28px 60px; }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
    gap: 12px;
    margin-bottom: 18px;
  }}
  .kpi {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
  }}
  .kpi .lbl {{ font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }}
  .kpi .val {{ font-size: 26px; font-weight: 700; margin-top: 4px; }}
  .kpi .sub {{ font-size: 12px; color: var(--muted); margin-top: 2px; }}
  .c-green {{ color: var(--green); }}
  .c-blue {{ color: var(--blue); }}
  .c-amber {{ color: var(--amber); }}
  .c-red {{ color: var(--red); }}
  .c-purple {{ color: var(--purple); }}
  .c-cyan {{ color: var(--cyan); }}
  .grid-2 {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
    margin-bottom: 16px;
  }}
  @media (max-width: 960px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
  .panel {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 18px;
  }}
  .panel h2 {{
    margin: 0 0 4px;
    font-size: 14px;
    font-weight: 600;
    color: var(--text);
  }}
  .panel .hint {{
    font-size: 12px;
    color: var(--muted);
    margin-bottom: 12px;
  }}
  .legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    font-size: 12px;
    color: var(--muted);
    margin-bottom: 8px;
  }}
  .legend span {{ display: inline-flex; align-items: center; gap: 6px; }}
  .dot {{ width: 10px; height: 10px; border-radius: 3px; display: inline-block; }}
  svg.chart {{
    width: 100%;
    height: 220px;
    display: block;
    overflow: visible;
  }}
  .bar-row {{
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 8px;
    font-size: 13px;
  }}
  .bar-name {{ width: 155px; flex-shrink: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
  .bar-track {{ flex: 1; height: 12px; background: var(--panel-2); border-radius: 6px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 6px; }}
  .bar-val {{ width: 95px; text-align: right; font-size: 12px; color: var(--muted); font-variant-numeric: tabular-nums; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12.5px;
  }}
  th, td {{
    padding: 8px 10px;
    border-bottom: 1px solid var(--border);
    text-align: left;
  }}
  th {{ color: var(--muted); font-weight: 600; font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; }}
  tr:hover td {{ background: var(--panel-2); }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .empty {{ color: var(--muted); font-size: 13px; padding: 28px 0; text-align: center; }}
  .pill {{
    display: inline-block;
    padding: 2px 7px;
    border-radius: 5px;
    font-size: 11px;
    font-weight: 600;
  }}
  .pill-bad {{ background: #2d1316; color: #fca5a5; border: 1px solid #7f1d1d; }}
  .pill-ok {{ background: #102619; color: #86efac; border: 1px solid #14532d; }}
  .pill-warn {{ background: #2b1d0e; color: #fde68a; border: 1px solid #92400e; }}
  .compare-box {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    margin-bottom: 12px;
  }}
  .mini-card {{
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    font-size: 12px;
  }}
  .mini-card .t {{ color: var(--muted); font-size: 11px; text-transform: uppercase; }}
  .mini-card .m {{ font-size: 18px; font-weight: 700; margin-top: 2px; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>Quality Control Efficiency &amp; Learning Dashboard</h1>
    <div class="sub" id="subtitle"></div>
  </div>
  <div>
    <span class="badge" id="modelBadge"></span>
  </div>
</header>

<main>
  <section class="kpi-grid" id="kpis"></section>

  <section class="grid-2">
    <div class="panel">
      <h2>1. Acquisition Efficiency — Effective Yield &amp; Keep Rate</h2>
      <div class="hint">Tracks how much scraped volume turns into clean trainable data over time</div>
      <div class="legend">
        <span><i class="dot" style="background:var(--green)"></i>Effective Yield (kept / scraped)</span>
        <span><i class="dot" style="background:var(--blue)"></i>Eval Keep Rate (kept / evaluated)</span>
        <span><i class="dot" style="background:var(--red)"></i>Near-Duplicate Rate</span>
      </div>
      <div id="yieldChart"></div>
    </div>

    <div class="panel">
      <h2>2. Continuous Learning — v0 Rules vs. Active Observer</h2>
      <div class="hint">Precision@Keep, CV AUC, CV F1 across model versions &amp; human override reduction</div>
      <div class="compare-box" id="v0Compare"></div>
      <div class="legend">
        <span><i class="dot" style="background:var(--purple)"></i>Model CV AUC</span>
        <span><i class="dot" style="background:var(--green)"></i>CV Precision@Keep</span>
        <span><i class="dot" style="background:var(--cyan)"></i>CV F1</span>
      </div>
      <div id="learningChart"></div>
    </div>
  </section>

  <section class="grid-2">
    <div class="panel">
      <h2>3. Compute Efficiency — Per-Stage Latency Breakdown</h2>
      <div class="hint">Wall-clock seconds per run across Scrape, Stage 1 CPU, Stage 2-3 GPU SigLIP, Stage 4 FAISS, and Report</div>
      <div class="legend">
        <span><i class="dot" style="background:#38bdf8"></i>Scrape</span>
        <span><i class="dot" style="background:#22c55e"></i>Stage 1 CPU</span>
        <span><i class="dot" style="background:#a78bfa"></i>GPU SigLIP</span>
        <span><i class="dot" style="background:#f59e0b"></i>FAISS + Observer</span>
        <span><i class="dot" style="background:#94a3b8"></i>Report/Export</span>
      </div>
      <div id="latencyChart"></div>
    </div>

    <div class="panel">
      <h2>4. Provider ROI &amp; Low-Quality / Blocked Domains</h2>
      <div class="hint">Historical keep-rate by search provider and domains flagged for --policy blocklisting</div>
      <div id="providerBars" style="margin-bottom:14px"></div>
      <div id="domainTable"></div>
    </div>
  </section>

  <section class="panel">
    <h2>Observed Runs History</h2>
    <div class="hint">Per-run breakdown of yield, quality, compute speed, GPU VRAM, and human override rate</div>
    <div style="overflow-x:auto" id="runsTable"></div>
  </section>
</main>

<script>
const M = {safe_json};

function pct(v) {{
  return v === null || v === undefined ? "—" : (Number(v) * 100).toFixed(1) + "%";
}}
function num(v, d = 2) {{
  return v === null || v === undefined ? "—" : Number(v).toFixed(d);
}}

function lineChartSVG(labels, seriesList, yMin = 0, yMax = 1, yFmt = v => Math.round(v * 100) + "%") {{
  if (!labels.length) return `<div class="empty">Not enough data yet — run evaluate.py and observer.py train to populate.</div>`;
  const W = 600, H = 210, padL = 44, padR = 16, padT = 14, padB = 28;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const xAt = i => labels.length === 1 ? padL + plotW / 2 : padL + (i / (labels.length - 1)) * plotW;
  const yAt = v => padT + plotH - ((Math.max(yMin, Math.min(yMax, v)) - yMin) / Math.max(1e-6, yMax - yMin)) * plotH;

  let grid = "";
  for (let t = 0; t <= 4; t++) {{
    const v = yMin + (t / 4) * (yMax - yMin);
    const y = yAt(v);
    grid += `<line x1="${{padL}}" y1="${{y}}" x2="${{W - padR}}" y2="${{y}}" stroke="#262e40" stroke-dasharray="3,3" />`;
    grid += `<text x="${{padL - 8}}" y="${{y + 4}}" fill="#93a0b8" font-size="10" text-anchor="end">${{yFmt(v)}}</text>`;
  }}

  let xLabels = "";
  const step = Math.max(1, Math.ceil(labels.length / 10));
  labels.forEach((lbl, i) => {{
    if (i % step === 0 || i === labels.length - 1) {{
      xLabels += `<text x="${{xAt(i)}}" y="${{H - 6}}" fill="#93a0b8" font-size="10" text-anchor="middle">${{lbl}}</text>`;
    }}
  }});

  let paths = "";
  seriesList.forEach(s => {{
    const pts = [];
    s.values.forEach((v, i) => {{
      if (v !== null && v !== undefined) pts.push([xAt(i), yAt(v), v, labels[i]]);
    }});
    if (pts.length >= 2) {{
      const d = pts.map((p, i) => `${{i === 0 ? "M" : "L"}}${{p[0].toFixed(1)}},${{p[1].toFixed(1)}}`).join(" ");
      paths += `<path d="${{d}}" fill="none" stroke="${{s.color}}" stroke-width="2.4" stroke-linejoin="round" />`;
    }}
    pts.forEach(([x, y, v, lbl]) => {{
      paths += `<circle cx="${{x.toFixed(1)}}" cy="${{y.toFixed(1)}}" r="4" fill="${{s.color}}" stroke="#0d1017" stroke-width="1.5"><title>${{s.name}} (${{lbl}}): ${{yFmt(v)}}</title></circle>`;
    }});
  }});

  return `<svg class="chart" viewBox="0 0 ${{W}} ${{H}}">${{grid}}${{paths}}${{xLabels}}</svg>`;
}}

function stackedLatencySVG(runs) {{
  if (!runs.length) return `<div class="empty">No run timing telemetry recorded yet.</div>`;
  const W = 600, H = 210, padL = 44, padR = 16, padT = 14, padB = 28;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const stages = [
    ["scrape_time_s", "#38bdf8", "Scrape"],
    ["stage1_tech_s", "#22c55e", "Stage 1 CPU"],
    ["stage2_semantic_s", "#a78bfa", "GPU SigLIP"],
    ["stage3_dedupe_s", "#f59e0b", "FAISS Dedupe"],
    ["stage4_observer_s", "#fb923c", "Observer/Diversity"],
    ["stage5_report_s", "#94a3b8", "Report/Export"],
  ];
  const totals = runs.map(r => stages.reduce((acc, [k]) => acc + (Number(r[k]) || 0), 0));
  const maxT = Math.max(0.5, ...totals);
  const slotW = plotW / runs.length;
  const barW = Math.max(8, Math.min(42, slotW * 0.65));

  let grid = "";
  for (let t = 0; t <= 4; t++) {{
    const v = (t / 4) * maxT;
    const y = padT + plotH - (v / maxT) * plotH;
    grid += `<line x1="${{padL}}" y1="${{y}}" x2="${{W - padR}}" y2="${{y}}" stroke="#262e40" stroke-dasharray="3,3" />`;
    grid += `<text x="${{padL - 8}}" y="${{y + 4}}" fill="#93a0b8" font-size="10" text-anchor="end">${{v.toFixed(1)}}s</text>`;
  }}

  let bars = "";
  runs.forEach((r, idx) => {{
    const cx = padL + idx * slotW + slotW / 2;
    let curY = padT + plotH;
    stages.forEach(([k, color, label]) => {{
      const val = Number(r[k]) || 0;
      if (val <= 0) return;
      const h = (val / maxT) * plotH;
      curY -= h;
      bars += `<rect x="${{(cx - barW / 2).toFixed(1)}}" y="${{curY.toFixed(1)}}" width="${{barW.toFixed(1)}}" height="${{Math.max(1, h).toFixed(1)}}" fill="${{color}}"><title>Run #${{r.run_id}} ${{label}}: ${{val.toFixed(2)}}s</title></rect>`;
    }});
    bars += `<text x="${{cx.toFixed(1)}}" y="${{H - 6}}" fill="#93a0b8" font-size="10" text-anchor="middle">#${{r.run_id}}</text>`;
  }});

  return `<svg class="chart" viewBox="0 0 ${{W}} ${{H}}">${{grid}}${{bars}}</svg>`;
}}

function init() {{
  const acq = M.acquisition;
  const cmp = M.compute;
  const ql = M.quality_learning;
  const v0 = ql.v0_rule_baseline;
  const act = ql.active_observer_applied;

  document.getElementById("subtitle").textContent =
    `State: ${{M.state_dir}} | Runs observed: ${{M.runs_count}} | Generated: ${{M.generated_at.slice(0, 19).replace("T", " ")}} UTC`;
  document.getElementById("modelBadge").textContent =
    M.active_model_version > 0 ? `Active Observer Model v${{M.active_model_version}}` : "Rule Baseline (v0)";

  const kpis = [
    ["Effective Yield", pct(acq.effective_yield), `${{acq.total_kept}} kept / ${{acq.total_candidates || acq.total_evaluated}} seen`, "c-green"],
    ["Precision@Keep", pct(act.precision_at_keep), v0.labeled ? `v0 rules: ${{pct(v0.precision_at_keep)}} (${{v0.labeled}} labels)` : "Add human feedback to measure", "c-purple"],
    ["Human Override Rate", pct(act.override_rate), ql.override_rate_delta !== null ? `vs v0: ${{(ql.override_rate_delta * 100).toFixed(1)}}% pts` : "Tracks manual corrections", "c-amber"],
    ["Sec / Clean Image", cmp.sec_per_clean_img !== null ? cmp.sec_per_clean_img + "s" : "—", cmp.eval_img_per_s ? `Eval throughput: ${{cmp.eval_img_per_s}} img/s` : "End-to-end cost", "c-blue"],
    ["Peak GPU VRAM", cmp.peak_vram_mb ? cmp.peak_vram_mb + " MB" : "CPU", `Early-exit GPU skips: ${{cmp.early_exit_skipped}}`, "c-cyan"],
    ["Policy Blocked Junk", acq.policy_blocked_urls, `${{acq.low_quality_domains.length}} low-rep hosts tracked`, "c-red"],
  ];
  document.getElementById("kpis").innerHTML = kpis.map(([l, v, s, cls]) => `
    <div class="kpi">
      <div class="lbl">${{l}}</div>
      <div class="val ${{cls}}">${{v}}</div>
      <div class="sub">${{s}}</div>
    </div>`).join("");

  // Chart 1: Yield & Keep Rate
  const runs = M.runs_series || [];
  const runLabels = runs.map(r => "#" + r.run_id);
  document.getElementById("yieldChart").innerHTML = lineChartSVG(runLabels, [
    {{ name: "Effective Yield", color: "#22c55e", values: runs.map(r => r.effective_yield) }},
    {{ name: "Keep Rate", color: "#60a5fa", values: runs.map(r => r.keep_rate) }},
    {{ name: "Near-Dup Rate", color: "#ef4444", values: runs.map(r => r.duplicate_rate) }},
  ]);

  // Chart 2: v0 vs Observer compare + Model learning curve
  document.getElementById("v0Compare").innerHTML = `
    <div class="mini-card">
      <div class="t">v0 Static Rules (${{v0.labeled}} labels)</div>
      <div class="m">P@Keep: ${{pct(v0.precision_at_keep)}} · Override: ${{pct(v0.override_rate)}}</div>
    </div>
    <div class="mini-card">
      <div class="t">Active Observer v${{M.active_model_version}} (CV)</div>
      <div class="m c-purple">AUC: ${{num(ql.active_model_cv.cv_auc, 3)}} · F1: ${{num(ql.active_model_cv.cv_f1, 3)}}</div>
    </div>`;

  const ms = ql.model_series || [];
  document.getElementById("learningChart").innerHTML = lineChartSVG(
    ms.map(m => `v${{m.version}} (${{m.total_labels}})`),
    [
      {{ name: "CV AUC", color: "#a78bfa", values: ms.map(m => m.cv_auc) }},
      {{ name: "CV Precision@Keep", color: "#22c55e", values: ms.map(m => m.cv_precision) }},
      {{ name: "CV F1", color: "#22d3ee", values: ms.map(m => m.cv_f1) }},
    ]
  );

  // Chart 3: Latency breakdown
  document.getElementById("latencyChart").innerHTML = stackedLatencySVG(runs);

  // Chart 4: Providers & Domains
  const provs = Object.entries(acq.provider_reputations || {{}});
  const provEl = document.getElementById("providerBars");
  if (!provs.length) {{
    provEl.innerHTML = `<div class="empty">No provider attribution recorded yet.</div>`;
  }} else {{
    provEl.innerHTML = provs.map(([name, info]) => `
      <div class="bar-row">
        <span class="bar-name"><strong>${{name}}</strong></span>
        <div class="bar-track"><div class="bar-fill" style="width:${{Math.round(info.keep_rate * 100)}}%;background:var(--green)"></div></div>
        <span class="bar-val">${{pct(info.keep_rate)}} · n=${{info.samples}}</span>
      </div>`).join("");
  }}

  const lowDoms = acq.low_quality_domains || [];
  const domEl = document.getElementById("domainTable");
  if (!lowDoms.length) {{
    domEl.innerHTML = `<div style="color:var(--muted);font-size:12px">No chronic low-quality domains detected yet.</div>`;
  }} else {{
    domEl.innerHTML = `<table>
      <thead><tr><th>Low-Quality / Blocked Host</th><th class="num">Keep Rate</th><th class="num">Samples</th><th>Policy</th></tr></thead>
      <tbody>${{lowDoms.map(d => `
        <tr>
          <td>${{d.domain}}</td>
          <td class="num">${{pct(d.keep_rate)}}</td>
          <td class="num">${{d.samples}}</td>
          <td>${{d.keep_rate < 0.28 && d.samples >= 5 ? '<span class="pill pill-bad">BLOCKED</span>' : '<span class="pill pill-warn">WATCH</span>'}}</td>
        </tr>`).join("")}}</tbody>
    </table>`;
  }}

  // Runs table
  const rtEl = document.getElementById("runsTable");
  if (!runs.length) {{
    rtEl.innerHTML = `<div class="empty">No runs observed yet.</div>`;
  }} else {{
    rtEl.innerHTML = `<table>
      <thead>
        <tr>
          <th>Run</th><th>Query</th><th>Model</th>
          <th class="num">Kept / Total</th><th class="num">Yield</th><th class="num">Dup %</th>
          <th class="num">Avg Q</th><th class="num">Eval Time</th><th class="num">s / Clean</th>
          <th class="num">VRAM</th><th class="num">Override %</th>
        </tr>
      </thead>
      <tbody>${{[...runs].reverse().map(r => `
        <tr>
          <td>#${{r.run_id}}</td>
          <td>${{r.query || "—"}}</td>
          <td>v${{r.model_version}}</td>
          <td class="num">${{r.keep}} / ${{r.total}}</td>
          <td class="num">${{pct(r.effective_yield)}}</td>
          <td class="num">${{pct(r.duplicate_rate)}}</td>
          <td class="num">${{num(r.avg_quality, 1)}}</td>
          <td class="num">${{num(r.total_eval_s, 2)}}s</td>
          <td class="num">${{r.sec_per_clean_img !== null ? r.sec_per_clean_img + "s" : "—"}}</td>
          <td class="num">${{r.peak_vram_mb ? r.peak_vram_mb + " MB" : "CPU"}}</td>
          <td class="num">${{pct(r.override_rate)}}</td>
        </tr>`).join("")}}</tbody>
    </table>`;
  }}
}}

init();
</script>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_doc, encoding="utf-8")
    return output_path
