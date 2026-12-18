"""Stage 5: Standalone offline interactive HTML audit report (CleanVision + fastdup style)."""

from __future__ import annotations

import base64
import html
import io
import json
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from PIL import Image, ImageOps


def _make_thumbnail_data_uri(image_path: Path, max_size: int = 180) -> str:
    """Create a small base64 JPEG data URI for offline embedding."""
    try:
        with Image.open(image_path) as raw:
            img = ImageOps.exif_transpose(raw)
            img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
            if img.mode != "RGB":
                if img.mode in ("RGBA", "LA") or (
                    img.mode == "P" and "transparency" in img.info
                ):
                    rgba = img.convert("RGBA")
                    bg = Image.new("RGB", rgba.size, (24, 24, 28))
                    bg.paste(rgba, mask=rgba.split()[-1])
                    img = bg
                else:
                    img = img.convert("RGB")
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=68, optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"
    except Exception:
        return ""


def _select_records_for_report(
    records: Sequence[dict[str, Any]],
    max_images: int,
) -> list[dict[str, Any]]:
    """Keep all records up to *max_images*, or a balanced slice of keep/review/reject."""
    if len(records) <= max_images:
        return list(records)
    by_dec: dict[str, list[dict[str, Any]]] = {"keep": [], "review": [], "reject": []}
    for rec in records:
        by_dec.setdefault(str(rec.get("decision", "review")), []).append(rec)
    quota = max(1, max_images // 3)
    selected: list[dict[str, Any]] = []
    for key in ("keep", "review", "reject"):
        selected.extend(by_dec.get(key, [])[:quota])
    if len(selected) < max_images:
        seen = {r["filename"] for r in selected}
        for rec in records:
            if rec["filename"] not in seen:
                selected.append(rec)
                if len(selected) >= max_images:
                    break
    return selected


def generate_html_report(
    records: Sequence[dict[str, Any]],
    summary: dict[str, Any],
    output_path: Path,
    *,
    max_images: int = 500,
) -> Path:
    """Write a self-contained interactive HTML audit dashboard to *output_path*."""
    issue_counts: Counter[str] = Counter()
    hist_bins = [0] * 10
    for rec in records:
        for issue in rec.get("reasons") or []:
            issue_counts[str(issue)] += 1
        score = float(rec.get("quality_score") or 0.0)
        b = min(9, max(0, int(score // 10)))
        hist_bins[b] += 1

    # Always include duplicate cluster members if possible so the Clusters tab is rich.
    chosen = _select_records_for_report(records, max_images=max_images)
    ui_items: list[dict[str, Any]] = []
    for rec in chosen:
        thumb = _make_thumbnail_data_uri(Path(str(rec["path"]))) if rec.get("valid", True) else ""
        ui_items.append(
            {
                "filename": rec.get("filename", ""),
                "decision": rec.get("decision", "review"),
                "quality_score": round(float(rec.get("quality_score") or 0.0), 1),
                "reasons": rec.get("reasons") or [],
                "width": rec.get("width", 0),
                "height": rec.get("height", 0),
                "format": rec.get("format", ""),
                "file_kb": round(float(rec.get("file_bytes") or 0) / 1024.0, 1),
                "sharpness": rec.get("sharpness_score"),
                "exposure": rec.get("exposure_score"),
                "information": rec.get("information_score"),
                "resolution": rec.get("resolution_score"),
                "relevance": rec.get("relevance_score"),
                "aesthetic": rec.get("aesthetic_score"),
                "junk": rec.get("junk_score"),
                "junk_label": rec.get("junk_label", ""),
                "knn_sim": rec.get("knn_similarity"),
                "uniqueness": rec.get("uniqueness_score"),
                "learned_prob": rec.get("learned_keep_prob"),
                "uncertainty": rec.get("uncertainty_score"),
                "domain_rep": rec.get("domain_reputation"),
                "watermark_score": rec.get("watermark_text_score"),
                "obj_detected": rec.get("object_detected"),
                "obj_conf": rec.get("object_max_conf"),
                "obj_area": rec.get("object_max_area_ratio"),
                "obj_boxes": rec.get("object_boxes") or [],
                "embed_x": rec.get("embed_x"),
                "embed_y": rec.get("embed_y"),
                "visual_cluster": rec.get("visual_cluster_id"),
                "cluster_id": rec.get("duplicate_cluster_id"),
                "is_dup": bool(rec.get("is_near_duplicate", False)),
                "dup_of": rec.get("duplicate_of", ""),
                "dup_sim": rec.get("duplicate_similarity"),
                "source": rec.get("source", ""),
                "url": rec.get("url", ""),
                "title": rec.get("title", ""),
                "thumb": thumb,
            }
        )

    payload = {
        "summary": summary,
        "issue_counts": issue_counts.most_common(),
        "hist_bins": hist_bins,
        "total_records": len(records),
        "shown_records": len(ui_items),
        "items": ui_items,
    }
    # Escape closing script tags safely for inline JSON embedding.
    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    query_title = html.escape(str(summary.get("query") or Path(str(summary.get("input_dir", "Dataset"))).name))

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Dataset Quality Audit — {query_title}</title>
<style>
  :root {{
    --bg: #0f1117;
    --panel: #171a23;
    --panel-2: #1f2430;
    --border: #2c3344;
    --text: #e8ecf4;
    --muted: #9aa4b8;
    --keep: #22c55e;
    --review: #f59e0b;
    --reject: #ef4444;
    --accent: #60a5fa;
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
    border-bottom: 1px solid var(--border);
    background: var(--panel);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }}
  header h1 {{ margin: 0; font-size: 20px; font-weight: 600; }}
  header .sub {{ color: var(--muted); font-size: 13px; margin-top: 2px; }}
  main {{ max-width: 1480px; margin: 0 auto; padding: 20px 28px 60px; }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 12px;
    margin-bottom: 18px;
  }}
  .kpi {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
  }}
  .kpi .label {{ font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi .val {{ font-size: 26px; font-weight: 700; margin-top: 4px; }}
  .kpi .pct {{ font-size: 12px; color: var(--muted); }}
  .c-keep {{ color: var(--keep); }}
  .c-review {{ color: var(--review); }}
  .c-reject {{ color: var(--reject); }}
  .c-accent {{ color: var(--accent); }}
  .charts {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 14px;
    margin-bottom: 20px;
  }}
  @media (max-width: 900px) {{ .charts {{ grid-template-columns: 1fr; }} }}
  .panel {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px;
  }}
  .panel h2 {{ margin: 0 0 12px; font-size: 14px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .hist {{
    display: flex;
    align-items: flex-end;
    gap: 6px;
    height: 130px;
    padding-top: 10px;
  }}
  .hist-col {{
    flex: 1;
    display: flex;
    flex-direction: column;
    align-items: center;
    height: 100%;
    justify-content: flex-end;
  }}
  .hist-bar {{
    width: 100%;
    background: linear-gradient(180deg, #60a5fa, #2563eb);
    border-radius: 4px 4px 0 0;
    min-height: 2px;
  }}
  .hist-cnt {{ font-size: 10px; color: var(--muted); margin-bottom: 3px; }}
  .hist-lbl {{ font-size: 10px; color: var(--muted); margin-top: 5px; }}
  .issue-row {{
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 7px;
    font-size: 13px;
    cursor: pointer;
    padding: 3px 6px;
    border-radius: 6px;
  }}
  .issue-row:hover {{ background: var(--panel-2); }}
  .issue-name {{ width: 155px; flex-shrink: 0; color: var(--text); }}
  .issue-track {{ flex: 1; height: 10px; background: var(--panel-2); border-radius: 5px; overflow: hidden; }}
  .issue-fill {{ height: 100%; background: var(--reject); border-radius: 5px; }}
  .issue-cnt {{ width: 42px; text-align: right; color: var(--muted); font-variant-numeric: tabular-nums; }}
  .toolbar {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
    margin-bottom: 16px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
  }}
  .tab-btn, .pill {{
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 6px 12px;
    font-size: 13px;
    cursor: pointer;
  }}
  .tab-btn.active, .pill.active {{
    background: var(--accent);
    color: #0b1020;
    border-color: var(--accent);
    font-weight: 600;
  }}
  select, input[type="search"] {{
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 6px 10px;
    font-size: 13px;
  }}
  .spacer {{ flex: 1; }}
  .grid {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(210px, 1fr));
    gap: 12px;
  }}
  .card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
    cursor: pointer;
    transition: transform 0.12s ease, border-color 0.12s ease;
  }}
  .card:hover {{ transform: translateY(-2px); border-color: var(--accent); }}
  .card.d-keep {{ border-top: 3px solid var(--keep); }}
  .card.d-review {{ border-top: 3px solid var(--review); }}
  .card.d-reject {{ border-top: 3px solid var(--reject); }}
  .thumb-wrap {{
    height: 155px;
    background: #0b0d12;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    position: relative;
  }}
  .thumb-wrap img {{ max-width: 100%; max-height: 100%; object-fit: contain; }}
  .score-badge {{
    position: absolute;
    top: 7px;
    right: 7px;
    background: rgba(15, 17, 23, 0.86);
    border: 1px solid var(--border);
    padding: 2px 7px;
    border-radius: 6px;
    font-size: 12px;
    font-weight: 700;
  }}
  .card-body {{ padding: 10px; font-size: 12px; }}
  .fname {{
    font-weight: 600;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    margin-bottom: 4px;
  }}
  .meta-line {{ color: var(--muted); font-size: 11px; margin-bottom: 6px; }}
  .tags {{ display: flex; flex-wrap: wrap; gap: 4px; }}
  .tag {{
    font-size: 10px;
    padding: 2px 6px;
    border-radius: 4px;
    background: var(--panel-2);
    border: 1px solid var(--border);
    color: var(--muted);
  }}
  .tag.bad {{ color: #fca5a5; border-color: #7f1d1d; background: #2a1417; }}
  .tag.good {{ color: #86efac; border-color: #14532d; background: #102619; }}
  .cluster-box {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px;
    margin-bottom: 14px;
  }}
  .cluster-title {{ font-size: 13px; font-weight: 600; margin-bottom: 10px; color: var(--accent); }}
  .cluster-row {{ display: flex; flex-wrap: wrap; gap: 10px; }}
  .cluster-row .card {{ width: 195px; }}
  dialog {{
    background: var(--panel);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 12px;
    max-width: 680px;
    width: 92vw;
    padding: 18px 20px;
  }}
  dialog::backdrop {{ background: rgba(0, 0, 0, 0.72); }}
  .modal-top {{ display: flex; gap: 16px; flex-wrap: wrap; }}
  .modal-top img {{ max-width: 240px; max-height: 220px; border-radius: 8px; background: #0b0d12; object-fit: contain; }}
  .metric-bar-row {{ display: flex; align-items: center; gap: 8px; margin: 5px 0; font-size: 12px; }}
  .metric-bar-row span:first-child {{ width: 110px; color: var(--muted); }}
  .m-track {{ flex: 1; height: 8px; background: var(--panel-2); border-radius: 4px; overflow: hidden; }}
  .m-fill {{ height: 100%; background: var(--accent); }}
  .close-btn {{
    float: right;
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 4px 10px;
    cursor: pointer;
  }}
  .drift-banner {{
    background: #2b1d0e;
    border: 1px solid #92400e;
    color: #fde68a;
    border-radius: 10px;
    padding: 12px 16px;
    margin-bottom: 16px;
    font-size: 13px;
  }}
  .fb-bar {{
    display: flex;
    gap: 5px;
    margin-top: 8px;
  }}
  .fb-btn {{
    flex: 1;
    font-size: 11px;
    padding: 4px 6px;
    border-radius: 5px;
    border: 1px solid var(--border);
    background: var(--panel-2);
    color: var(--muted);
    cursor: pointer;
  }}
  .fb-btn.k-active {{
    background: #14532d;
    border-color: var(--keep);
    color: #bbf7d0;
    font-weight: 600;
  }}
  .fb-btn.r-active {{
    background: #7f1d1d;
    border-color: var(--reject);
    color: #fecaca;
    font-weight: 600;
  }}
  .export-fb-btn {{
    background: #14532d;
    color: #dcfce7;
    border: 1px solid var(--keep);
    border-radius: 7px;
    padding: 6px 12px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
  }}
  .map-wrap {{
    position: relative;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px;
  }}
  svg.embed-svg {{
    width: 100%;
    height: 520px;
    background: #0b0d13;
    border-radius: 8px;
    border: 1px solid var(--border);
    display: block;
  }}
  .map-tooltip {{
    position: fixed;
    pointer-events: none;
    background: var(--panel);
    border: 1px solid var(--accent);
    border-radius: 8px;
    padding: 8px;
    width: 205px;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.55);
    display: none;
    z-index: 999;
    font-size: 11px;
  }}
  .map-tooltip img {{
    width: 100%;
    height: 110px;
    object-fit: contain;
    background: #0b0d12;
    border-radius: 5px;
    margin-bottom: 5px;
  }}
  .modal-img-wrap {{
    position: relative;
    display: inline-block;
    max-width: 260px;
  }}
  .modal-img-wrap img {{
    display: block;
    max-width: 260px;
    max-height: 230px;
    border-radius: 8px;
    background: #0b0d12;
  }}
  .bbox-overlay {{
    position: absolute;
    inset: 0;
    pointer-events: none;
  }}
  .bbox-rect {{
    position: absolute;
    border: 2px solid #22c55e;
    border-radius: 2px;
    box-shadow: 0 0 0 1px rgba(0,0,0,0.6);
  }}
  .bbox-lbl {{
    position: absolute;
    top: -16px;
    left: -1px;
    background: #22c55e;
    color: #052e16;
    font-size: 9px;
    font-weight: 700;
    padding: 1px 4px;
    border-radius: 2px;
  }}
</style>
</head>
<body>
<header>
  <div>
    <h1>Dataset Quality Audit — {query_title}</h1>
    <div class="sub" id="subline"></div>
  </div>
  <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center">
    <button class="tab-btn active" id="tabGallery" onclick="switchTab('gallery')">Gallery</button>
    <button class="tab-btn" id="tabClusters" onclick="switchTab('clusters')">Duplicate Clusters</button>
    <button class="tab-btn" id="tabMap" onclick="switchTab('map')">2D Embedding Map</button>
    <button class="export-fb-btn" id="exportFbBtn" onclick="exportFeedback()">Export feedback.json (0)</button>
  </div>
</header>
<main>
  <div id="driftBanner"></div>
  <section class="kpi-grid" id="kpis"></section>
  <section class="charts">
    <div class="panel">
      <h2>Quality Score Distribution (0–100)</h2>
      <div class="hist" id="hist"></div>
    </div>
    <div class="panel">
      <h2>Detected Issues (click to filter)</h2>
      <div id="issues"></div>
    </div>
  </section>

  <section id="galleryView">
    <div class="toolbar">
      <button class="pill active" data-dec="all" onclick="setDecision('all')">All</button>
      <button class="pill" data-dec="keep" onclick="setDecision('keep')">Keep</button>
      <button class="pill" data-dec="review" onclick="setDecision('review')">Review</button>
      <button class="pill" data-dec="reject" onclick="setDecision('reject')">Reject</button>
      <select id="issueFilter" onchange="renderGallery()">
        <option value="">All issues</option>
      </select>
      <select id="sortBy" onchange="renderGallery()">
        <option value="score_desc">Sort: Quality (High → Low)</option>
        <option value="score_asc">Sort: Quality (Low → High)</option>
        <option value="uncertain_desc">Sort: Most Uncertain (Active Learning)</option>
        <option value="rel_desc">Sort: Relevance (High → Low)</option>
        <option value="rel_asc">Sort: Relevance (Low → High)</option>
        <option value="sharp_asc">Sort: Sharpness (Blurry first)</option>
        <option value="knn_asc">Sort: kNN Sim (Outliers first)</option>
      </select>
      <input type="search" id="searchBox" placeholder="Filter filename or title..." oninput="renderGallery()" />
      <span class="spacer"></span>
      <span id="shownCount" style="font-size:12px;color:var(--muted)"></span>
    </div>
    <div class="grid" id="grid"></div>
  </section>

  <section id="clustersView" style="display:none"></section>

  <section id="mapView" style="display:none">
    <div class="toolbar">
      <span style="font-size:13px;color:var(--muted)">Color points by:</span>
      <select id="mapColorBy" onchange="renderEmbeddingMap()">
        <option value="decision">Decision (Keep / Review / Reject)</option>
        <option value="quality">Quality Score (0–100)</option>
        <option value="relevance">SigLIP Relevance</option>
        <option value="uncertainty">Observer Uncertainty</option>
      </select>
      <span style="font-size:12px;color:var(--muted)">Hover to preview thumbnail · Click any dot to inspect &amp; label</span>
    </div>
    <div class="map-wrap" id="mapContainer"></div>
  </section>
</main>
<div class="map-tooltip" id="mapTooltip"></div>

<dialog id="detailModal">
  <button class="close-btn" onclick="document.getElementById('detailModal').close()">Close</button>
  <div id="modalContent"></div>
</dialog>

<script>
const DATA = {safe_json};
let currentDecision = "all";
const FEEDBACK = {{}}; // filename -> "keep" | "reject"

function setFeedback(event, filename, label) {{
  if (event) event.stopPropagation();
  if (FEEDBACK[filename] === label) {{
    delete FEEDBACK[filename];
  }} else {{
    FEEDBACK[filename] = label;
  }}
  const count = Object.keys(FEEDBACK).length;
  document.getElementById("exportFbBtn").textContent = `Export feedback.json (${{count}})`;
  renderGallery();
  renderClusters();
}}

function exportFeedback() {{
  const payload = {{
    query: DATA.summary.query || "",
    input_dir: DATA.summary.input_dir || "",
    exported_at: new Date().toISOString(),
    labels: FEEDBACK,
  }};
  const blob = new Blob([JSON.stringify(payload, null, 2)], {{ type: "application/json" }});
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "feedback.json";
  a.click();
  URL.revokeObjectURL(url);
}}

function pct(n, total) {{
  return total ? ((100 * n) / total).toFixed(1) + "%" : "0%";
}}

function fmt(v) {{
  return v === null || v === undefined ? "—" : Number(v).toFixed(3);
}}

function init() {{
  const s = DATA.summary;
  const obsTag = s.observer_model_version ? ` | Observer v${{s.observer_model_version}}` : "";
  document.getElementById("subline").textContent =
    `Directory: ${{s.input_dir}} | Model: ${{s.semantic_model || "CPU-only"}}${{obsTag}} | Showing ${{DATA.shown_records}} of ${{DATA.total_records}} images`;

  const alerts = s.drift_alerts || [];
  if (alerts.length) {{
    document.getElementById("driftBanner").innerHTML = `<div class="drift-banner"><strong>Quality Drift Detected:</strong> ` +
      alerts.map(a => a.message).join(" · ") + `</div>`;
  }}

  const kpis = [
    ["Total Images", s.total, "", "c-accent"],
    ["Keep", s.keep, pct(s.keep, s.total), "c-keep"],
    ["Review", s.review, pct(s.review, s.total), "c-review"],
    ["Reject", s.reject, pct(s.reject, s.total), "c-reject"],
    ["Dup Clusters", s.duplicate_clusters, `${{s.near_duplicates}} dupes`, "c-accent"],
    ["Avg Quality", Number(s.avg_quality_score || 0).toFixed(1), "/ 100", "c-accent"],
  ];
  document.getElementById("kpis").innerHTML = kpis.map(([l, v, p, cls]) => `
    <div class="kpi">
      <div class="label">${{l}}</div>
      <div class="val ${{cls}}">${{v}}</div>
      <div class="pct">${{p}}</div>
    </div>`).join("");

  const maxBin = Math.max(1, ...DATA.hist_bins);
  document.getElementById("hist").innerHTML = DATA.hist_bins.map((c, idx) => `
    <div class="hist-col">
      <div class="hist-cnt">${{c || ""}}</div>
      <div class="hist-bar" style="height:${{Math.round((c / maxBin) * 100)}}%"></div>
      <div class="hist-lbl">${{idx * 10}}</div>
    </div>`).join("");

  const issuesEl = document.getElementById("issues");
  const selectEl = document.getElementById("issueFilter");
  if (!DATA.issue_counts.length) {{
    issuesEl.innerHTML = `<div style="color:var(--muted);font-size:13px">No issues detected!</div>`;
  }} else {{
    const maxIssue = Math.max(1, DATA.issue_counts[0][1]);
    issuesEl.innerHTML = DATA.issue_counts.map(([name, cnt]) => `
      <div class="issue-row" onclick="filterByIssue('${{name}}')">
        <span class="issue-name">${{name}}</span>
        <div class="issue-track"><div class="issue-fill" style="width:${{Math.round((cnt / maxIssue) * 100)}}%"></div></div>
        <span class="issue-cnt">${{cnt}}</span>
      </div>`).join("");
    DATA.issue_counts.forEach(([name, cnt]) => {{
      const opt = document.createElement("option");
      opt.value = name;
      opt.textContent = `${{name}} (${{cnt}})`;
      selectEl.appendChild(opt);
    }});
  }}

  renderGallery();
  renderClusters();
  renderEmbeddingMap();
}}

function switchTab(tab) {{
  document.getElementById("galleryView").style.display = tab === "gallery" ? "block" : "none";
  document.getElementById("clustersView").style.display = tab === "clusters" ? "block" : "none";
  document.getElementById("mapView").style.display = tab === "map" ? "block" : "none";
  document.getElementById("tabGallery").classList.toggle("active", tab === "gallery");
  document.getElementById("tabClusters").classList.toggle("active", tab === "clusters");
  document.getElementById("tabMap").classList.toggle("active", tab === "map");
}}

function setDecision(dec) {{
  currentDecision = dec;
  document.querySelectorAll(".pill").forEach(b => b.classList.toggle("active", b.dataset.dec === dec));
  renderGallery();
}}

function filterByIssue(issue) {{
  switchTab("gallery");
  document.getElementById("issueFilter").value = issue;
  renderGallery();
}}

function cardHtml(item, idx, extraTag = "") {{
  const tags = item.reasons.length
    ? item.reasons.map(r => `<span class="tag bad">${{r}}</span>`).join("")
    : `<span class="tag good">clean</span>`;
  const thumb = item.thumb
    ? `<img src="${{item.thumb}}" loading="lazy" alt="" />`
    : `<span style="color:var(--muted);font-size:12px">No preview</span>`;
  const fb = FEEDBACK[item.filename] || "";
  const safeName = item.filename.replace(/\\/g, "\\\\").replace(/'/g, "\\'");
  return `
    <div class="card d-${{item.decision}}" onclick="openDetail(${{idx}})">
      <div class="thumb-wrap">
        ${{thumb}}
        <span class="score-badge">${{item.quality_score}}</span>
      </div>
      <div class="card-body">
        <div class="fname" title="${{item.filename}}">${{item.filename}}</div>
        <div class="meta-line">${{item.width}}×${{item.height}} · ${{item.file_kb}} KB${{item.relevance !== null ? ` · rel ${{Number(item.relevance).toFixed(2)}}` : ""}}</div>
        <div class="tags">${{extraTag}}${{tags}}</div>
        <div class="fb-bar">
          <button class="fb-btn ${{fb === "keep" ? "k-active" : ""}}" onclick="setFeedback(event, '${{safeName}}', 'keep')">✓ Keep</button>
          <button class="fb-btn ${{fb === "reject" ? "r-active" : ""}}" onclick="setFeedback(event, '${{safeName}}', 'reject')">✗ Reject</button>
        </div>
      </div>
    </div>`;
}}

function renderGallery() {{
  const issue = document.getElementById("issueFilter").value;
  const q = document.getElementById("searchBox").value.trim().toLowerCase();
  const sort = document.getElementById("sortBy").value;

  let indexed = DATA.items.map((item, idx) => ({{ item, idx }}));
  if (currentDecision !== "all") {{
    indexed = indexed.filter(x => x.item.decision === currentDecision);
  }}
  if (issue) {{
    indexed = indexed.filter(x => x.item.reasons.includes(issue));
  }}
  if (q) {{
    indexed = indexed.filter(x =>
      x.item.filename.toLowerCase().includes(q) || (x.item.title || "").toLowerCase().includes(q)
    );
  }}

  const num = (v, fallback) => (v === null || v === undefined ? fallback : Number(v));
  indexed.sort((a, b) => {{
    if (sort === "score_desc") return b.item.quality_score - a.item.quality_score;
    if (sort === "score_asc") return a.item.quality_score - b.item.quality_score;
    if (sort === "uncertain_desc") return num(b.item.uncertainty, -1) - num(a.item.uncertainty, -1);
    if (sort === "rel_desc") return num(b.item.relevance, -1) - num(a.item.relevance, -1);
    if (sort === "rel_asc") return num(a.item.relevance, 9) - num(b.item.relevance, 9);
    if (sort === "sharp_asc") return num(a.item.sharpness, 9) - num(b.item.sharpness, 9);
    if (sort === "knn_asc") return num(a.item.knn_sim, 9) - num(b.item.knn_sim, 9);
    return 0;
  }});

  document.getElementById("shownCount").textContent = `${{indexed.length}} images`;
  document.getElementById("grid").innerHTML = indexed.map(x => cardHtml(x.item, x.idx)).join("");
}}

function renderClusters() {{
  const groups = new Map();
  DATA.items.forEach((item, idx) => {{
    if (item.cluster_id !== null && item.cluster_id !== undefined) {{
      if (!groups.has(item.cluster_id)) groups.set(item.cluster_id, []);
      groups.get(item.cluster_id).push({{ item, idx }});
    }}
  }});
  const container = document.getElementById("clustersView");
  if (!groups.size) {{
    container.innerHTML = `<div class="panel">No near-duplicate clusters found!</div>`;
    return;
  }}
  let htmlOut = "";
  for (const [cid, members] of groups.entries()) {{
    members.sort((a, b) => (a.item.is_dup ? 1 : 0) - (b.item.is_dup ? 1 : 0));
    htmlOut += `<div class="cluster-box"><div class="cluster-title">Cluster #${{cid}} (${{members.length}} images)</div><div class="cluster-row">`;
    for (const {{ item, idx }} of members) {{
      const badge = item.is_dup
        ? `<span class="tag bad">DROPPED${{item.dup_sim ? ` (${{Number(item.dup_sim).toFixed(2)}})` : ""}}</span>`
        : `<span class="tag good">WINNER</span>`;
      htmlOut += cardHtml(item, idx, badge);
    }}
    htmlOut += `</div></div>`;
  }}
  container.innerHTML = htmlOut;
}}

function heatColor(t) {{
  const v = Math.max(0, Math.min(1, Number(t) || 0));
  const r = Math.round(239 * (1 - v) + 34 * v);
  const g = Math.round(68 * (1 - v) + 197 * v);
  const b = Math.round(68 * (1 - v) + 94 * v);
  return `rgb(${{r}},${{g}},${{b}})`;
}}

function renderEmbeddingMap() {{
  const container = document.getElementById("mapContainer");
  const pts = DATA.items
    .map((item, idx) => ({{ item, idx }}))
    .filter(x => x.item.embed_x !== null && x.item.embed_x !== undefined && x.item.embed_y !== null && x.item.embed_y !== undefined);
  if (!pts.length) {{
    container.innerHTML = `<div style="color:var(--muted);padding:30px;text-align:center">No 2D embeddings available (run evaluate.py without --no-semantic).</div>`;
    return;
  }}
  const mode = document.getElementById("mapColorBy").value;
  const W = 1000, H = 520, pad = 34;
  const decColor = {{ keep: "#22c55e", review: "#f59e0b", reject: "#ef4444" }};

  let dots = "";
  pts.forEach(({{ item, idx }}) => {{
    const x = pad + Number(item.embed_x) * (W - 2 * pad);
    const y = pad + (1 - Number(item.embed_y)) * (H - 2 * pad);
    let color = decColor[item.decision] || "#60a5fa";
    if (mode === "quality") color = heatColor(item.quality_score / 100);
    else if (mode === "relevance") color = heatColor(item.relevance ?? 0.5);
    else if (mode === "uncertainty") color = heatColor(1 - (item.uncertainty ?? 0));
    const r = item.is_dup ? 5.5 : 7.5;
    const stroke = FEEDBACK[item.filename] ? "#ffffff" : "#0b0d13";
    dots += `<circle cx="${{x.toFixed(1)}}" cy="${{y.toFixed(1)}}" r="${{r}}" fill="${{color}}" stroke="${{stroke}}" stroke-width="1.8" opacity="0.88" style="cursor:pointer" onmouseenter="showMapTip(event, ${{idx}})" onmousemove="moveMapTip(event)" onmouseleave="hideMapTip()" onclick="openDetail(${{idx}})" />`;
  }});

  container.innerHTML = `<svg class="embed-svg" viewBox="0 0 ${{W}} ${{H}}">${{dots}}</svg>`;
}}

function showMapTip(ev, idx) {{
  const item = DATA.items[idx];
  const tip = document.getElementById("mapTooltip");
  tip.innerHTML = `
    ${{item.thumb ? `<img src="${{item.thumb}}" />` : ""}}
    <div style="font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${{item.filename}}</div>
    <div style="color:var(--muted)">Q=${{item.quality_score}} · ${{item.decision.toUpperCase()}}${{item.relevance !== null ? ` · rel ${{Number(item.relevance).toFixed(2)}}` : ""}}</div>
    <div style="color:#fca5a5">${{item.reasons.join(", ") || "clean"}}</div>`;
  tip.style.display = "block";
  moveMapTip(ev);
}}
function moveMapTip(ev) {{
  const tip = document.getElementById("mapTooltip");
  tip.style.left = Math.min(window.innerWidth - 225, ev.clientX + 14) + "px";
  tip.style.top = Math.min(window.innerHeight - 200, ev.clientY + 14) + "px";
}}
function hideMapTip() {{
  document.getElementById("mapTooltip").style.display = "none";
}}

function openDetail(idx) {{
  const item = DATA.items[idx];
  const metrics = [
    ["Resolution", item.resolution],
    ["Sharpness", item.sharpness],
    ["Exposure", item.exposure],
    ["Information", item.information],
    ["Relevance", item.relevance],
    ["Aesthetic", item.aesthetic],
    ["Uniqueness", item.uniqueness],
    ["kNN Similarity", item.knn_sim],
    ["Text/Watermark", item.watermark_score],
    ["YOLO Obj Conf", item.obj_conf],
    ["YOLO Box Area", item.obj_area],
    ["Observer P(keep)", item.learned_prob],
    ["Uncertainty", item.uncertainty],
    ["Domain Rep", item.domain_rep],
    ["Junk Prob (" + (item.junk_label || "-") + ")", item.junk],
  ].filter(([_, v]) => v !== null && v !== undefined);

  const bars = metrics.map(([name, val]) => `
    <div class="metric-bar-row">
      <span>${{name}}</span>
      <div class="m-track"><div class="m-fill" style="width:${{Math.round(Math.max(0, Math.min(1, Number(val))) * 100)}}%"></div></div>
      <span style="width:45px;text-align:right">${{fmt(val)}}</span>
    </div>`).join("");

  const boxesHtml = (item.obj_boxes || []).map(([x1, y1, x2, y2, conf]) => `
    <div class="bbox-rect" style="left:${{(x1 * 100).toFixed(1)}}%;top:${{(y1 * 100).toFixed(1)}}%;width:${{((x2 - x1) * 100).toFixed(1)}}%;height:${{((y2 - y1) * 100).toFixed(1)}}%">
      <span class="bbox-lbl">${{Math.round(conf * 100)}}%</span>
    </div>`).join("");

  const imgBlock = item.thumb
    ? `<div class="modal-img-wrap"><img src="${{item.thumb}}" />${{boxesHtml ? `<div class="bbox-overlay">${{boxesHtml}}</div>` : ""}}</div>`
    : "";

  document.getElementById("modalContent").innerHTML = `
    <h3 style="margin-top:0">${{item.filename}}</h3>
    <div class="modal-top">
      ${{imgBlock}}
      <div style="flex:1;min-width:240px">
        <div style="margin-bottom:8px">
          <strong>Decision:</strong> <span class="c-${{item.decision}}">${{item.decision.toUpperCase()}}</span>
          &nbsp;|&nbsp; <strong>Quality:</strong> ${{item.quality_score}} / 100
        </div>
        <div style="font-size:12px;color:var(--muted);margin-bottom:10px">
          ${{item.width}}×${{item.height}} ${{item.format}} · ${{item.file_kb}} KB
          ${{item.source ? ` · Source: ${{item.source}}` : ""}}
          ${{item.dup_of ? `<br/>Duplicate of: ${{item.dup_of}} (sim=${{fmt(item.dup_sim)}})` : ""}}
          ${{item.url ? `<br/><a href="${{item.url}}" target="_blank" style="color:var(--accent)">Source URL</a>` : ""}}
        </div>
        ${{bars}}
      </div>
    </div>`;
  document.getElementById("detailModal").showModal();
}}

init();
</script>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_doc, encoding="utf-8")
    return output_path
