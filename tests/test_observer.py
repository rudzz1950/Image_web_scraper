"""End-to-end tests for the Continuous-Learning Quality Observer."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import AsyncIterator

import httpx
import numpy as np
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import evaluate
import observer as observer_cli
import providers
import scraper
from curator.observer import QualityObserver, load_scraping_policy


def _make_record(
    idx: int,
    *,
    good: bool,
    domain: str = "goodhost.org",
    source: str = "openverse",
) -> dict:
    if good:
        return {
            "filename": f"img_{idx:03d}.jpg",
            "path": f"/tmp/img_{idx:03d}.jpg",
            "valid": True,
            "query": "auto rickshaw",
            "source": source,
            "url": f"https://{domain}/img_{idx:03d}.jpg",
            "dhash": f"{idx:016x}",
            "file_bytes": 120_000,
            "resolution_score": 0.95,
            "aspect_ratio_score": 0.85,
            "sharpness_score": 0.82,
            "exposure_score": 0.88,
            "information_score": 0.90,
            "technical_score": 0.88,
            "relevance_score": 0.86,
            "aesthetic_score": 0.80,
            "junk_score": 0.12,
            "knn_similarity": 0.78,
            "uniqueness_score": 0.45,
            "quality_score": 84.0,
            "rule_decision": "keep",
            "decision": "keep",
            "reasons": [],
        }
    return {
        "filename": f"img_{idx:03d}.jpg",
        "path": f"/tmp/img_{idx:03d}.jpg",
        "valid": True,
        "query": "auto rickshaw",
        "source": source,
        "url": f"https://{domain}/img_{idx:03d}.jpg",
        "dhash": f"{idx:016x}",
        "file_bytes": 15_000,
        "resolution_score": 0.40,
        "aspect_ratio_score": 0.35,
        "sharpness_score": 0.15,
        "exposure_score": 0.45,
        "information_score": 0.40,
        "technical_score": 0.34,
        "relevance_score": 0.25,
        "aesthetic_score": 0.30,
        "junk_score": 0.78,
        "knn_similarity": 0.40,
        "uniqueness_score": 0.50,
        "quality_score": 31.0,
        "rule_decision": "reject",
        "decision": "reject",
        "reasons": ["blurry", "junk_content"],
    }


def test_observer_learns_promotes_and_predicts(tmp_path: Path):
    obs = QualityObserver(tmp_path / "obs_state")

    rng = np.random.default_rng(123)
    records = []
    embs = []
    for i in range(24):
        is_good = i < 12
        dom = "cleanphotos.org" if is_good else "spamstock.biz"
        src = "openverse" if is_good else "bing"
        records.append(_make_record(i, good=is_good, domain=dom, source=src))
        # Separable synthetic SigLIP-like embeddings
        e = np.zeros(32, dtype=np.float32)
        e[0 if is_good else 1] = 1.0
        e += 0.1 * rng.standard_normal(32).astype(np.float32)
        e /= np.linalg.norm(e)
        embs.append(e)
    E = np.vstack(embs)

    summary = {
        "input_dir": str(tmp_path),
        "query": "auto rickshaw",
        "semantic_model": "fake-siglip",
        "total": 24,
        "keep": 12,
        "review": 0,
        "reject": 12,
        "near_duplicates": 0,
        "avg_quality_score": 57.5,
    }
    run_id, alerts = obs.record_run(records, summary, embeddings=E, valid_indices=list(range(24)))
    assert run_id == 1
    assert alerts == []

    # Before feedback, training should NOT promote.
    res_empty = obs.train()
    assert not res_empty.promoted
    assert obs.active_model_version == 0

    # Ingest feedback.json (from report.html)
    fb_file = tmp_path / "feedback.json"
    labels = {f"img_{i:03d}.jpg": ("keep" if i < 12 else "reject") for i in range(24)}
    fb_file.write_text(json.dumps({"labels": labels}), encoding="utf-8")
    updated = obs.ingest_feedback_file(fb_file)
    assert updated == 24

    # Train -> should pass CV quality gate and promote model v1!
    res = obs.train()
    assert res.promoted
    assert res.model_version >= 1
    assert res.cv_auc is not None and res.cv_auc >= 0.95

    # Reload observer from disk to verify persistence and online prediction.
    obs2 = QualityObserver(tmp_path / "obs_state")
    assert obs2.active_model_version == res.model_version
    preds = obs2.predict_batch(records, embeddings=E, valid_indices=list(range(24)))
    assert preds[0] is not None and preds[0].learned_keep_prob > 0.75
    assert preds[20] is not None and preds[20].learned_keep_prob < 0.25

    # Verify learned policy blocks chronic low-quality host & ranks openverse above bing.
    blocked, preferred = load_scraping_policy(obs2.policy_path)
    assert "spamstock.biz" in blocked
    assert "cleanphotos.org" not in blocked
    assert preferred[0] == "openverse"


def test_observer_folder_diff_and_drift_alerts(tmp_path: Path):
    obs = QualityObserver(tmp_path / "obs_state")

    # Simulate 2 healthy baseline runs so drift detection has history.
    for r_i in range(2):
        recs = [_make_record(r_i * 10 + j, good=True) for j in range(10)]
        obs.record_run(
            recs,
            {
                "input_dir": str(tmp_path),
                "query": "auto rickshaw",
                "semantic_model": "fake",
                "total": 10,
                "keep": 9,
                "review": 1,
                "reject": 0,
                "near_duplicates": 0,
                "avg_quality_score": 84.0,
            },
        )

    # Now record a degraded 3rd run -> should fire drift alerts!
    bad_recs = [_make_record(100 + j, good=(j < 2)) for j in range(10)]
    _, alerts = obs.record_run(
        bad_recs,
        {
            "input_dir": str(tmp_path),
            "query": "auto rickshaw",
            "semantic_model": "fake",
            "total": 10,
            "keep": 2,
            "review": 0,
            "reject": 8,
            "near_duplicates": 5,
            "avg_quality_score": 41.0,
        },
    )
    alert_metrics = {a.metric for a in alerts}
    assert "keep_rate" in alert_metrics
    assert "duplicate_rate" in alert_metrics
    assert "avg_quality" in alert_metrics

    # Test implicit folder-diff observation:
    eval_dir = tmp_path / "eval_out"
    curated_dir = tmp_path / "curated"
    eval_dir.mkdir()
    (curated_dir / "keep").mkdir(parents=True)
    (curated_dir / "reject").mkdir(parents=True)

    # eval_manifest had img_100 (keep), img_101 (keep), img_102 (reject)
    manifest_lines = [json.dumps(r) for r in bad_recs[:3]]
    (eval_dir / "eval_manifest.jsonl").write_text("\n".join(manifest_lines), encoding="utf-8")

    # User keeps img_100, DELETES img_101 from keep/, and RESCUES img_102 into keep/!
    (curated_dir / "keep" / "img_100.jpg").write_bytes(b"ok")
    (curated_dir / "keep" / "img_102.jpg").write_bytes(b"rescued")

    counts = obs.observe_folder_diff(eval_dir, curated_dir)
    assert counts["confirmed_keep"] == 1
    assert counts["deleted_from_keep"] == 1
    assert counts["rescued_to_keep"] == 1
    assert counts["updated_rows"] == 3


def test_scraper_respects_learned_policy_blocklist(tmp_path: Path, monkeypatch):
    policy_path = tmp_path / "learned_policy.json"
    policy_path.write_text(
        json.dumps(
            {
                "blocked_domains": ["junkhost.example"],
                "preferred_providers": ["openverse", "bing"],
            }
        ),
        encoding="utf-8",
    )

    import io

    buf = io.BytesIO()
    Image.new("RGB", (200, 200), (10, 150, 80)).save(buf, format="PNG")
    valid_png = buf.getvalue()

    fetched_urls: list[str] = []

    class FakeProvider(providers.ImageProvider):
        name = "fake"

        async def search(
            self,
            client: httpx.AsyncClient,
            query: str,
            *,
            safe_search: str = "moderate",
            max_pages: int = 30,
        ) -> AsyncIterator[providers.ImageCandidate]:
            del client, query, safe_search, max_pages
            yield providers.ImageCandidate(url="https://www.junkhost.example/bad.png", source="fake")
            yield providers.ImageCandidate(url="https://goodhost.example/ok.png", source="fake")

    async def fake_fetch(client, url, *, max_bytes, retries, referer=""):
        del client, max_bytes, retries, referer
        fetched_urls.append(url)
        return valid_png

    monkeypatch.setattr(scraper, "get_providers", lambda source: [FakeProvider()])
    monkeypatch.setattr(scraper, "fetch_image_bytes", fake_fetch)

    cfg = scraper.ScrapeConfig(
        query="leaf",
        count=1,
        directory=tmp_path / "out",
        concurrency=1,
        policy_path=policy_path,
    )
    stats = asyncio.run(scraper.scrape_images_async(cfg))
    assert stats.saved == 1
    assert stats.blocked_by_policy == 1
    assert (tmp_path / "out" / "scrape_stats.json").exists()
    assert fetched_urls == ["https://goodhost.example/ok.png"]


def test_observer_cli_status(tmp_path: Path, capsys):
    rc = observer_cli.main(["--state-dir", str(tmp_path / "st"), "status", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["runs_observed"] == 0
    assert out["active_model"]["version"] == 0


def test_efficiency_metrics_early_exit_and_dashboard(tmp_path: Path, capsys):
    state_dir = tmp_path / "obs_eff"
    obs = QualityObserver(state_dir)

    # Record 2 runs with telemetry + human feedback so metrics & dashboard have rich data.
    recs1 = [_make_record(i, good=(i < 7), domain="clean.org" if i < 7 else "junk.biz") for i in range(10)]
    obs.record_run(
        recs1,
        {
            "input_dir": str(tmp_path / "run1"),
            "query": "auto rickshaw",
            "semantic_model": "siglip",
            "total": 10,
            "keep": 7,
            "review": 0,
            "reject": 3,
            "near_duplicates": 1,
            "avg_quality_score": 76.0,
            "telemetry": {
                "scrape_candidates": 20,
                "scrape_blocked_policy": 3,
                "scrape_time_s": 4.2,
                "stage1_tech_s": 0.15,
                "stage2_semantic_s": 1.6,
                "stage3_dedupe_s": 0.05,
                "stage4_observer_s": 0.02,
                "stage5_report_s": 0.18,
                "total_eval_s": 2.0,
                "early_exit_skipped": 2,
                "peak_vram_mb": 912.5,
            },
        },
    )

    # Human disagrees with 1 rule keep (img_006) -> measurable override rate & precision@keep
    labels = {f"img_{i:03d}.jpg": (1 if i < 6 else 0) for i in range(10)}
    obs.ingest_feedback_map(labels, label_source="report_ui")

    m = obs.compute_efficiency_metrics()
    assert m["runs_count"] == 1
    assert m["acquisition"]["total_candidates"] == 20
    assert m["acquisition"]["policy_blocked_urls"] == 3
    assert m["acquisition"]["effective_yield"] == 0.35
    assert m["compute"]["early_exit_skipped"] == 2
    assert m["compute"]["peak_vram_mb"] == 912.5
    assert m["compute"]["sec_per_clean_img"] == round((4.2 + 2.0) / 7, 3)
    assert m["quality_learning"]["v0_rule_baseline"]["labeled"] == 10
    assert m["quality_learning"]["v0_rule_baseline"]["override_rate"] == 0.1

    # Verify CLI metrics & dashboard commands
    assert observer_cli.main(["--state-dir", str(state_dir), "metrics"]) == 0
    metrics_out = capsys.readouterr().out
    assert "Efficiency Scorecard" in metrics_out
    assert "912MB" in metrics_out or "913MB" in metrics_out

    dash_path = tmp_path / "custom_dash.html"
    assert observer_cli.main(["--state-dir", str(state_dir), "dashboard", "-o", str(dash_path)]) == 0
    assert dash_path.exists()
    html_text = dash_path.read_text(encoding="utf-8")
    assert "Quality Control Efficiency" in html_text
    assert "912.5" in html_text

