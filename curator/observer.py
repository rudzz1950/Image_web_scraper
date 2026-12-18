"""Continuous-Learning Quality Observer (memory, active learning, calibration & drift).

Closes the loop across scraper.py -> evaluate.py -> human review -> next run:
1. Persists run telemetry, per-image quality features, SigLIP embeddings, and
   source/domain reputation in a local SQLite database + NumPy embedding archive.
2. Learns from explicit feedback (report.html export) OR implicit folder diffs
   (files you kept vs deleted in an exported directory).
3. Trains a cross-validated hybrid quality model (technical/semantic metrics +
   PCA-compressed SigLIP linear probe) and only promotes a new version when CV
   metrics clear quality gates (preventing regressions).
4. Surfaces active-learning uncertainty scores so human review focuses on the
   most informative borderline images, detects dataset quality drift across runs,
   and exports a learned scraping policy (domain blocklist + provider priority).
"""

from __future__ import annotations

import json
import logging
import pickle
import re
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import urlparse

import numpy as np

logger = logging.getLogger("image_curator.observer")

DEFAULT_OBSERVER_DIR = Path(".observer_state")

FEATURE_KEYS: tuple[str, ...] = (
    "resolution_score",
    "aspect_ratio_score",
    "sharpness_score",
    "exposure_score",
    "information_score",
    "technical_score",
    "relevance_score",
    "aesthetic_score",
    "junk_score",
    "knn_similarity",
    "uniqueness_score",
)


@dataclass
class ObserverPrediction:
    """Learned quality prediction and active-learning signal for one image."""

    learned_keep_prob: float
    uncertainty_score: float
    model_version: int
    domain_reputation: float | None = None
    disagrees_with_rules: bool = False
    model_scope: str = "global"


@dataclass
class TrainingResult:
    """Outcome of a gated continuous-learning training cycle."""

    promoted: bool
    reason: str
    model_version: int
    total_labels: int
    positive_labels: int
    negative_labels: int
    cv_auc: float | None = None
    cv_f1: float | None = None
    cv_precision_at_keep: float | None = None
    recommended_keep_threshold: float | None = None
    feature_weights: dict[str, float] = field(default_factory=dict)


@dataclass
class DriftAlert:
    """Structured alert when a run drifts significantly from historical baseline."""

    metric: str
    current: float
    baseline: float
    delta: float
    severity: str  # info | warning
    message: str


def _compute_psi(
    expected: Sequence[float],
    actual: Sequence[float],
    *,
    value_range: tuple[float, float] = (0.0, 100.0),
    n_bins: int = 10,
) -> float:
    """Compute Population Stability Index (PSI) between baseline (*expected*) and current (*actual*)."""
    eps = 1e-4
    exp_hist, _ = np.histogram(expected, bins=n_bins, range=value_range)
    act_hist, _ = np.histogram(actual, bins=n_bins, range=value_range)
    exp_pct = np.clip(exp_hist / max(1, exp_hist.sum()), eps, 1.0)
    act_pct = np.clip(act_hist / max(1, act_hist.sum()), eps, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def _extract_domain(url: str) -> str:
    if not url:
        return ""
    try:
        host = (urlparse(url).hostname or "").lower()
    except ValueError:
        return ""
    return host.removeprefix("www.")


def _extract_feature_vector(record: dict[str, Any]) -> np.ndarray:
    """Extract a fixed-order float32 feature vector with sensible defaults for missing values."""
    defaults = {
        "resolution_score": 0.5,
        "aspect_ratio_score": 0.7,
        "sharpness_score": 0.5,
        "exposure_score": 0.5,
        "information_score": 0.5,
        "technical_score": 0.5,
        "relevance_score": 0.5,
        "aesthetic_score": 0.5,
        "junk_score": 0.2,
        "knn_similarity": 0.65,
        "uniqueness_score": 0.5,
    }
    vals: list[float] = []
    for key in FEATURE_KEYS:
        raw = record.get(key)
        if raw is None or (isinstance(raw, float) and np.isnan(raw)):
            vals.append(defaults[key])
        else:
            vals.append(float(raw))
    # Add issue-count signals as extra scalar features
    reasons = set(record.get("reasons") or [])
    vals.append(1.0 if "near_duplicate" in reasons else 0.0)
    vals.append(1.0 if "semantic_outlier" in reasons else 0.0)
    vals.append(float(len(reasons)))
    return np.asarray(vals, dtype=np.float32)


EXTENDED_FEATURE_NAMES: tuple[str, ...] = (
    *FEATURE_KEYS,
    "flag_near_duplicate",
    "flag_semantic_outlier",
    "issue_count",
)


class QualityObserver:
    """Persistent continuous-learning observer for image dataset quality control."""

    def __init__(self, state_dir: Path | str = DEFAULT_OBSERVER_DIR) -> None:
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.state_dir / "observer.db"
        self.model_path = self.state_dir / "learned_model.pkl"
        self.query_models_dir = self.state_dir / "models"
        self.policy_path = self.state_dir / "learned_policy.json"
        self._init_db()
        self._model_bundle: dict[str, Any] | None = self._load_model_bundle(self.model_path)
        self._query_models: dict[str, dict[str, Any]] = self._load_query_models()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    input_dir TEXT NOT NULL,
                    query TEXT NOT NULL,
                    semantic_model TEXT,
                    total INTEGER NOT NULL,
                    keep_count INTEGER NOT NULL,
                    review_count INTEGER NOT NULL,
                    reject_count INTEGER NOT NULL,
                    near_duplicates INTEGER NOT NULL,
                    avg_quality REAL NOT NULL,
                    avg_relevance REAL,
                    avg_sharpness REAL,
                    model_version INTEGER NOT NULL DEFAULT 0,
                    scrape_candidates INTEGER NOT NULL DEFAULT 0,
                    scrape_blocked_policy INTEGER NOT NULL DEFAULT 0,
                    scrape_time_s REAL NOT NULL DEFAULT 0.0,
                    stage1_tech_s REAL NOT NULL DEFAULT 0.0,
                    stage2_semantic_s REAL NOT NULL DEFAULT 0.0,
                    stage3_dedupe_s REAL NOT NULL DEFAULT 0.0,
                    stage4_observer_s REAL NOT NULL DEFAULT 0.0,
                    stage5_report_s REAL NOT NULL DEFAULT 0.0,
                    total_eval_s REAL NOT NULL DEFAULT 0.0,
                    early_exit_skipped INTEGER NOT NULL DEFAULT 0,
                    peak_vram_mb REAL NOT NULL DEFAULT 0.0
                );

                CREATE TABLE IF NOT EXISTS samples (
                    sample_key TEXT PRIMARY KEY,
                    run_id INTEGER NOT NULL,
                    filename TEXT NOT NULL,
                    path TEXT NOT NULL,
                    query TEXT NOT NULL,
                    source TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    rule_decision TEXT NOT NULL,
                    final_decision TEXT NOT NULL,
                    quality_score REAL NOT NULL,
                    features_json TEXT NOT NULL,
                    reasons_json TEXT NOT NULL,
                    embedding BLOB,
                    human_label INTEGER,          -- 1 = keep, 0 = reject, NULL = unlabeled
                    label_source TEXT,            -- report_ui | folder_diff | cli
                    labeled_at TEXT,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES runs(run_id)
                );

                CREATE TABLE IF NOT EXISTS model_history (
                    version INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    promoted INTEGER NOT NULL,
                    total_labels INTEGER NOT NULL,
                    pos_labels INTEGER NOT NULL,
                    neg_labels INTEGER NOT NULL,
                    cv_auc REAL,
                    cv_f1 REAL,
                    cv_precision REAL,
                    recommended_threshold REAL,
                    notes TEXT NOT NULL
                );
                """
            )
            # Auto-migrate existing observer.db tables with new telemetry columns.
            existing_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(runs)").fetchall()
            }
            migrations = {
                "scrape_candidates": "INTEGER NOT NULL DEFAULT 0",
                "scrape_blocked_policy": "INTEGER NOT NULL DEFAULT 0",
                "scrape_time_s": "REAL NOT NULL DEFAULT 0.0",
                "stage1_tech_s": "REAL NOT NULL DEFAULT 0.0",
                "stage2_semantic_s": "REAL NOT NULL DEFAULT 0.0",
                "stage3_dedupe_s": "REAL NOT NULL DEFAULT 0.0",
                "stage4_observer_s": "REAL NOT NULL DEFAULT 0.0",
                "stage5_report_s": "REAL NOT NULL DEFAULT 0.0",
                "total_eval_s": "REAL NOT NULL DEFAULT 0.0",
                "early_exit_skipped": "INTEGER NOT NULL DEFAULT 0",
                "peak_vram_mb": "REAL NOT NULL DEFAULT 0.0",
            }
            for col_name, col_def in migrations.items():
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE runs ADD COLUMN {col_name} {col_def}")

    def _load_model_bundle(self, path: Path | None = None) -> dict[str, Any] | None:
        target = path or self.model_path
        if not target.exists():
            return None
        try:
            with target.open("rb") as fh:
                return pickle.load(fh)
        except Exception as exc:
            logger.warning("Could not load learned observer model %s: %s", target, exc)
            return None

    def _load_query_models(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        if not self.query_models_dir.is_dir():
            return out
        for p in sorted(self.query_models_dir.glob("*.pkl")):
            bundle = self._load_model_bundle(p)
            if bundle and (q := bundle.get("query")):
                out[str(q).strip().lower()] = bundle
        return out

    @staticmethod
    def _query_slug(query: str) -> str:
        cleaned = re.sub(r"[^a-z0-9]+", "_", query.strip().lower()).strip("_")
        return cleaned[:48] or "query"

    def _resolve_model_for_query(self, query: str) -> tuple[dict[str, Any] | None, str]:
        norm = query.strip().lower()
        if norm and norm in self._query_models:
            return self._query_models[norm], f"query:{norm}"
        return self._model_bundle, "global"

    @property
    def active_model_version(self) -> int:
        if not self._model_bundle:
            return 0
        return int(self._model_bundle.get("version", 0))

    @property
    def recommended_keep_threshold(self) -> float | None:
        if not self._model_bundle:
            return None
        val = self._model_bundle.get("recommended_keep_threshold")
        return float(val) if val is not None else None

    # ------------------------------------------------------------------
    # 1. Domain & Provider Reputation
    # ------------------------------------------------------------------
    def get_domain_reputations(self, min_samples: int = 3) -> dict[str, dict[str, Any]]:
        """Compute historical keep-rate per host domain (human labels weighted 2x)."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT domain, final_decision, human_label
                FROM samples
                WHERE domain != ''
                """
            ).fetchall()

        stats: dict[str, list[float]] = {}  # domain -> [weighted_keep, weighted_total, raw_count]
        for row in rows:
            dom = str(row["domain"])
            cur = stats.setdefault(dom, [0.0, 0.0, 0.0])
            cur[2] += 1.0
            if row["human_label"] is not None:
                cur[0] += 2.0 if int(row["human_label"]) == 1 else 0.0
                cur[1] += 2.0
            else:
                cur[0] += 1.0 if row["final_decision"] == "keep" else 0.0
                cur[1] += 1.0

        out: dict[str, dict[str, Any]] = {}
        for dom, (wk, wt, raw_n) in stats.items():
            if raw_n < min_samples or wt <= 0:
                continue
            # Bayesian smoothing with weak prior (alpha=1.5, beta=1.5 -> 0.50)
            rate = (wk + 1.5) / (wt + 3.0)
            out[dom] = {"keep_rate": round(rate, 4), "samples": int(raw_n)}
        return out

    def get_provider_reputations(self, min_samples: int = 3) -> dict[str, dict[str, Any]]:
        """Compute historical keep-rate per search provider (bing, openverse, wikimedia)."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT source, final_decision, human_label, quality_score
                FROM samples
                WHERE source != ''
                """
            ).fetchall()

        acc: dict[str, list[float]] = {}  # source -> [wk, wt, q_sum, raw_n]
        for row in rows:
            src = str(row["source"])
            cur = acc.setdefault(src, [0.0, 0.0, 0.0, 0.0])
            cur[2] += float(row["quality_score"])
            cur[3] += 1.0
            if row["human_label"] is not None:
                cur[0] += 2.0 if int(row["human_label"]) == 1 else 0.0
                cur[1] += 2.0
            else:
                cur[0] += 1.0 if row["final_decision"] == "keep" else 0.0
                cur[1] += 1.0

        out: dict[str, dict[str, Any]] = {}
        for src, (wk, wt, q_sum, raw_n) in acc.items():
            if raw_n < min_samples or wt <= 0:
                continue
            rate = (wk + 1.5) / (wt + 3.0)
            out[src] = {
                "keep_rate": round(rate, 4),
                "avg_quality": round(q_sum / raw_n, 2),
                "samples": int(raw_n),
            }
        return out

    # ------------------------------------------------------------------
    # 2. Online Prediction & Active-Learning Uncertainty Scoring
    # ------------------------------------------------------------------
    def predict_batch(
        self,
        records: Sequence[dict[str, Any]],
        embeddings: np.ndarray | None = None,
        valid_indices: Sequence[int] | None = None,
    ) -> list[ObserverPrediction | None]:
        """Score records using per-query adapters when available, falling back to global model."""
        n = len(records)
        if n == 0 or (not self._model_bundle and not self._query_models):
            return [None] * n

        emb_by_orig: dict[int, np.ndarray] = {}
        if embeddings is not None and valid_indices is not None:
            for pos, orig_idx in enumerate(valid_indices):
                emb_by_orig[orig_idx] = embeddings[pos]

        domain_reps = self.get_domain_reputations(min_samples=3)
        preds: list[ObserverPrediction | None] = [None] * n

        # Group valid indices by resolved model scope (query-specific adapter or global)
        grouped: dict[str, tuple[dict[str, Any], list[int]]] = {}
        for idx, rec in enumerate(records):
            if not rec.get("valid", True):
                continue
            bundle, scope = self._resolve_model_for_query(str(rec.get("query") or ""))
            if bundle is None:
                continue
            if scope not in grouped:
                grouped[scope] = (bundle, [])
            grouped[scope][1].append(idx)

        for scope, (bundle, indices) in grouped.items():
            clf = bundle["classifier"]
            scaler = bundle["scaler"]
            emb_pca = bundle.get("emb_pca")
            emb_dim = int(bundle.get("emb_dim", 0))
            version = int(bundle["version"])
            keep_thresh = float(bundle.get("recommended_keep_threshold", 0.5))

            feat_rows: list[np.ndarray] = []
            for idx in indices:
                base_feat = _extract_feature_vector(records[idx])
                if emb_pca is not None and emb_dim > 0:
                    emb = emb_by_orig.get(idx)
                    if emb is not None and len(emb) == emb_dim:
                        reduced = emb_pca.transform(emb.reshape(1, -1))[0].astype(np.float32)
                    else:
                        reduced = np.zeros(emb_pca.n_components_, dtype=np.float32)
                    full_feat = np.concatenate([base_feat, reduced])
                else:
                    full_feat = base_feat
                feat_rows.append(full_feat)

            X = np.vstack(feat_rows)
            X_scaled = scaler.transform(X)
            probs = clf.predict_proba(X_scaled)[:, 1]

            for pos, idx in enumerate(indices):
                p = float(probs[pos])
                dist_from_boundary = abs(p - keep_thresh) / max(keep_thresh, 1.0 - keep_thresh, 0.01)
                uncertainty = max(0.0, min(1.0, 1.0 - dist_from_boundary))

                rule_dec = str(records[idx].get("decision", "review"))
                model_wants_keep = p >= keep_thresh
                disagrees = (rule_dec == "keep" and not model_wants_keep) or (
                    rule_dec == "reject"
                    and model_wants_keep
                    and "corrupt" not in (records[idx].get("reasons") or [])
                )

                dom = _extract_domain(str(records[idx].get("url") or ""))
                dom_rep = domain_reps[dom]["keep_rate"] if dom in domain_reps else None

                preds[idx] = ObserverPrediction(
                    learned_keep_prob=round(p, 4),
                    uncertainty_score=round(uncertainty, 4),
                    model_version=version,
                    domain_reputation=dom_rep,
                    disagrees_with_rules=disagrees,
                    model_scope=scope,
                )

        return preds

    # ------------------------------------------------------------------
    # 3. Record Run + Drift Detection + Policy Export
    # ------------------------------------------------------------------
    def record_run(
        self,
        records: Sequence[dict[str, Any]],
        summary: dict[str, Any],
        embeddings: np.ndarray | None = None,
        valid_indices: Sequence[int] | None = None,
    ) -> tuple[int, list[DriftAlert]]:
        """Persist an evaluation run into observer.db and compute drift alerts."""
        now = datetime.now(timezone.utc).isoformat()
        rels = [float(r["relevance_score"]) for r in records if r.get("relevance_score") is not None]
        sharps = [float(r["sharpness_score"]) for r in records if r.get("valid", True)]
        avg_rel = float(np.mean(rels)) if rels else None
        avg_sharp = float(np.mean(sharps)) if sharps else None

        # Check drift against prior runs BEFORE inserting current run.
        cur_quality_scores = [float(r["quality_score"]) for r in records if r.get("valid", True)]
        alerts = self._detect_drift(
            query=str(summary.get("query", "")),
            total=int(summary.get("total", 0)),
            keep_count=int(summary.get("keep", 0)),
            near_dups=int(summary.get("near_duplicates", 0)),
            avg_quality=float(summary.get("avg_quality_score", 0.0)),
            avg_rel=avg_rel,
            cur_quality_scores=cur_quality_scores,
            cur_relevance_scores=rels,
            cur_embeddings=embeddings,
        )

        emb_by_orig: dict[int, bytes] = {}
        if embeddings is not None and valid_indices is not None:
            for pos, orig_idx in enumerate(valid_indices):
                emb_by_orig[orig_idx] = np.asarray(embeddings[pos], dtype=np.float16).tobytes()

        tel = summary.get("telemetry") or {}
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO runs (
                    created_at, input_dir, query, semantic_model,
                    total, keep_count, review_count, reject_count,
                    near_duplicates, avg_quality, avg_relevance, avg_sharpness,
                    model_version,
                    scrape_candidates, scrape_blocked_policy, scrape_time_s,
                    stage1_tech_s, stage2_semantic_s, stage3_dedupe_s,
                    stage4_observer_s, stage5_report_s, total_eval_s,
                    early_exit_skipped, peak_vram_mb
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    str(summary.get("input_dir", "")),
                    str(summary.get("query", "")),
                    summary.get("semantic_model"),
                    int(summary.get("total", 0)),
                    int(summary.get("keep", 0)),
                    int(summary.get("review", 0)),
                    int(summary.get("reject", 0)),
                    int(summary.get("near_duplicates", 0)),
                    float(summary.get("avg_quality_score", 0.0)),
                    avg_rel,
                    avg_sharp,
                    self.active_model_version,
                    int(tel.get("scrape_candidates") or 0),
                    int(tel.get("scrape_blocked_policy") or 0),
                    float(tel.get("scrape_time_s") or 0.0),
                    float(tel.get("stage1_tech_s") or 0.0),
                    float(tel.get("stage2_semantic_s") or 0.0),
                    float(tel.get("stage3_dedupe_s") or 0.0),
                    float(tel.get("stage4_observer_s") or 0.0),
                    float(tel.get("stage5_report_s") or 0.0),
                    float(tel.get("total_eval_s") or 0.0),
                    int(tel.get("early_exit_skipped") or 0),
                    float(tel.get("peak_vram_mb") or 0.0),
                ),
            )
            run_id = int(cur.lastrowid)

            for idx, rec in enumerate(records):
                sample_key = self._sample_key(rec)
                feat_vec = _extract_feature_vector(rec).tolist()
                dom = _extract_domain(str(rec.get("url") or ""))
                emb_blob = emb_by_orig.get(idx)
                conn.execute(
                    """
                    INSERT INTO samples (
                        sample_key, run_id, filename, path, query, source, domain,
                        rule_decision, final_decision, quality_score,
                        features_json, reasons_json, embedding, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(sample_key) DO UPDATE SET
                        run_id = excluded.run_id,
                        path = excluded.path,
                        rule_decision = excluded.rule_decision,
                        final_decision = excluded.final_decision,
                        quality_score = excluded.quality_score,
                        features_json = excluded.features_json,
                        reasons_json = excluded.reasons_json,
                        embedding = COALESCE(excluded.embedding, samples.embedding),
                        updated_at = excluded.updated_at
                    """,
                    (
                        sample_key,
                        run_id,
                        str(rec.get("filename", "")),
                        str(rec.get("path", "")),
                        str(rec.get("query", "")),
                        str(rec.get("source", "")),
                        dom,
                        str(rec.get("rule_decision", rec.get("decision", "review"))),
                        str(rec.get("decision", "review")),
                        float(rec.get("quality_score", 0.0)),
                        json.dumps(feat_vec),
                        json.dumps(rec.get("reasons") or []),
                        emb_blob,
                        now,
                    ),
                )

        self.export_learned_policy()
        return run_id, alerts

    def _sample_key(self, rec: dict[str, Any]) -> str:
        # Prefer stable content hash if present, else filename + size.
        if dhash := rec.get("dhash"):
            return f"{rec.get('filename', '')}::{dhash}"
        return f"{rec.get('filename', '')}::{rec.get('file_bytes', 0)}"

    def _detect_drift(
        self,
        *,
        query: str,
        total: int,
        keep_count: int,
        near_dups: int,
        avg_quality: float,
        avg_rel: float | None,
        cur_quality_scores: Sequence[float] = (),
        cur_relevance_scores: Sequence[float] = (),
        cur_embeddings: np.ndarray | None = None,
    ) -> list[DriftAlert]:
        """Multi-layer drift detection:
        1. Query-scoped (fallback global) scalar shifts (keep_rate, duplicate_rate, avg_quality, avg_relevance).
        2. Score distribution drift via Population Stability Index (PSI) + scipy 2-sample KS test.
        3. Visual/covariate drift via SigLIP embedding centroid cosine shift (same-query runs).
        4. Concept drift via rolling human override-rate spike.
        """
        alerts: list[DriftAlert] = []
        if total < 5:
            return alerts

        clean_query = query.strip().lower()
        using_query_scope = False

        with self._connect() as conn:
            rows = []
            if clean_query:
                rows = conn.execute(
                    """
                    SELECT run_id, total, keep_count, near_duplicates, avg_quality, avg_relevance
                    FROM runs
                    WHERE total >= 5 AND LOWER(query) = ?
                    ORDER BY run_id DESC
                    LIMIT 20
                    """,
                    (clean_query,),
                ).fetchall()
                if len(rows) >= 2:
                    using_query_scope = True

            if not using_query_scope:
                rows = conn.execute(
                    """
                    SELECT run_id, total, keep_count, near_duplicates, avg_quality, avg_relevance
                    FROM runs
                    WHERE total >= 5
                    ORDER BY run_id DESC
                    LIMIT 20
                    """
                ).fetchall()

            baseline_run_ids = [int(r["run_id"]) for r in rows]
            scope_label = f"query '{query}'" if using_query_scope else "global"

            # ----------------------------------------------------------
            # Layer 1: Scalar run-level drift
            # ----------------------------------------------------------
            if len(rows) >= 2:
                hist_keep = [r["keep_count"] / max(1, r["total"]) for r in rows]
                hist_dup = [r["near_duplicates"] / max(1, r["total"]) for r in rows]
                hist_q = [float(r["avg_quality"]) for r in rows]
                hist_rel = [float(r["avg_relevance"]) for r in rows if r["avg_relevance"] is not None]

                cur_keep = keep_count / max(1, total)
                base_keep = float(np.mean(hist_keep))
                if cur_keep < base_keep - 0.18:
                    alerts.append(
                        DriftAlert(
                            metric="keep_rate",
                            current=round(cur_keep, 3),
                            baseline=round(base_keep, 3),
                            delta=round(cur_keep - base_keep, 3),
                            severity="warning",
                            message=(
                                f"[{scope_label}] Keep rate dropped to {cur_keep:.0%} vs baseline {base_keep:.0%}. "
                                "Query or source quality may have degraded."
                            ),
                        )
                    )

                cur_dup = near_dups / max(1, total)
                base_dup = float(np.mean(hist_dup))
                if cur_dup > base_dup + 0.18:
                    alerts.append(
                        DriftAlert(
                            metric="duplicate_rate",
                            current=round(cur_dup, 3),
                            baseline=round(base_dup, 3),
                            delta=round(cur_dup - base_dup, 3),
                            severity="warning",
                            message=(
                                f"[{scope_label}] Near-duplicate rate spiked to {cur_dup:.0%} vs baseline {base_dup:.0%}."
                            ),
                        )
                    )

                base_q = float(np.mean(hist_q))
                if avg_quality < base_q - 10.0:
                    alerts.append(
                        DriftAlert(
                            metric="avg_quality",
                            current=round(avg_quality, 1),
                            baseline=round(base_q, 1),
                            delta=round(avg_quality - base_q, 1),
                            severity="warning",
                            message=(
                                f"[{scope_label}] Average quality fell to {avg_quality:.1f} vs baseline {base_q:.1f}."
                            ),
                        )
                    )

                if avg_rel is not None and len(hist_rel) >= 2:
                    base_rel = float(np.mean(hist_rel))
                    if avg_rel < base_rel - 0.15:
                        alerts.append(
                            DriftAlert(
                                metric="avg_relevance",
                                current=round(avg_rel, 3),
                                baseline=round(base_rel, 3),
                                delta=round(avg_rel - base_rel, 3),
                                severity="warning",
                                message=(
                                    f"[{scope_label}] Mean SigLIP relevance dropped to {avg_rel:.2f} vs baseline {base_rel:.2f}."
                                ),
                            )
                        )

            # ----------------------------------------------------------
            # Layer 2: Distribution Drift (PSI + scipy 2-sample KS test)
            # ----------------------------------------------------------
            if baseline_run_ids and len(cur_quality_scores) >= 8:
                placeholders = ",".join("?" for _ in baseline_run_ids)
                sample_rows = conn.execute(
                    f"""
                    SELECT quality_score, features_json, embedding
                    FROM samples
                    WHERE run_id IN ({placeholders})
                    """,
                    baseline_run_ids,
                ).fetchall()

                base_q_scores = [float(r["quality_score"]) for r in sample_rows]
                if len(base_q_scores) >= 12:
                    psi_q = _compute_psi(base_q_scores, cur_quality_scores, value_range=(0.0, 100.0))
                    ks_stat = 0.0
                    ks_p = 1.0
                    try:
                        from scipy.stats import ks_2samp

                        ks_res = ks_2samp(base_q_scores, cur_quality_scores)
                        ks_stat = float(ks_res.statistic)
                        ks_p = float(ks_res.pvalue)
                    except ImportError:  # pragma: no cover
                        pass

                    if psi_q >= 0.25 or (ks_stat >= 0.30 and ks_p < 0.01):
                        alerts.append(
                            DriftAlert(
                                metric="quality_distribution_shift",
                                current=round(psi_q, 3),
                                baseline=0.25,
                                delta=round(ks_stat, 3),
                                severity="warning",
                                message=(
                                    f"[{scope_label}] Quality score distribution shifted "
                                    f"(PSI={psi_q:.2f}, KS={ks_stat:.2f}, p={ks_p:.3g})."
                                ),
                            )
                        )

                # Relevance distribution shift (index 6 in features_json is relevance_score)
                if len(cur_relevance_scores) >= 8:
                    base_rel_scores: list[float] = []
                    for r in sample_rows:
                        try:
                            feats = json.loads(r["features_json"])
                            if len(feats) > 6:
                                base_rel_scores.append(float(feats[6]))
                        except (ValueError, TypeError):
                            continue
                    if len(base_rel_scores) >= 12:
                        psi_rel = _compute_psi(base_rel_scores, cur_relevance_scores, value_range=(0.0, 1.0))
                        ks_stat_r = 0.0
                        ks_p_r = 1.0
                        try:
                            from scipy.stats import ks_2samp

                            ks_r = ks_2samp(base_rel_scores, cur_relevance_scores)
                            ks_stat_r = float(ks_r.statistic)
                            ks_p_r = float(ks_r.pvalue)
                        except ImportError:  # pragma: no cover
                            pass
                        if psi_rel >= 0.25 or (ks_stat_r >= 0.30 and ks_p_r < 0.01):
                            alerts.append(
                                DriftAlert(
                                    metric="relevance_distribution_shift",
                                    current=round(psi_rel, 3),
                                    baseline=0.25,
                                    delta=round(ks_stat_r, 3),
                                    severity="warning",
                                    message=(
                                        f"[{scope_label}] SigLIP relevance distribution shifted "
                                        f"(PSI={psi_rel:.2f}, KS={ks_stat_r:.2f}, p={ks_p_r:.3g})."
                                    ),
                                )
                            )

                # ----------------------------------------------------------
                # Layer 3: Visual / Embedding Covariate Drift (same-query centroid shift)
                # ----------------------------------------------------------
                if (
                    using_query_scope
                    and cur_embeddings is not None
                    and len(cur_embeddings) >= 5
                ):
                    target_dim = int(cur_embeddings.shape[1])
                    base_embs: list[np.ndarray] = []
                    for r in sample_rows:
                        blob = r["embedding"]
                        if blob is None:
                            continue
                        vec = np.frombuffer(blob, dtype=np.float16).astype(np.float32)
                        if vec.shape[0] == target_dim:
                            base_embs.append(vec)
                    if len(base_embs) >= 8:
                        cur_c = cur_embeddings.mean(axis=0).astype(np.float32)
                        cur_c /= max(float(np.linalg.norm(cur_c)), 1e-8)
                        base_c = np.vstack(base_embs).mean(axis=0).astype(np.float32)
                        base_c /= max(float(np.linalg.norm(base_c)), 1e-8)
                        centroid_dist = float(max(0.0, 1.0 - float(np.dot(cur_c, base_c))))
                        if centroid_dist >= 0.12:
                            alerts.append(
                                DriftAlert(
                                    metric="embedding_centroid_shift",
                                    current=round(centroid_dist, 4),
                                    baseline=0.12,
                                    delta=round(centroid_dist - 0.12, 4),
                                    severity="warning",
                                    message=(
                                        f"[{scope_label}] Visual embedding domain shifted "
                                        f"(SigLIP centroid cosine distance={centroid_dist:.3f} >= 0.12)."
                                    ),
                                )
                            )

            # ----------------------------------------------------------
            # Layer 4: Concept Drift (rising human override rate)
            # ----------------------------------------------------------
            lbl_rows = conn.execute(
                """
                SELECT final_decision, human_label
                FROM samples
                WHERE human_label IS NOT NULL
                ORDER BY COALESCE(labeled_at, updated_at) ASC
                """
            ).fetchall()
            if len(lbl_rows) >= 16:
                split = max(8, int(len(lbl_rows) * 0.70))
                if len(lbl_rows) - split >= 6:
                    early = lbl_rows[:split]
                    recent = lbl_rows[split:]
                    early_ov = sum(
                        1 for r in early if (r["final_decision"] == "keep") != (int(r["human_label"]) == 1)
                    ) / len(early)
                    recent_ov = sum(
                        1 for r in recent if (r["final_decision"] == "keep") != (int(r["human_label"]) == 1)
                    ) / len(recent)
                    if recent_ov >= early_ov + 0.15 and recent_ov >= 0.20:
                        alerts.append(
                            DriftAlert(
                                metric="concept_drift_override",
                                current=round(recent_ov, 3),
                                baseline=round(early_ov, 3),
                                delta=round(recent_ov - early_ov, 3),
                                severity="warning",
                                message=(
                                    f"Concept drift: recent human override rate spiked to {recent_ov:.0%} "
                                    f"vs earlier {early_ov:.0%}. Run 'python observer.py train' to adapt."
                                ),
                            )
                        )

        return alerts

    # ------------------------------------------------------------------
    # 4. Feedback Ingestion (Report UI JSON + Implicit Folder-Diff)
    # ------------------------------------------------------------------
    def ingest_feedback_map(
        self,
        labels_by_filename: dict[str, int],
        *,
        label_source: str = "report_ui",
    ) -> int:
        """Apply human labels ({filename: 1 for keep, 0 for reject}) to stored samples."""
        if not labels_by_filename:
            return 0
        now = datetime.now(timezone.utc).isoformat()
        updated = 0
        with self._connect() as conn:
            for filename, label in labels_by_filename.items():
                label_int = 1 if int(label) else 0
                cur = conn.execute(
                    """
                    UPDATE samples
                    SET human_label = ?, label_source = ?, labeled_at = ?, updated_at = ?
                    WHERE filename = ?
                    """,
                    (label_int, label_source, now, now, filename),
                )
                updated += cur.rowcount
        return updated

    def ingest_feedback_file(self, feedback_path: Path) -> int:
        """Load feedback.json exported from report.html and apply human labels."""
        raw = json.loads(feedback_path.read_text(encoding="utf-8"))
        entries = raw.get("labels", raw) if isinstance(raw, dict) else {}
        mapping: dict[str, int] = {}
        for fname, val in entries.items():
            if isinstance(val, str):
                v = val.strip().lower()
                if v in ("keep", "good", "1", "true"):
                    mapping[fname] = 1
                elif v in ("reject", "bad", "0", "false"):
                    mapping[fname] = 0
            elif isinstance(val, (int, bool)):
                mapping[fname] = 1 if val else 0
        return self.ingest_feedback_map(mapping, label_source="report_ui")

    def observe_folder_diff(
        self,
        eval_dir: Path,
        curated_dir: Path,
        *,
        flat: bool = False,
    ) -> dict[str, int]:
        """Infer human labels by diffing an edited export folder against eval_manifest.jsonl.

        - Files still present in keep/ (or curated_dir if flat=True) -> keep (1)
        - Files that were exported to keep/ but deleted by the user -> reject (0)
        - Files moved/copied from review/ or reject/ into keep/ -> keep (1)
        """
        manifest_path = eval_dir / "eval_manifest.jsonl"
        if not manifest_path.exists():
            raise FileNotFoundError(f"eval_manifest.jsonl not found in {eval_dir}")

        keep_dir = curated_dir if flat else curated_dir / "keep"
        if not keep_dir.is_dir():
            raise FileNotFoundError(f"Expected curated keep directory at {keep_dir}")

        present_in_keep = {p.name for p in keep_dir.iterdir() if p.is_file()}
        reject_dir = None if flat else curated_dir / "reject"
        present_in_reject = (
            {p.name for p in reject_dir.iterdir() if p.is_file()}
            if reject_dir is not None and reject_dir.is_dir()
            else set()
        )

        inferred: dict[str, int] = {}
        counts = {"confirmed_keep": 0, "deleted_from_keep": 0, "rescued_to_keep": 0, "confirmed_reject": 0}

        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            fname = str(rec.get("filename", ""))
            if not fname:
                continue
            orig_dec = str(rec.get("decision", "review"))

            if fname in present_in_keep:
                inferred[fname] = 1
                if orig_dec == "keep":
                    counts["confirmed_keep"] += 1
                else:
                    counts["rescued_to_keep"] += 1
            elif orig_dec == "keep":
                # User deleted a previously kept image -> strong negative signal!
                inferred[fname] = 0
                counts["deleted_from_keep"] += 1
            elif fname in present_in_reject:
                inferred[fname] = 0
                counts["confirmed_reject"] += 1

        updated = self.ingest_feedback_map(inferred, label_source="folder_diff")
        counts["updated_rows"] = updated
        return counts

    # ------------------------------------------------------------------
    # 5. Gated Continuous Learning (Hybrid Features + SigLIP Probe)
    # ------------------------------------------------------------------
    def train(
        self,
        *,
        query: str | None = None,
        min_labels: int = 12,
        min_per_class: int = 4,
        target_precision: float = 0.85,
        force_promote: bool = False,
    ) -> TrainingResult:
        """Retrain the global Observer model or a query-specific adapter (*query*)."""
        from sklearn.decomposition import PCA
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import f1_score, precision_score, roc_auc_score
        from sklearn.model_selection import StratifiedKFold
        from sklearn.preprocessing import StandardScaler

        norm_query = query.strip().lower() if (query and query.strip()) else None
        scope_prefix = f"[query:{norm_query}] " if norm_query else "[global] "
        prev_bundle = self._query_models.get(norm_query) if norm_query else self._model_bundle
        prev_ver = int(prev_bundle.get("version", 0)) if prev_bundle else 0

        with self._connect() as conn:
            if norm_query:
                rows = conn.execute(
                    """
                    SELECT features_json, embedding, human_label
                    FROM samples
                    WHERE human_label IS NOT NULL AND LOWER(query) = ?
                    """,
                    (norm_query,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT features_json, embedding, human_label
                    FROM samples
                    WHERE human_label IS NOT NULL
                    """
                ).fetchall()

        total = len(rows)
        y = np.asarray([int(r["human_label"]) for r in rows], dtype=np.int32)
        pos = int((y == 1).sum())
        neg = int((y == 0).sum())

        if total < min_labels or pos < min_per_class or neg < min_per_class:
            return TrainingResult(
                promoted=False,
                reason=(
                    f"{scope_prefix}Need at least {min_labels} labels ({min_per_class}+ keep and {min_per_class}+ reject); "
                    f"currently have {total} ({pos} keep, {neg} reject)."
                ),
                model_version=prev_ver,
                total_labels=total,
                positive_labels=pos,
                negative_labels=neg,
            )

        X_tab = np.vstack([np.asarray(json.loads(r["features_json"]), dtype=np.float32) for r in rows])

        # Optionally include PCA-compressed SigLIP embeddings if consistently available.
        raw_embs: list[np.ndarray] = []
        all_have_emb = True
        for r in rows:
            blob = r["embedding"]
            if blob is None:
                all_have_emb = False
                break
            raw_embs.append(np.frombuffer(blob, dtype=np.float16).astype(np.float32))

        emb_pca = None
        emb_dim = 0
        if all_have_emb and raw_embs and len({e.shape[0] for e in raw_embs}) == 1:
            E = np.vstack(raw_embs)
            emb_dim = int(E.shape[1])
            n_comp = min(8, total // 4, emb_dim)
            if n_comp >= 2:
                emb_pca = PCA(n_components=n_comp, random_state=42)
                E_red = emb_pca.fit_transform(E).astype(np.float32)
                X = np.hstack([X_tab, E_red])
            else:
                X = X_tab
        else:
            X = X_tab

        # Stratified K-Fold CV to prevent overfitting and gate model promotion.
        n_splits = min(5, pos, neg)
        oof_probs = np.zeros(total, dtype=np.float32)
        if n_splits >= 2:
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            for tr_idx, va_idx in skf.split(X, y):
                sc = StandardScaler()
                X_tr = sc.fit_transform(X[tr_idx])
                X_va = sc.transform(X[va_idx])
                clf = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000)
                clf.fit(X_tr, y[tr_idx])
                oof_probs[va_idx] = clf.predict_proba(X_va)[:, 1]
        else:  # pragma: no cover
            sc = StandardScaler()
            X_s = sc.fit_transform(X)
            clf = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000)
            clf.fit(X_s, y)
            oof_probs = clf.predict_proba(X_s)[:, 1]

        cv_auc = float(roc_auc_score(y, oof_probs))

        # Threshold optimization: pick threshold maximizing F1 subject to precision >= target_precision.
        best_thresh = 0.50
        best_f1 = -1.0
        best_prec = 0.0
        for cand_t in np.linspace(0.30, 0.85, 23):
            preds_bin = (oof_probs >= cand_t).astype(np.int32)
            if preds_bin.sum() == 0:
                continue
            prec = float(precision_score(y, preds_bin, zero_division=0))
            f1 = float(f1_score(y, preds_bin, zero_division=0))
            if prec >= target_precision and f1 > best_f1:
                best_f1 = f1
                best_prec = prec
                best_thresh = float(cand_t)
        if best_f1 < 0:
            # Fallback to max F1 if target precision isn't reachable yet.
            for cand_t in np.linspace(0.30, 0.85, 23):
                preds_bin = (oof_probs >= cand_t).astype(np.int32)
                if preds_bin.sum() == 0:
                    continue
                f1 = float(f1_score(y, preds_bin, zero_division=0))
                if f1 > best_f1:
                    best_f1 = f1
                    best_prec = float(precision_score(y, preds_bin, zero_division=0))
                    best_thresh = float(cand_t)

        # Gate promotion: require CV AUC >= 0.65 and not worse than previous promoted version - 0.02.
        prev_auc = float(prev_bundle.get("cv_auc", 0.0)) if prev_bundle else 0.0
        passes_gate = force_promote or (cv_auc >= 0.65 and cv_auc >= prev_auc - 0.02)

        now = datetime.now(timezone.utc).isoformat()
        notes = (
            f"{scope_prefix}Promoted (CV AUC={cv_auc:.3f}, F1={best_f1:.3f}, P={best_prec:.3f})"
            if passes_gate
            else f"{scope_prefix}Rejected by quality gate (CV AUC={cv_auc:.3f} vs prev={prev_auc:.3f})"
        )

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO model_history (
                    created_at, promoted, total_labels, pos_labels, neg_labels,
                    cv_auc, cv_f1, cv_precision, recommended_threshold, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    1 if passes_gate else 0,
                    total,
                    pos,
                    neg,
                    cv_auc,
                    best_f1,
                    best_prec,
                    best_thresh,
                    notes,
                ),
            )
            new_version = int(cur.lastrowid)

        feature_weights: dict[str, float] = {}
        if passes_gate:
            final_scaler = StandardScaler()
            X_full_s = final_scaler.fit_transform(X)
            final_clf = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000)
            final_clf.fit(X_full_s, y)

            coefs = final_clf.coef_[0]
            for name, w in zip(EXTENDED_FEATURE_NAMES, coefs[: len(EXTENDED_FEATURE_NAMES)]):
                feature_weights[name] = round(float(w), 4)

            bundle = {
                "version": new_version,
                "query": norm_query,
                "created_at": now,
                "classifier": final_clf,
                "scaler": final_scaler,
                "emb_pca": emb_pca,
                "emb_dim": emb_dim,
                "cv_auc": cv_auc,
                "cv_f1": best_f1,
                "cv_precision": best_prec,
                "recommended_keep_threshold": round(best_thresh, 3),
                "feature_weights": feature_weights,
            }
            if norm_query:
                self.query_models_dir.mkdir(parents=True, exist_ok=True)
                q_path = self.query_models_dir / f"{self._query_slug(norm_query)}.pkl"
                with q_path.open("wb") as fh:
                    pickle.dump(bundle, fh)
                self._query_models[norm_query] = bundle
            else:
                with self.model_path.open("wb") as fh:
                    pickle.dump(bundle, fh)
                self._model_bundle = bundle
            self.export_learned_policy()

        return TrainingResult(
            promoted=passes_gate,
            reason=notes,
            model_version=new_version if passes_gate else prev_ver,
            total_labels=total,
            positive_labels=pos,
            negative_labels=neg,
            cv_auc=round(cv_auc, 4),
            cv_f1=round(best_f1, 4),
            cv_precision_at_keep=round(best_prec, 4),
            recommended_keep_threshold=round(best_thresh, 3),
            feature_weights=feature_weights,
        )

    def train_all_queries(
        self,
        *,
        min_labels: int = 12,
        min_per_class: int = 4,
        target_precision: float = 0.85,
        force_promote: bool = False,
    ) -> dict[str, TrainingResult]:
        """Train global model plus every query-specific adapter with enough labeled samples."""
        results: dict[str, TrainingResult] = {
            "global": self.train(
                min_labels=min_labels,
                min_per_class=min_per_class,
                target_precision=target_precision,
                force_promote=force_promote,
            )
        }
        with self._connect() as conn:
            q_rows = conn.execute(
                """
                SELECT LOWER(query) AS q, COUNT(*) AS cnt
                FROM samples
                WHERE human_label IS NOT NULL AND TRIM(query) != ''
                GROUP BY LOWER(query)
                HAVING cnt >= ?
                """,
                (min_labels,),
            ).fetchall()
        for r in q_rows:
            q_name = str(r["q"])
            results[f"query:{q_name}"] = self.train(
                query=q_name,
                min_labels=min_labels,
                min_per_class=min_per_class,
                target_precision=target_precision,
                force_promote=force_promote,
            )
        return results

    # ------------------------------------------------------------------
    # 6. Export Learned Scraping Policy (Closed Loop -> scraper.py)
    # ------------------------------------------------------------------
    def export_learned_policy(
        self,
        *,
        block_domain_below: float = 0.28,
        min_domain_samples: int = 5,
    ) -> Path:
        """Write learned_policy.json consumed by scraper.py to avoid low-quality hosts."""
        domain_reps = self.get_domain_reputations(min_samples=min_domain_samples)
        provider_reps = self.get_provider_reputations(min_samples=3)

        blocked_domains = sorted(
            dom for dom, info in domain_reps.items() if info["keep_rate"] < block_domain_below
        )
        preferred_providers = [
            src
            for src, _ in sorted(
                provider_reps.items(),
                key=lambda kv: (kv[1]["keep_rate"], kv[1]["avg_quality"]),
                reverse=True,
            )
        ]

        policy = {
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "active_model_version": self.active_model_version,
            "recommended_keep_threshold": self.recommended_keep_threshold,
            "blocked_domains": blocked_domains,
            "preferred_providers": preferred_providers,
            "provider_reputations": provider_reps,
            "domain_reputations": domain_reps,
        }
        self.policy_path.write_text(json.dumps(policy, indent=2), encoding="utf-8")
        return self.policy_path

    # ------------------------------------------------------------------
    # 7. Status & Introspection
    # ------------------------------------------------------------------
    def get_status(self) -> dict[str, Any]:
        """Return a summary of runs, accumulated feedback, active model, and learned policy."""
        with self._connect() as conn:
            run_count = int(conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0])
            sample_count = int(conn.execute("SELECT COUNT(*) FROM samples").fetchone()[0])
            labeled_pos = int(
                conn.execute("SELECT COUNT(*) FROM samples WHERE human_label = 1").fetchone()[0]
            )
            labeled_neg = int(
                conn.execute("SELECT COUNT(*) FROM samples WHERE human_label = 0").fetchone()[0]
            )
            recent_runs = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT run_id, created_at, query, total, keep_count, reject_count,
                           near_duplicates, avg_quality, model_version
                    FROM runs ORDER BY run_id DESC LIMIT 5
                    """
                ).fetchall()
            ]
            model_rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT version, created_at, promoted, total_labels,
                           cv_auc, cv_f1, cv_precision, recommended_threshold, notes
                    FROM model_history ORDER BY version DESC LIMIT 5
                    """
                ).fetchall()
            ]

        return {
            "state_dir": str(self.state_dir),
            "runs_observed": run_count,
            "samples_stored": sample_count,
            "human_labels": {
                "total": labeled_pos + labeled_neg,
                "keep": labeled_pos,
                "reject": labeled_neg,
            },
            "active_model": {
                "version": self.active_model_version,
                "cv_auc": self._model_bundle.get("cv_auc") if self._model_bundle else None,
                "cv_f1": self._model_bundle.get("cv_f1") if self._model_bundle else None,
                "recommended_keep_threshold": self.recommended_keep_threshold,
                "top_feature_weights": (
                    dict(
                        sorted(
                            (self._model_bundle.get("feature_weights") or {}).items(),
                            key=lambda kv: abs(kv[1]),
                            reverse=True,
                        )[:6]
                    )
                    if self._model_bundle
                    else {}
                ),
            },
            "query_adapters": {
                q: {
                    "version": int(b["version"]),
                    "cv_auc": round(float(b["cv_auc"]), 4),
                    "cv_f1": round(float(b["cv_f1"]), 4),
                    "recommended_keep_threshold": b.get("recommended_keep_threshold"),
                }
                for q, b in sorted(self._query_models.items())
            },
            "provider_reputations": self.get_provider_reputations(min_samples=1),
            "policy_path": str(self.policy_path),
            "recent_runs": recent_runs,
            "model_history": model_rows,
        }

    # ------------------------------------------------------------------
    # 8. 3-Layer Efficiency Metrics & Learning Curve Analytics
    # ------------------------------------------------------------------
    def compute_efficiency_metrics(self) -> dict[str, Any]:
        """Compute full 3-layer efficiency analytics (Acquisition, Compute, QC/Learning)."""
        with self._connect() as conn:
            run_rows = [
                dict(r)
                for r in conn.execute("SELECT * FROM runs ORDER BY run_id ASC").fetchall()
            ]
            labeled_rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT run_id, rule_decision, final_decision, human_label, source, domain
                    FROM samples
                    WHERE human_label IS NOT NULL
                    """
                ).fetchall()
            ]
            model_rows = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM model_history ORDER BY version ASC"
                ).fetchall()
            ]

        # Per-run human label breakdown for override rate & precision trend
        labeled_by_run: dict[int, list[dict[str, Any]]] = {}
        for row in labeled_rows:
            labeled_by_run.setdefault(int(row["run_id"]), []).append(row)

        def _eval_decisions(rows: Sequence[dict[str, Any]], dec_key: str) -> dict[str, float | int | None]:
            n = len(rows)
            if n == 0:
                return {
                    "labeled": 0,
                    "precision_at_keep": None,
                    "recall_at_keep": None,
                    "f1": None,
                    "override_rate": None,
                    "false_positive_rate": None,
                }
            tp = fp = fn = tn = overrides = 0
            for r in rows:
                pred_keep = r[dec_key] == "keep"
                true_keep = int(r["human_label"]) == 1
                if pred_keep and true_keep:
                    tp += 1
                elif pred_keep and not true_keep:
                    fp += 1
                    overrides += 1
                elif not pred_keep and true_keep:
                    fn += 1
                    overrides += 1
                else:
                    tn += 1
            prec = tp / (tp + fp) if (tp + fp) > 0 else None
            rec = tp / (tp + fn) if (tp + fn) > 0 else None
            f1 = (
                (2 * prec * rec) / (prec + rec)
                if (prec is not None and rec is not None and (prec + rec) > 0)
                else None
            )
            fpr = fp / (fp + tn) if (fp + tn) > 0 else None
            return {
                "labeled": n,
                "precision_at_keep": round(prec, 4) if prec is not None else None,
                "recall_at_keep": round(rec, 4) if rec is not None else None,
                "f1": round(f1, 4) if f1 is not None else None,
                "override_rate": round(overrides / n, 4),
                "false_positive_rate": round(fpr, 4) if fpr is not None else None,
            }

        v0_rule_stats = _eval_decisions(labeled_rows, "rule_decision")
        active_final_stats = _eval_decisions(labeled_rows, "final_decision")

        # Per-run time series
        runs_series: list[dict[str, Any]] = []
        tot_candidates = tot_eval = tot_keep = tot_dups = tot_policy_blocked = tot_early_exit = 0
        tot_scrape_s = tot_eval_s = 0.0
        vram_peaks: list[float] = []
        stage_sums = {
            "scrape_s": 0.0,
            "stage1_tech_s": 0.0,
            "stage2_semantic_s": 0.0,
            "stage3_dedupe_s": 0.0,
            "stage4_observer_s": 0.0,
            "stage5_report_s": 0.0,
        }

        for r in run_rows:
            rid = int(r["run_id"])
            total = int(r["total"])
            keep = int(r["keep_count"])
            dups = int(r["near_duplicates"])
            cands = int(r.get("scrape_candidates") or 0)
            blocked = int(r.get("scrape_blocked_policy") or 0)
            early_exit = int(r.get("early_exit_skipped") or 0)
            s_time = float(r.get("scrape_time_s") or 0.0)
            e_time = float(r.get("total_eval_s") or 0.0)
            vram = float(r.get("peak_vram_mb") or 0.0)

            tot_candidates += cands
            tot_eval += total
            tot_keep += keep
            tot_dups += dups
            tot_policy_blocked += blocked
            tot_early_exit += early_exit
            tot_scrape_s += s_time
            tot_eval_s += e_time
            if vram > 0:
                vram_peaks.append(vram)

            stage_sums["scrape_s"] += s_time
            stage_sums["stage1_tech_s"] += float(r.get("stage1_tech_s") or 0.0)
            stage_sums["stage2_semantic_s"] += float(r.get("stage2_semantic_s") or 0.0)
            stage_sums["stage3_dedupe_s"] += float(r.get("stage3_dedupe_s") or 0.0)
            stage_sums["stage4_observer_s"] += float(r.get("stage4_observer_s") or 0.0)
            stage_sums["stage5_report_s"] += float(r.get("stage5_report_s") or 0.0)

            keep_rate = round(keep / max(1, total), 4)
            eff_yield = round(keep / max(1, cands if cands > 0 else total), 4)
            dup_rate = round(dups / max(1, total), 4)
            sec_per_clean = round((s_time + e_time) / keep, 3) if (keep > 0 and (s_time + e_time) > 0) else None

            run_lbls = labeled_by_run.get(rid, [])
            run_qc = _eval_decisions(run_lbls, "final_decision")

            runs_series.append(
                {
                    "run_id": rid,
                    "created_at": r["created_at"],
                    "query": r["query"],
                    "model_version": int(r["model_version"]),
                    "total": total,
                    "keep": keep,
                    "reject": int(r["reject_count"]),
                    "near_duplicates": dups,
                    "keep_rate": keep_rate,
                    "effective_yield": eff_yield,
                    "duplicate_rate": dup_rate,
                    "avg_quality": round(float(r["avg_quality"]), 2),
                    "avg_relevance": round(float(r["avg_relevance"]), 4) if r["avg_relevance"] is not None else None,
                    "scrape_candidates": cands,
                    "scrape_blocked_policy": blocked,
                    "early_exit_skipped": early_exit,
                    "scrape_time_s": round(s_time, 3),
                    "stage1_tech_s": round(float(r.get("stage1_tech_s") or 0.0), 3),
                    "stage2_semantic_s": round(float(r.get("stage2_semantic_s") or 0.0), 3),
                    "stage3_dedupe_s": round(float(r.get("stage3_dedupe_s") or 0.0), 3),
                    "stage4_observer_s": round(float(r.get("stage4_observer_s") or 0.0), 3),
                    "stage5_report_s": round(float(r.get("stage5_report_s") or 0.0), 3),
                    "total_eval_s": round(e_time, 3),
                    "peak_vram_mb": round(vram, 1),
                    "sec_per_clean_img": sec_per_clean,
                    "labeled_in_run": run_qc["labeled"],
                    "override_rate": run_qc["override_rate"],
                    "precision_at_keep": run_qc["precision_at_keep"],
                }
            )

        n_runs = len(run_rows)
        denom_yield = tot_candidates if tot_candidates > 0 else tot_eval
        overall_yield = round(tot_keep / max(1, denom_yield), 4) if denom_yield > 0 else 0.0
        overall_keep_rate = round(tot_keep / max(1, tot_eval), 4) if tot_eval > 0 else 0.0
        overall_sec_per_clean = (
            round((tot_scrape_s + tot_eval_s) / tot_keep, 3)
            if (tot_keep > 0 and (tot_scrape_s + tot_eval_s) > 0)
            else None
        )
        eval_img_per_s = round(tot_eval / tot_eval_s, 2) if tot_eval_s > 0 else None

        domain_reps = self.get_domain_reputations(min_samples=2)
        blocked_domains = sorted(
            [
                {"domain": dom, **info}
                for dom, info in domain_reps.items()
                if info["keep_rate"] < 0.45
            ],
            key=lambda x: (x["keep_rate"], -x["samples"]),
        )[:15]
        top_domains = sorted(
            [{"domain": dom, **info} for dom, info in domain_reps.items()],
            key=lambda x: (x["keep_rate"], x["samples"]),
            reverse=True,
        )[:10]

        precision_lift = None
        if (
            v0_rule_stats["precision_at_keep"] is not None
            and active_final_stats["precision_at_keep"] is not None
        ):
            precision_lift = round(
                float(active_final_stats["precision_at_keep"])
                - float(v0_rule_stats["precision_at_keep"]),
                4,
            )
        override_delta = None
        if (
            v0_rule_stats["override_rate"] is not None
            and active_final_stats["override_rate"] is not None
        ):
            override_delta = round(
                float(active_final_stats["override_rate"])
                - float(v0_rule_stats["override_rate"]),
                4,
            )

        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "state_dir": str(self.state_dir),
            "runs_count": n_runs,
            "active_model_version": self.active_model_version,
            "acquisition": {
                "total_candidates": tot_candidates,
                "total_evaluated": tot_eval,
                "total_kept": tot_keep,
                "total_near_duplicates": tot_dups,
                "effective_yield": overall_yield,
                "keep_rate": overall_keep_rate,
                "policy_blocked_urls": tot_policy_blocked,
                "query_adapters": {
                q: {
                    "version": int(b["version"]),
                    "cv_auc": round(float(b["cv_auc"]), 4),
                    "cv_f1": round(float(b["cv_f1"]), 4),
                    "recommended_keep_threshold": b.get("recommended_keep_threshold"),
                }
                for q, b in sorted(self._query_models.items())
            },
            "provider_reputations": self.get_provider_reputations(min_samples=1),
                "low_quality_domains": blocked_domains,
                "top_domains": top_domains,
            },
            "compute": {
                "total_scrape_s": round(tot_scrape_s, 2),
                "total_eval_s": round(tot_eval_s, 2),
                "eval_img_per_s": eval_img_per_s,
                "sec_per_clean_img": overall_sec_per_clean,
                "early_exit_skipped": tot_early_exit,
                "peak_vram_mb": round(max(vram_peaks), 1) if vram_peaks else 0.0,
                "avg_vram_mb": round(float(np.mean(vram_peaks)), 1) if vram_peaks else 0.0,
                "stage_totals_s": {k: round(v, 3) for k, v in stage_sums.items()},
            },
            "quality_learning": {
                "v0_rule_baseline": v0_rule_stats,
                "active_observer_applied": active_final_stats,
                "precision_lift": precision_lift,
                "override_rate_delta": override_delta,
                "active_model_cv": {
                    "version": self.active_model_version,
                    "cv_auc": self._model_bundle.get("cv_auc") if self._model_bundle else None,
                    "cv_f1": self._model_bundle.get("cv_f1") if self._model_bundle else None,
                    "cv_precision": self._model_bundle.get("cv_precision") if self._model_bundle else None,
                    "recommended_threshold": self.recommended_keep_threshold,
                },
                "model_series": [
                    {
                        "version": int(m["version"]),
                        "created_at": m["created_at"],
                        "promoted": bool(m["promoted"]),
                        "total_labels": int(m["total_labels"]),
                        "cv_auc": round(float(m["cv_auc"]), 4) if m["cv_auc"] is not None else None,
                        "cv_f1": round(float(m["cv_f1"]), 4) if m["cv_f1"] is not None else None,
                        "cv_precision": round(float(m["cv_precision"]), 4)
                        if m["cv_precision"] is not None
                        else None,
                        "recommended_threshold": m["recommended_threshold"],
                    }
                    for m in model_rows
                ],
            },
            "runs_series": runs_series,
        }


def load_scraping_policy(policy_path: Path) -> tuple[set[str], list[str]]:
    """Load blocked domains and preferred providers from a learned_policy.json file."""
    data = json.loads(policy_path.read_text(encoding="utf-8"))
    blocked = {str(d).lower().removeprefix("www.") for d in data.get("blocked_domains") or []}
    preferred = [str(p).lower() for p in data.get("preferred_providers") or []]
    return blocked, preferred
