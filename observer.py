"""CLI for the Continuous-Learning Quality Observer.

Subcommands:
  status    Show observed runs, label counts, active model CV metrics, and learned weights.
  feedback  Ingest a feedback.json file exported from report.html (and optionally retrain).
  observe   Diff an edited export directory against eval_manifest.jsonl to infer human labels.
  train     Run gated cross-validated retraining on all accumulated human labels.
  policy    Export/print learned_policy.json (domain blocklist & provider ranking for scraper.py).
  metrics   Print 3-layer efficiency scorecard (acquisition yield, compute cost, v0 vs Observer QC).
  dashboard Generate standalone offline efficiency_dashboard.html with time-series charts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from curator.dashboard import generate_efficiency_dashboard
from curator.observer import DEFAULT_OBSERVER_DIR, QualityObserver


def _print_training_result(res) -> None:
    status = "PROMOTED" if res.promoted else "NOT PROMOTED"
    print(f"Training {status} (active model v{res.model_version}): {res.reason}")
    print(
        f"Labels used: total={res.total_labels} (keep={res.positive_labels}, reject={res.negative_labels})"
    )
    if res.cv_auc is not None:
        print(
            f"CV metrics: AUC={res.cv_auc:.3f} | F1={res.cv_f1:.3f} | "
            f"Precision@Keep={res.cv_precision_at_keep:.3f} | "
            f"Optimal keep prob threshold={res.recommended_keep_threshold:.2f}"
        )
    if res.feature_weights:
        top = sorted(res.feature_weights.items(), key=lambda kv: abs(kv[1]), reverse=True)[:6]
        formatted = ", ".join(f"{k}={v:+.2f}" for k, v in top)
        print(f"Top learned feature weights: {formatted}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Manage the Continuous-Learning Image Quality Observer."
    )
    parser.add_argument(
        "--state-dir",
        type=Path,
        default=DEFAULT_OBSERVER_DIR,
        help=f"Directory storing observer.db and learned models (default: {DEFAULT_OBSERVER_DIR})",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # status
    p_status = sub.add_parser("status", help="Inspect observer telemetry, models, and drift history")
    p_status.add_argument("--json", action="store_true", help="Output raw JSON")

    # feedback (from report.html)
    p_fb = sub.add_parser("feedback", help="Ingest feedback.json exported from report.html")
    p_fb.add_argument("feedback_file", type=Path, help="Path to feedback.json")
    p_fb.add_argument(
        "--no-train",
        action="store_true",
        help="Only store labels without triggering gated retraining",
    )
    p_fb.add_argument(
        "--target-precision",
        type=float,
        default=0.85,
        help="Target precision on 'keep' when optimizing thresholds (default: 0.85)",
    )

    # observe (implicit folder diff)
    p_obs = sub.add_parser(
        "observe",
        help="Learn automatically by diffing an edited export folder against eval_manifest.jsonl",
    )
    p_obs.add_argument("eval_dir", type=Path, help="Directory containing eval_manifest.jsonl")
    p_obs.add_argument(
        "curated_dir",
        type=Path,
        help="Exported directory you edited in File Explorer (e.g. deleting bad images from keep/)",
    )
    p_obs.add_argument(
        "--flat",
        action="store_true",
        help="Set if curated_dir was exported with --flat-export (no keep/ subfolder)",
    )
    p_obs.add_argument(
        "--no-train",
        action="store_true",
        help="Only record inferred labels without triggering retraining",
    )
    p_obs.add_argument(
        "--target-precision",
        type=float,
        default=0.85,
        help="Target precision on 'keep' when optimizing thresholds (default: 0.85)",
    )

    # train
    p_train = sub.add_parser("train", help="Retrain the global Observer model or per-query adapters")
    p_train.add_argument("-q", "--query", type=str, default=None, help="Train a query-specific adapter")
    p_train.add_argument(
        "--all-queries",
        action="store_true",
        help="Train global model plus every query-specific adapter with enough labels",
    )
    p_train.add_argument("--min-labels", type=int, default=12)
    p_train.add_argument("--target-precision", type=float, default=0.85)
    p_train.add_argument(
        "--force",
        action="store_true",
        help="Promote model even if CV AUC does not beat the quality gate",
    )

    # policy
    p_pol = sub.add_parser("policy", help="Export and display learned_policy.json for scraper.py")
    p_pol.add_argument("--block-below", type=float, default=0.28)
    p_pol.add_argument("--min-domain-samples", type=int, default=5)

    # metrics
    p_met = sub.add_parser(
        "metrics",
        help="Print 3-layer efficiency scorecard (yield, compute cost, v0 rules vs active Observer)",
    )
    p_met.add_argument("--json", action="store_true", help="Output raw JSON metrics")

    # dashboard
    p_dash = sub.add_parser(
        "dashboard",
        help="Generate standalone offline efficiency_dashboard.html with interactive SVG charts",
    )
    p_dash.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output HTML file path (default: <state_dir>/efficiency_dashboard.html)",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    obs = QualityObserver(args.state_dir)

    if args.command == "status":
        status = obs.get_status()
        if args.json:
            print(json.dumps(status, indent=2))
            return 0
        print(f"Observer state: {status['state_dir']}")
        print(
            f"Runs observed: {status['runs_observed']} | "
            f"Samples stored: {status['samples_stored']} | "
            f"Human labels: {status['human_labels']['total']} "
            f"(keep={status['human_labels']['keep']}, reject={status['human_labels']['reject']})"
        )
        am = status["active_model"]
        if am["version"] > 0:
            print(
                f"Active learned model: v{am['version']} | "
                f"CV AUC={am['cv_auc']:.3f} | CV F1={am['cv_f1']:.3f} | "
                f"keep_prob_threshold={am['recommended_keep_threshold']}"
            )
            if am["top_feature_weights"]:
                weights = ", ".join(f"{k}={v:+.2f}" for k, v in am["top_feature_weights"].items())
                print(f"Top feature weights: {weights}")
        else:
            print("Active learned model: none yet (rule-based baseline; add >=12 labels to activate)")
        if status.get("query_adapters"):
            qa = ", ".join(
                f"{q}=v{info['version']} (AUC={info['cv_auc']:.3f})"
                for q, info in status["query_adapters"].items()
            )
            print(f"Per-query adapters: {qa}")
        if status["provider_reputations"]:
            reps = ", ".join(
                f"{p}: keep={info['keep_rate']:.0%} (n={info['samples']})"
                for p, info in status["provider_reputations"].items()
            )
            print(f"Provider reputation: {reps}")
        print(f"Learned scraping policy: {status['policy_path']}")
        return 0

    if args.command == "feedback":
        if not args.feedback_file.exists():
            print(f"Error: feedback file not found: {args.feedback_file}", file=sys.stderr)
            return 1
        updated = obs.ingest_feedback_file(args.feedback_file)
        print(f"Ingested human feedback for {updated} sample(s) from {args.feedback_file}.")
        if not args.no_train:
            res = obs.train(target_precision=args.target_precision)
            _print_training_result(res)
        return 0

    if args.command == "observe":
        try:
            counts = obs.observe_folder_diff(args.eval_dir, args.curated_dir, flat=args.flat)
        except FileNotFoundError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(
            f"Observed folder diff: confirmed_keep={counts['confirmed_keep']} | "
            f"deleted_from_keep={counts['deleted_from_keep']} | "
            f"rescued_to_keep={counts['rescued_to_keep']} | "
            f"confirmed_reject={counts['confirmed_reject']} | "
            f"updated_rows={counts['updated_rows']}"
        )
        if not args.no_train:
            res = obs.train(target_precision=args.target_precision)
            _print_training_result(res)
        return 0

    if args.command == "train":
        if args.all_queries:
            all_res = obs.train_all_queries(
                min_labels=args.min_labels,
                target_precision=args.target_precision,
                force_promote=args.force,
            )
            for scope, res in all_res.items():
                print(f"\n--- {scope} ---")
                _print_training_result(res)
            return 0
        res = obs.train(
            query=args.query,
            min_labels=args.min_labels,
            target_precision=args.target_precision,
            force_promote=args.force,
        )
        _print_training_result(res)
        return 0

    if args.command == "policy":
        policy_path = obs.export_learned_policy(
            block_domain_below=args.block_below,
            min_domain_samples=args.min_domain_samples,
        )
        print(policy_path.read_text(encoding="utf-8"))
        return 0

    if args.command == "metrics":
        m = obs.compute_efficiency_metrics()
        if args.json:
            print(json.dumps(m, indent=2))
            return 0
        acq = m["acquisition"]
        cmp = m["compute"]
        ql = m["quality_learning"]
        v0 = ql["v0_rule_baseline"]
        act = ql["active_observer_applied"]

        def _fp(val):
            return "n/a" if val is None else f"{val * 100:.1f}%"

        print(f"=== Quality Control Efficiency Scorecard ({m['runs_count']} runs) ===")
        print(
            f"[1. Acquisition] Effective yield={_fp(acq['effective_yield'])} | "
            f"Keep rate={_fp(acq['keep_rate'])} ({acq['total_kept']}/{acq['total_evaluated']}) | "
            f"Dupes={acq['total_near_duplicates']} | "
            f"Policy-blocked URLs={acq['policy_blocked_urls']}"
        )
        sec_clean = (
            f"{cmp['sec_per_clean_img']:.2f}s/clean_img"
            if cmp["sec_per_clean_img"] is not None
            else "n/a"
        )
        thr = f"{cmp['eval_img_per_s']:.1f} img/s" if cmp["eval_img_per_s"] else "n/a"
        vram = f"{cmp['peak_vram_mb']:.0f}MB" if cmp["peak_vram_mb"] else "CPU"
        print(
            f"[2. Compute]     Cost={sec_clean} | Eval throughput={thr} | "
            f"Peak VRAM={vram} | Early-exit GPU skips={cmp['early_exit_skipped']}"
        )
        st = cmp["stage_totals_s"]
        print(
            f"                 Stage totals: scrape={st['scrape_s']:.1f}s, "
            f"tech={st['stage1_tech_s']:.1f}s, gpu={st['stage2_semantic_s']:.1f}s, "
            f"faiss={st['stage3_dedupe_s']:.1f}s, obs={st['stage4_observer_s']:.1f}s, "
            f"report={st['stage5_report_s']:.1f}s"
        )
        cv = ql["active_model_cv"]
        print(
            f"[3. QC Learning] v0 Rules ({v0['labeled']} labels): "
            f"P@Keep={_fp(v0['precision_at_keep'])}, F1={_fp(v0['f1'])}, "
            f"Override={_fp(v0['override_rate'])}"
        )
        print(
            f"                 Active Observer v{cv['version']}: "
            f"P@Keep={_fp(act['precision_at_keep'])}, Override={_fp(act['override_rate'])}"
            + (
                f" | CV AUC={cv['cv_auc']:.3f}, CV F1={cv['cv_f1']:.3f}"
                if cv["cv_auc"] is not None
                else ""
            )
        )
        if ql["override_rate_delta"] is not None:
            print(
                f"                 Delta vs v0: Precision@Keep={ql['precision_lift']:+.1%}, "
                f"Override rate={ql['override_rate_delta']:+.1%}"
            )
        return 0

    if args.command == "dashboard":
        m = obs.compute_efficiency_metrics()
        out_path = args.output or (obs.state_dir / "efficiency_dashboard.html")
        saved = generate_efficiency_dashboard(m, out_path)
        print(f"Efficiency dashboard written to: {saved}")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
