"""CLI for Synthetic Data Generation & 4-Pillar Real-vs-Synthetic Quality Auditing.

Subcommands:
  generate  Create physics domain-randomized or copy-paste synthetic images (+ YOLO labels).
  audit     Compare a synthetic dataset against real reference images (Fréchet, MMD, Realism,
            Coverage, C2ST separability, Val-leakage) and write synthetic_audit_report.html.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from curator.semantic import DEFAULT_MODEL_ID
from curator.synthetic import (
    SyntheticAuditConfig,
    SyntheticGenConfig,
    audit_synthetic_dataset,
    generate_synthetic_dataset,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate synthetic CV training data and audit its sim-to-real quality."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # generate
    p_gen = sub.add_parser("generate", help="Generate synthetic images via physics augmentation or copy-paste")
    p_gen.add_argument("source_dir", type=Path, help="Folder of clean real source images")
    p_gen.add_argument("-o", "--output", dest="output_dir", type=Path, required=True, help="Output folder")
    p_gen.add_argument("-n", "--count", type=int, default=50, help="Number of synthetic images to generate")
    p_gen.add_argument("--mode", choices=("augment", "copypaste"), default="augment")
    p_gen.add_argument("--labels-dir", type=Path, default=None, help="Optional YOLO labels folder to transform")
    p_gen.add_argument("--backgrounds-dir", type=Path, default=None, help="Optional background photos for copypaste")
    p_gen.add_argument("--strength", type=float, default=0.7, help="Augmentation intensity [0.1..1.0]")
    p_gen.add_argument("--seed", type=int, default=42)

    # audit
    p_aud = sub.add_parser("audit", help="Audit synthetic dataset quality against a real reference folder")
    p_aud.add_argument("real_dir", type=Path, help="Folder of real reference/validation images")
    p_aud.add_argument("synthetic_dir", type=Path, help="Folder of synthetic images to evaluate")
    p_aud.add_argument(
        "-o",
        "--output",
        dest="output_dir",
        type=Path,
        default=None,
        help="Where to write synthetic_audit.json and synthetic_audit_report.html (default: synthetic_dir)",
    )
    p_aud.add_argument("--no-semantic", action="store_true", help="Fast CPU color+gradient mode (skip SigLIP)")
    p_aud.add_argument("--model", default=DEFAULT_MODEL_ID)
    p_aud.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p_aud.add_argument("--leakage-threshold", type=float, default=0.94)
    p_aud.add_argument("--intra-dup-threshold", type=float, default=0.94)
    p_aud.add_argument("--json", action="store_true", help="Print raw JSON audit result")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "generate":
        cfg = SyntheticGenConfig(
            source_dir=args.source_dir,
            output_dir=args.output_dir,
            count=max(1, args.count),
            mode=args.mode,
            labels_dir=args.labels_dir,
            backgrounds_dir=args.backgrounds_dir,
            seed=args.seed,
            strength=args.strength,
        )
        res = generate_synthetic_dataset(cfg)
        print(
            f"Generated {res['generated']} synthetic images (mode={res['mode']}) -> {res['output_dir']}\n"
            f"Manifest: {res['manifest']}"
        )
        return 0

    if args.command == "audit":
        out_dir = args.output_dir or args.synthetic_dir
        cfg = SyntheticAuditConfig(
            real_dir=args.real_dir,
            synthetic_dir=args.synthetic_dir,
            output_dir=out_dir,
            use_semantic=not args.no_semantic,
            model_id=args.model,
            device=args.device,
            leakage_threshold=args.leakage_threshold,
            intra_dup_threshold=args.intra_dup_threshold,
        )
        res = audit_synthetic_dataset(cfg)
        if args.json:
            print(json.dumps(res.to_dict(), indent=2))
            return 0
        print(
            f"=== Synthetic Quality Audit: {res.verdict} ===\n"
            f"Real={res.real_count} | Synthetic={res.synthetic_count} | Backend={res.embedding_backend}\n"
            f"Fidelity:   Fréchet={res.frechet_distance:.4f} | MMD={res.mmd_score:.4f} | C2ST AUC={res.c2st_auc:.3f}\n"
            f"Manifold:   Realism(Precision)={res.manifold_precision:.1%} | Coverage(Recall)={res.manifold_recall:.1%}\n"
            f"Integrity:  Val-Leakage={res.leakage_count} ({res.leakage_rate:.1%}) | "
            f"Intra-Synth Dupes={res.intra_synth_dup_count} ({res.intra_synth_dup_rate:.1%})\n"
            f"HTML Report: {res.report_path}"
        )
        for d in res.diagnostics:
            print(f"  - {d}")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
