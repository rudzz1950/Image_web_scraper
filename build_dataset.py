"""Autonomous Topic-to-Training-Dataset Builder.

Give a topic and target count, and the system automatically:
1. Expands the topic into diverse visual sub-queries (angles, lighting, real-world scenes).
2. Scrapes candidates with adaptive over-fetching guided by the Observer's learned_policy.json.
3. Evaluates quality (technical hygiene, OpenCV text/watermark, SigLIP relevance/junk/aesthetics,
   FAISS connected-component dedupe, kNN outliers, opt-in YOLO-World object check, Observer model).
4. Iteratively refills with fresh sub-queries if clean kept images fall short of --target.
5. Selects the most diverse high-quality subset, splits cleanly into train/val/test, and exports
   a training-ready dataset (ImageFolder for classification, YOLO images/labels + data.yaml for
   object_detection, or clean split folders for general) alongside dataset_card.md, report.html,
   and efficiency_dashboard.html.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import random
import shutil
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import yaml

import evaluate
import scraper
from curator.dashboard import generate_efficiency_dashboard
from curator.observer import DEFAULT_OBSERVER_DIR, QualityObserver
from curator.recipes import apply_recipe_to_config, load_recipe_yaml

logger = logging.getLogger("dataset_builder")

PROJECT_ROOT = Path(__file__).resolve().parent

TASK_TO_RECIPE: dict[str, Path] = {
    "general": PROJECT_ROOT / "configs" / "general.yaml",
    "classification": PROJECT_ROOT / "configs" / "classification.yaml",
    "object_detection": PROJECT_ROOT / "configs" / "object_detection.yaml",
}

# Generic visual-diversity query templates (domain-agnostic; works for any topic).
QUERY_EXPANSION_ROUNDS: tuple[tuple[str, ...], ...] = (
    (
        "{topic}",
        "{topic} photo",
        "{topic} close up",
    ),
    (
        "{topic} real life",
        "{topic} outdoor",
        "{topic} different angles",
        "{topic} side view",
    ),
    (
        "{topic} natural lighting",
        "{topic} detailed photo",
        "{topic} high resolution",
        "{topic} top view",
    ),
)


@dataclass
class BuildConfig:
    """Configuration for an end-to-end topic-to-dataset build."""

    topic: str
    target: int = 100
    task: str = "general"  # general | classification | object_detection
    output_dir: Path | None = None
    recipe_path: Path | None = None
    extra_queries: tuple[str, ...] = ()
    source: str = "auto"
    concurrency: int = 20
    convert_to: str = "jpg"
    max_resize: tuple[int, int] | None = (1024, 1024)
    max_rounds: int = 3
    split_ratios: tuple[float, float, float] = (0.8, 0.1, 0.1)
    no_split: bool = False
    seed: int = 42
    use_semantic: bool = True
    device: str = "auto"
    cc_only: bool = False
    blur_pii: bool = False
    observer_dir: Path = DEFAULT_OBSERVER_DIR
    use_observer: bool = True
    verbose: bool = False


def expand_topic_queries(
    topic: str,
    round_idx: int,
    *,
    extra_queries: Sequence[str] = (),
) -> list[str]:
    """Generate diverse, deduplicated search queries for a given acquisition round."""
    base = topic.strip()
    queries: list[str] = []
    if round_idx == 0:
        for extra in extra_queries:
            cleaned = extra.strip()
            if cleaned and cleaned.lower() not in {q.lower() for q in queries}:
                queries.append(cleaned)

    templates = QUERY_EXPANSION_ROUNDS[min(round_idx, len(QUERY_EXPANSION_ROUNDS) - 1)]
    for tpl in templates:
        q = tpl.format(topic=base)
        if q.lower() not in {existing.lower() for existing in queries}:
            queries.append(q)
    return queries


def parse_split_spec(spec: str) -> tuple[float, float, float]:
    """Parse a train/val/test split ratio like '80/10/10' or '0.8/0.1/0.1'."""
    parts = [p.strip() for p in spec.replace(":", "/").replace(",", "/").split("/") if p.strip()]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("Split must have 3 values: train/val/test (e.g. 80/10/10)")
    try:
        vals = [float(p) for p in parts]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid split numbers: '{spec}'") from exc
    if any(v < 0 for v in vals) or sum(vals) <= 0:
        raise argparse.ArgumentTypeError("Split ratios must be non-negative and sum > 0")
    total = sum(vals)
    return (vals[0] / total, vals[1] / total, vals[2] / total)


def assign_splits(
    records: Sequence[dict[str, Any]],
    ratios: tuple[float, float, float],
    *,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Partition kept records into train/val/test while keeping visual clusters balanced."""
    n = len(records)
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    if n == 0:
        return splits

    rng = random.Random(seed)
    # Shuffle deterministically; sort by visual cluster first if available to distribute evenly.
    items = list(records)
    rng.shuffle(items)
    if any(r.get("visual_cluster_id") is not None for r in items):
        items.sort(key=lambda r: (r.get("visual_cluster_id") is None, r.get("visual_cluster_id") or 0))

    r_train, r_val, r_test = ratios
    if n < 3:
        splits["train"] = items
        return splits

    n_val = max(1, int(round(n * r_val))) if r_val > 0 else 0
    n_test = max(1, int(round(n * r_test))) if r_test > 0 else 0
    if n_val + n_test >= n:
        n_test = 1 if r_test > 0 and n >= 3 else 0
        n_val = 1 if r_val > 0 and n - n_test >= 2 else 0

    # Strided assignment across cluster-sorted items gives clean coverage in all splits.
    val_indices: set[int] = set()
    test_indices: set[int] = set()
    all_idx = list(range(n))
    rng.shuffle(all_idx)
    for idx in all_idx:
        if len(test_indices) < n_test:
            test_indices.add(idx)
        elif len(val_indices) < n_val:
            val_indices.add(idx)

    for idx, rec in enumerate(items):
        if idx in test_indices:
            splits["test"].append(rec)
        elif idx in val_indices:
            splits["val"].append(rec)
        else:
            splits["train"].append(rec)
    return splits


def _write_yolo_label(label_path: Path, boxes: Sequence[Sequence[float]], class_id: int = 0) -> None:
    """Write normalized YOLO-format labels: '<class_id> <cx> <cy> <w> <h>'."""
    lines: list[str] = []
    for box in boxes:
        if len(box) < 4:
            continue
        x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        w = max(0.0, min(1.0, x2 - x1))
        h = max(0.0, min(1.0, y2 - y1))
        cx = max(0.0, min(1.0, (x1 + x2) / 2.0))
        cy = max(0.0, min(1.0, (y1 + y2) / 2.0))
        if w > 0 and h > 0:
            lines.append(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    label_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def export_training_dataset(
    kept_records: Sequence[dict[str, Any]],
    *,
    dataset_dir: Path,
    topic: str,
    task: str,
    split_ratios: tuple[float, float, float],
    no_split: bool = False,
    blur_pii: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Export curated images in training-ready layout for general, classification, or YOLO detection."""
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    class_slug = scraper.sanitize_filename(topic, max_length=48, fallback="class_0")
    if no_split:
        splits = {"train": list(kept_records), "val": [], "test": []}
    else:
        splits = assign_splits(kept_records, split_ratios, seed=seed)

    split_counts: dict[str, int] = {}
    pseudo_labeled = 0
    faces_blurred_total = 0

    def _place_image(src: Path, dst: Path) -> None:
        nonlocal faces_blurred_total
        dst.parent.mkdir(parents=True, exist_ok=True)
        if blur_pii:
            from curator.compliance import blur_faces_and_export

            faces_blurred_total += blur_faces_and_export(src, dst)
        else:
            shutil.copy2(src, dst)

    for split_name, items in splits.items():
        if not items:
            split_counts[split_name] = 0
            continue
        split_counts[split_name] = len(items)

        for rec in items:
            src = Path(str(rec["path"]))
            if not src.exists():
                continue

            if task == "classification":
                dst = (
                    dataset_dir / class_slug / src.name
                    if no_split
                    else dataset_dir / split_name / class_slug / src.name
                )
                _place_image(src, dst)
            elif task == "object_detection":
                img_dst = (
                    dataset_dir / "images" / src.name
                    if no_split
                    else dataset_dir / "images" / split_name / src.name
                )
                lbl_dst = (
                    dataset_dir / "labels" / f"{src.stem}.txt"
                    if no_split
                    else dataset_dir / "labels" / split_name / f"{src.stem}.txt"
                )
                _place_image(src, img_dst)
                boxes = rec.get("object_boxes") or []
                _write_yolo_label(lbl_dst, boxes, class_id=0)
                if boxes:
                    pseudo_labeled += 1
            else:
                dst = (
                    dataset_dir / src.name
                    if no_split
                    else dataset_dir / split_name / src.name
                )
                _place_image(src, dst)

    data_yaml_path: Path | None = None
    if task == "object_detection":
        data_yaml_path = dataset_dir / "data.yaml"
        yolo_cfg: dict[str, Any] = {
            "path": str(dataset_dir.resolve()),
            "train": "images" if no_split else "images/train",
            "val": "images" if no_split else ("images/val" if split_counts.get("val") else "images/train"),
            "names": {0: topic},
        }
        if not no_split and split_counts.get("test"):
            yolo_cfg["test"] = "images/test"
        data_yaml_path.write_text(yaml.safe_dump(yolo_cfg, sort_keys=False), encoding="utf-8")

    # Write dataset_manifest.jsonl inside the exported training folder
    manifest_out = dataset_dir / "dataset_manifest.jsonl"
    with manifest_out.open("w", encoding="utf-8") as fh:
        for split_name, items in splits.items():
            for rec in items:
                fh.write(json.dumps({**rec, "split": split_name}, ensure_ascii=False) + "\n")

    return {
        "dataset_dir": str(dataset_dir),
        "task": task,
        "class_name": topic,
        "class_slug": class_slug,
        "split_counts": split_counts,
        "pseudo_labeled_images": pseudo_labeled,
        "data_yaml": str(data_yaml_path) if data_yaml_path else None,
        "manifest": str(manifest_out),
    }


def write_dataset_card(
    output_path: Path,
    *,
    config: BuildConfig,
    rounds_used: int,
    queries_run: Sequence[str],
    raw_downloaded: int,
    eval_summary: dict[str, Any],
    export_info: dict[str, Any],
    kept_records: Sequence[dict[str, Any]],
    total_wall_s: float,
) -> Path:
    """Generate a concise, reproducible dataset_card.md summarizing the built dataset."""
    source_counts = Counter(str(r.get("source") or "unknown") for r in kept_records)
    license_counts = Counter(str(r.get("license") or "unspecified") for r in kept_records)
    scores = [float(r.get("quality_score") or 0.0) for r in kept_records]
    avg_q = sum(scores) / len(scores) if scores else 0.0
    min_q = min(scores) if scores else 0.0
    max_q = max(scores) if scores else 0.0
    eff_yield = len(kept_records) / max(1, raw_downloaded)

    sources_md = "\n".join(f"- `{k}`: {v}" for k, v in source_counts.most_common()) or "- none"
    licenses_md = "\n".join(f"- `{k}`: {v}" for k, v in license_counts.most_common()) or "- none"
    splits = export_info["split_counts"]
    split_line = f"train={splits.get('train', 0)}, val={splits.get('val', 0)}, test={splits.get('test', 0)}"

    card = f"""# Dataset Card: `{config.topic}`

Generated on {datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")} by `build_dataset.py`.

## Summary

| Metric | Value |
| --- | --- |
| **Topic** | `{config.topic}` |
| **Task Layout** | `{config.task}` |
| **Target Clean Images** | `{config.target}` |
| **Final Kept Images** | `{len(kept_records)}` ({split_line}) |
| **Total Raw Scraped** | `{raw_downloaded}` across `{rounds_used}` round(s) |
| **Clean Yield (Kept / Raw)** | `{eff_yield:.1%}` |
| **Quality Score (Kept)** | avg `{avg_q:.1f}` (min `{min_q:.1f}`, max `{max_q:.1f}`) |
| **Near-Duplicates Removed** | `{eval_summary.get("near_duplicates", 0)}` |
| **Observer Model Version** | `v{eval_summary.get("observer_model_version", 0)}` |
| **End-to-End Build Time** | `{total_wall_s:.1f}s` |

## Search Queries Used

{chr(10).join(f"- `{q}`" for q in queries_run)}

## Source Attribution (Kept Images)

{sources_md}

## Licenses (Kept Images)

{licenses_md}

## Files & Next Steps

- **Training dataset**: `{export_info["dataset_dir"]}`
{f'- **YOLO data.yaml**: `{export_info["data_yaml"]}` (pseudo-labeled: `{export_info["pseudo_labeled_images"]}` images)' if export_info.get("data_yaml") else ''}
- **Interactive Quality Audit**: `eval/report.html` (inspect Gallery, Duplicate Clusters, and 2D Embedding Map)
- **Teach the Observer** (to make future runs even better):
  ```bash
  # Option A: click Keep/Reject in eval/report.html -> Export feedback.json, then:
  python observer.py feedback ./feedback.json

  # Option B: delete unwanted images in dataset/train/ and run:
  python observer.py observe ./eval ./dataset --flat
  ```
"""
    output_path.write_text(card, encoding="utf-8")
    return output_path


def _estimate_oversample_factor(observer: QualityObserver | None) -> float:
    """Use historical Observer yield to choose a smart over-fetch multiplier."""
    default_factor = 1.75
    if observer is None:
        return default_factor
    try:
        m = observer.compute_efficiency_metrics()
        keep_rate = float(m["acquisition"].get("keep_rate") or 0.0)
        if m["runs_count"] >= 2 and 0.15 <= keep_rate <= 0.95:
            return min(3.5, max(1.25, (1.0 / keep_rate) * 1.15))
    except Exception:
        pass
    return default_factor


def build_dataset(config: BuildConfig) -> dict[str, Any]:
    """Run the full autonomous topic -> scrape -> evaluate -> refill -> split -> export pipeline."""
    t0 = time.perf_counter()
    topic_slug = scraper.sanitize_filename(config.topic, max_length=48, fallback="dataset")
    root_dir = config.output_dir or (Path("datasets") / topic_slug)
    raw_dir = root_dir / "raw"
    eval_dir = root_dir / "eval"
    dataset_dir = root_dir / "dataset"
    raw_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    recipe_path = config.recipe_path or TASK_TO_RECIPE[config.task]
    recipe = load_recipe_yaml(recipe_path) if recipe_path.exists() else {}

    observer = QualityObserver(config.observer_dir) if config.use_observer else None
    policy_path = observer.policy_path if (observer and observer.policy_path.exists()) else None
    oversample = _estimate_oversample_factor(observer)

    queries_run: list[str] = []
    total_raw_saved = 0
    rounds_used = 0
    last_records: list[dict[str, Any]] = []
    last_summary: dict[str, Any] = {}

    for round_idx in range(config.max_rounds):
        rounds_used = round_idx + 1
        current_kept = sum(1 for r in last_records if r.get("decision") == "keep")
        deficit = config.target - current_kept
        if deficit <= 0:
            break

        # Adaptive scrape budget for this round
        if round_idx == 0:
            round_budget = max(config.target + 4, int(math.ceil(config.target * oversample)))
        else:
            observed_rate = max(0.20, current_kept / max(1, total_raw_saved))
            round_budget = max(deficit + 4, int(math.ceil((deficit / observed_rate) * 1.25)))

        round_queries = expand_topic_queries(
            config.topic,
            round_idx,
            extra_queries=config.extra_queries,
        )
        per_query_target = max(1, math.ceil(round_budget / max(1, len(round_queries))))
        print(
            f"\n[Round {rounds_used}/{config.max_rounds}] Scraping ~{round_budget} raw candidates "
            f"for '{config.topic}' across {len(round_queries)} sub-queries "
            f"(need {deficit} more clean images)..."
        )

        round_new = 0
        for q in round_queries:
            if round_new >= round_budget:
                break
            queries_run.append(q)
            ask_n = min(per_query_target, round_budget - round_new)
            s_cfg = scraper.ScrapeConfig(
                query=q,
                count=ask_n,
                directory=raw_dir,
                concurrency=config.concurrency,
                source=config.source,
                min_width=int((recipe.get("technical") or {}).get("min_dimension", 256)),
                min_height=int((recipe.get("technical") or {}).get("min_dimension", 256)),
                convert_to=config.convert_to,
                max_resize=config.max_resize,
                policy_path=policy_path,
                cc_only=config.cc_only,
                verbose=config.verbose,
            )
            s_stats = asyncio.run(scraper.scrape_images_async(s_cfg))
            round_new += s_stats.saved
            total_raw_saved += s_stats.saved

        if round_new == 0 and round_idx > 0:
            print("No additional unique raw images could be fetched; finishing with collected pool.")
            break

        # Evaluate accumulated raw pool (disable max_keep on intermediate rounds so we see true yield)
        is_final_possible = round_idx == config.max_rounds - 1
        eval_cfg = evaluate.EvalConfig(
            input_dir=raw_dir,
            query=config.topic,
            output_dir=eval_dir,
            use_semantic=config.use_semantic,
            use_observer=config.use_observer,
            observer_dir=config.observer_dir,
            max_keep=config.target if is_final_possible else None,
            generate_report=True,
            verbose=config.verbose,
        )
        if recipe:
            apply_recipe_to_config(eval_cfg, recipe, cli_overrides={"query", "use_semantic"})
        eval_cfg.semantic.device = config.device
        eval_cfg.compliance.require_allowed_license = config.cc_only
        eval_cfg.compliance.blur_faces = config.blur_pii
        # Only cap to exact target after we know we met it or on final round
        eval_cfg.max_keep = None

        print(f"[Round {rounds_used}/{config.max_rounds}] Evaluating quality with recipe '{recipe_path.name}'...")
        last_records, last_summary = evaluate.evaluate_dataset(eval_cfg)
        kept_now = sum(1 for r in last_records if r.get("decision") == "keep")
        print(
            f"[Round {rounds_used}/{config.max_rounds}] Pool status: "
            f"kept={kept_now}/{config.target} | total_raw={len(last_records)} | "
            f"dupes={last_summary.get('near_duplicates', 0)} | "
            f"avg_quality={last_summary.get('avg_quality_score', 0):.1f}/100"
        )
        if kept_now >= config.target:
            break

    # Final diversity-balanced selection down to exact --target if we exceeded it!
    kept_records = [r for r in last_records if r.get("decision") == "keep"]
    if len(kept_records) > config.target:
        # Re-run fast diversity selection on kept records using quality score + visual cluster balance
        kept_records.sort(key=lambda r: float(r.get("quality_score") or 0.0), reverse=True)
        # If visual clusters or 2D embedding coordinates exist, balance across spatial quadrants/bins!
        if any(r.get("embed_x") is not None for r in kept_records):
            bins: dict[tuple[int, int], list[dict[str, Any]]] = {}
            grid_k = max(2, min(5, int(math.sqrt(config.target))))
            for rec in kept_records:
                bx = min(grid_k - 1, max(0, int(float(rec.get("embed_x") or 0.5) * grid_k)))
                by = min(grid_k - 1, max(0, int(float(rec.get("embed_y") or 0.5) * grid_k)))
                bins.setdefault((bx, by), []).append(rec)
            bin_order = sorted(
                bins.keys(),
                key=lambda k: float(bins[k][0].get("quality_score") or 0.0),
                reverse=True,
            )
            chosen: list[dict[str, Any]] = []
            depth = 0
            while len(chosen) < config.target:
                picked = False
                for key in bin_order:
                    if depth < len(bins[key]):
                        chosen.append(bins[key][depth])
                        picked = True
                        if len(chosen) >= config.target:
                            break
                if not picked:
                    break
                depth += 1
            kept_records = chosen
        else:
            kept_records = kept_records[: config.target]

    export_info = export_training_dataset(
        kept_records,
        dataset_dir=dataset_dir,
        topic=config.topic,
        task=config.task,
        split_ratios=config.split_ratios,
        no_split=config.no_split,
        blur_pii=config.blur_pii,
        seed=config.seed,
    )

    total_wall_s = round(time.perf_counter() - t0, 2)
    card_path = write_dataset_card(
        root_dir / "dataset_card.md",
        config=config,
        rounds_used=rounds_used,
        queries_run=queries_run,
        raw_downloaded=total_raw_saved,
        eval_summary=last_summary,
        export_info=export_info,
        kept_records=kept_records,
        total_wall_s=total_wall_s,
    )

    dashboard_path: Path | None = None
    if observer is not None:
        m = observer.compute_efficiency_metrics()
        dashboard_path = generate_efficiency_dashboard(m, root_dir / "efficiency_dashboard.html")

    return {
        "topic": config.topic,
        "task": config.task,
        "root_dir": str(root_dir),
        "dataset_dir": export_info["dataset_dir"],
        "data_yaml": export_info["data_yaml"],
        "dataset_card": str(card_path),
        "report_html": str(eval_dir / "report.html"),
        "efficiency_dashboard": str(dashboard_path) if dashboard_path else None,
        "target": config.target,
        "kept": len(kept_records),
        "raw_downloaded": total_raw_saved,
        "rounds_used": rounds_used,
        "split_counts": export_info["split_counts"],
        "total_wall_s": total_wall_s,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Give a topic -> automatically scrape, evaluate, deduplicate, split, and export a training-ready dataset."
    )
    parser.add_argument(
        "topic",
        nargs="+",
        help="Target topic/class to build a dataset for (e.g. 'solar panels', 'strawberry leaf')",
    )
    parser.add_argument(
        "-n",
        "--target",
        type=scraper.parse_positive_int,
        default=100,
        help="Desired number of clean, high-quality images in the final dataset (default: 100)",
    )
    parser.add_argument(
        "--task",
        choices=("general", "classification", "object_detection"),
        default="general",
        help="Training task layout & curation preset (default: general)",
    )
    parser.add_argument(
        "-o",
        "--output",
        dest="output_dir",
        type=Path,
        default=None,
        help="Output workspace directory (default: ./datasets/<topic>)",
    )
    parser.add_argument(
        "--config",
        dest="recipe_path",
        type=Path,
        default=None,
        help="Optional custom YAML curation recipe (overrides --task preset)",
    )
    parser.add_argument(
        "--extra-queries",
        type=str,
        default="",
        help="Optional comma-separated synonym queries to broaden diversity",
    )
    parser.add_argument(
        "-s",
        "--source",
        type=str,
        default="auto",
        help="Image search source(s): auto, bing, openverse, wikimedia (default: auto)",
    )
    parser.add_argument(
        "-t",
        "--concurrency",
        type=scraper.parse_positive_int,
        default=20,
        help="Concurrent async downloads (default: 20)",
    )
    parser.add_argument(
        "--max-rounds",
        type=scraper.parse_positive_int,
        default=3,
        help="Max adaptive scrape+evaluate refill rounds to hit --target (default: 3)",
    )
    parser.add_argument(
        "--split",
        type=parse_split_spec,
        default=(0.8, 0.1, 0.1),
        help="Train/val/test split ratio, e.g. 80/10/10 (default: 80/10/10)",
    )
    parser.add_argument(
        "--no-split",
        action="store_true",
        help="Export all kept images without train/val/test splitting",
    )
    parser.add_argument(
        "--convert",
        choices=("jpg", "png", "webp"),
        default="jpg",
        help="Uniform image format for training (default: jpg)",
    )
    parser.add_argument(
        "--resize",
        type=scraper.parse_resize_spec,
        default=(1024, 1024),
        help="Max WxH resize preserving aspect ratio (default: 1024x1024)",
    )
    parser.add_argument(
        "--no-semantic",
        action="store_true",
        help="Fast CPU-only evaluation mode (skip SigLIP)",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Device for SigLIP / YOLO-World inference (default: auto)",
    )
    parser.add_argument(
        "--cc-only",
        action="store_true",
        help="Strict Creative Commons / open-license mode (Openverse + Wikimedia with license allowlist)",
    )
    parser.add_argument(
        "--blur-pii",
        action="store_true",
        help="Blur detected human faces in exported training splits (raw originals stay untouched)",
    )
    parser.add_argument(
        "--observer-dir",
        type=Path,
        default=DEFAULT_OBSERVER_DIR,
        help=f"Observer memory directory (default: {DEFAULT_OBSERVER_DIR})",
    )
    parser.add_argument(
        "--no-observer",
        action="store_true",
        help="Disable Quality Observer memory & policy feedback",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    ns = build_parser().parse_args(argv)
    topic = " ".join(ns.topic).strip()
    if not topic:
        print("Error: topic cannot be empty.", file=sys.stderr)
        return 1

    logging.basicConfig(
        level=logging.DEBUG if ns.verbose else logging.WARNING,
        format="%(levelname)s [%(name)s]: %(message)s",
        stream=sys.stderr,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    extra = tuple(q.strip() for q in (ns.extra_queries or "").split(",") if q.strip())
    cfg = BuildConfig(
        topic=topic,
        target=ns.target,
        task=ns.task,
        output_dir=ns.output_dir,
        recipe_path=ns.recipe_path,
        extra_queries=extra,
        source=ns.source,
        concurrency=ns.concurrency,
        convert_to=ns.convert,
        max_resize=ns.resize,
        max_rounds=ns.max_rounds,
        split_ratios=ns.split,
        no_split=ns.no_split,
        use_semantic=not ns.no_semantic,
        device=ns.device,
        cc_only=ns.cc_only,
        blur_pii=ns.blur_pii,
        observer_dir=ns.observer_dir,
        use_observer=not ns.no_observer,
        verbose=ns.verbose,
    )

    try:
        result = build_dataset(cfg)
    except KeyboardInterrupt:
        print("\nBuild interrupted by user.", file=sys.stderr)
        return 130

    splits = result["split_counts"]
    print(
        f"\n=== Dataset Ready: '{result['topic']}' ({result['task']}) ===\n"
        f"Kept: {result['kept']}/{result['target']} clean images "
        f"(train={splits.get('train', 0)}, val={splits.get('val', 0)}, test={splits.get('test', 0)})\n"
        f"Raw scraped: {result['raw_downloaded']} across {result['rounds_used']} round(s) in {result['total_wall_s']}s\n"
        f"Training folder: {result['dataset_dir']}\n"
        f"Dataset card:    {result['dataset_card']}\n"
        f"Audit report:    {result['report_html']}"
    )
    if result.get("data_yaml"):
        print(f"YOLO data.yaml:  {result['data_yaml']}")
    if result.get("efficiency_dashboard"):
        print(f"Efficiency UI:   {result['efficiency_dashboard']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
