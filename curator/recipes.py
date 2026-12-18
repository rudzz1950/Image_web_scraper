"""Data-Juicer-inspired YAML curation recipe loader and exporter."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml


def load_recipe_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML curation recipe file and return its normalized dictionary."""
    if not path.exists():
        raise FileNotFoundError(f"Recipe YAML not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Recipe YAML must be a mapping at top level: {path}")
    return raw


def apply_recipe_to_config(config: Any, recipe: dict[str, Any], *, cli_overrides: set[str] | None = None) -> Any:
    """Apply YAML recipe values onto an EvalConfig without overwriting explicit CLI flags.

    *cli_overrides* contains argparse dest names explicitly passed on the command line.
    """
    overrides = cli_overrides or set()

    # Top-level triage / pipeline keys
    top_map = {
        "query": "query",
        "max_keep": "max_keep",
        "min_quality_keep": "min_quality_keep",
        "min_quality_review": "min_quality_review",
        "use_semantic": "use_semantic",
        "observer_weight": "observer_weight",
        "workers": "workers",
        "export_mode": "export_mode",
        "flat_export": "flat_export",
    }
    for yaml_key, attr in top_map.items():
        if yaml_key in recipe and recipe[yaml_key] is not None and attr not in overrides:
            setattr(config, attr, recipe[yaml_key])

    # Technical section
    tech_sec = recipe.get("technical") or {}
    if isinstance(tech_sec, dict):
        tech_cli_map = {
            "min_dimension": "min_dim",
            "target_dimension": "target_dimension",
            "max_aspect_ratio": "max_aspect",
            "min_sharpness": "min_sharpness",
            "min_information": "min_information",
            "min_luma": "min_luma",
            "max_luma": "max_luma",
            "min_jpeg_bpp": "min_jpeg_bpp",
            "reject_grayscale": "reject_grayscale",
        }
        for key, cli_dest in tech_cli_map.items():
            if key in tech_sec and tech_sec[key] is not None and cli_dest not in overrides:
                if hasattr(config.technical, key):
                    setattr(config.technical, key, tech_sec[key])

    # Semantic section
    sem_sec = recipe.get("semantic") or {}
    if isinstance(sem_sec, dict):
        sem_cli_map = {
            "model_id": "model",
            "device": "device",
            "batch_size": "batch_size",
            "dedupe_threshold": "dedupe_threshold",
            "phash_threshold": "phash_threshold",
            "min_relevance": "min_relevance",
            "max_junk_prob": "max_junk_prob",
            "outlier_z": "outlier_z",
            "min_knn_similarity": "min_knn_similarity",
        }
        for key, cli_dest in sem_cli_map.items():
            if key in sem_sec and sem_sec[key] is not None and cli_dest not in overrides:
                if hasattr(config.semantic, key):
                    setattr(config.semantic, key, sem_sec[key])

    # Dedicated watermark/text & YOLO-World object presence section
    det_sec = recipe.get("detectors") or {}
    if isinstance(det_sec, dict) and hasattr(config, "detectors"):
        det_cli_map = {
            "enable_text_watermark": "no_text_watermark",
            "max_text_watermark_score": "max_watermark_score",
            "enable_object_check": "check_objects",
            "yolo_model": "yolo_model",
            "object_classes": "object_classes",
            "object_conf": "object_conf",
            "min_box_area": "min_box_area",
            "max_box_area": "max_box_area",
        }
        for key, cli_dest in det_cli_map.items():
            if key in det_sec and det_sec[key] is not None and cli_dest not in overrides:
                if hasattr(config.detectors, key):
                    val = det_sec[key]
                    if key == "object_classes" and isinstance(val, list):
                        val = tuple(str(x) for x in val)
                    setattr(config.detectors, key, val)

    # Compliance & safety section
    comp_sec = recipe.get("compliance") or {}
    if isinstance(comp_sec, dict) and hasattr(config, "compliance"):
        comp_cli_map = {
            "enable_safety_filter": "no_safety_filter",
            "max_unsafe_prob": "max_unsafe_prob",
            "require_allowed_license": "require_license",
            "allowed_licenses": "allowed_licenses",
            "blur_faces": "blur_pii",
        }
        for key, cli_dest in comp_cli_map.items():
            if key in comp_sec and comp_sec[key] is not None and cli_dest not in overrides:
                if hasattr(config.compliance, key):
                    val = comp_sec[key]
                    if key == "allowed_licenses" and isinstance(val, list):
                        val = tuple(str(x) for x in val)
                    setattr(config.compliance, key, val)

    return config


def dump_config_to_yaml(config: Any, output_path: Path) -> Path:
    """Serialize an EvalConfig into a reusable YAML curation recipe file."""
    data: dict[str, Any] = {
        "name": output_path.stem,
        "query": config.query,
        "max_keep": config.max_keep,
        "min_quality_keep": config.min_quality_keep,
        "min_quality_review": config.min_quality_review,
        "use_semantic": config.use_semantic,
        "observer_weight": config.observer_weight,
        "technical": asdict(config.technical),
        "semantic": asdict(config.semantic),
    }
    if hasattr(config, "detectors"):
        det = asdict(config.detectors)
        if isinstance(det.get("object_classes"), tuple):
            det["object_classes"] = list(det["object_classes"])
        data["detectors"] = det
    if hasattr(config, "compliance"):
        comp = asdict(config.compliance)
        if isinstance(comp.get("allowed_licenses"), tuple):
            comp["allowed_licenses"] = list(comp["allowed_licenses"])
        data["compliance"] = comp

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        yaml.safe_dump(data, sort_keys=False, default_flow_style=False),
        encoding="utf-8",
    )
    return output_path
