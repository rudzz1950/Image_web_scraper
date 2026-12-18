"""Submit a topic-to-dataset job to RabbitMQ + Redis and stream live progress.

Supports two modes:
1. Production distributed mode (RabbitMQ + Redis):
     python -m distributed.submit "solar panels" --target 200 --task classification
2. Zero-Docker local multi-worker simulation (--local-sim):
     python -m distributed.submit "solar panels" --target 10 --local-sim
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import build_dataset
import scraper
from curator.observer import DEFAULT_OBSERVER_DIR, QualityObserver
from distributed.broker import InMemoryBroker, MessageBroker, RabbitMQBroker
from distributed.config import DistributedConfig, RoutingKeys
from distributed.state import InMemoryStateStore, RedisStateStore, StateStore
from distributed.workers import FinalizeWorker, GPUWorker, ScrapeWorker, TechnicalWorker

logger = logging.getLogger("distributed.submit")


def submit_job(
    broker: MessageBroker,
    state: StateStore,
    *,
    topic: str,
    target: int = 100,
    task: str = "general",
    output_dir: Path | None = None,
    recipe_path: Path | None = None,
    extra_queries: Sequence[str] = (),
    source: str = "auto",
    max_rounds: int = 3,
    split_ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    no_split: bool = False,
    convert_to: str = "jpg",
    max_resize: tuple[int, int] = (1024, 1024),
    use_semantic: bool = True,
    observer_dir: Path = DEFAULT_OBSERVER_DIR,
    use_observer: bool = True,
) -> str:
    """Create job state in Redis, sync live policy, and enqueue Round-1 scrape messages."""
    job_id = f"{scraper.sanitize_filename(topic, max_length=20)}_{uuid.uuid4().hex[:8]}"
    root_dir = output_dir or (Path("datasets") / scraper.sanitize_filename(topic, max_length=48))
    raw_dir = root_dir / "raw"
    eval_dir = root_dir / "eval"
    dataset_dir = root_dir / "dataset"
    raw_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    # Sync latest learned Observer policy into Redis before scraping starts
    observer = QualityObserver(observer_dir) if use_observer else None
    if observer is not None and observer.policy_path.exists():
        state.sync_policy_from_file(observer.policy_path)

    oversample = build_dataset._estimate_oversample_factor(observer)
    round_budget = max(target + 4, int(math.ceil(target * oversample)))
    round_queries = build_dataset.expand_topic_queries(topic, 0, extra_queries=extra_queries)
    per_q = max(1, math.ceil(round_budget / max(1, len(round_queries))))

    resolved_recipe = recipe_path or build_dataset.TASK_TO_RECIPE.get(task)
    min_dim = 256
    if resolved_recipe and resolved_recipe.exists():
        from curator.recipes import load_recipe_yaml

        r_data = load_recipe_yaml(resolved_recipe)
        min_dim = int((r_data.get("technical") or {}).get("min_dimension", 256))

    meta = {
        "job_id": job_id,
        "topic": topic,
        "task": task,
        "target": target,
        "output_dir": str(root_dir),
        "raw_dir": str(raw_dir),
        "eval_dir": str(eval_dir),
        "dataset_dir": str(dataset_dir),
        "recipe_path": str(resolved_recipe) if resolved_recipe else None,
        "source": source,
        "round": 0,
        "max_rounds": max_rounds,
        "split_ratios": list(split_ratios),
        "no_split": no_split,
        "convert_to": convert_to,
        "max_resize": list(max_resize),
        "use_semantic": use_semantic,
        "observer_dir": str(observer_dir),
        "use_observer": use_observer,
        "queries_run": round_queries,
        "status": "running",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "started_ts": time.time(),
    }
    state.create_job(job_id, meta)
    state.add_inflight(job_id, len(round_queries))
    state.incr_stat(job_id, "queries_enqueued", len(round_queries))

    for q in round_queries:
        broker.publish(
            RoutingKeys.SCRAPE,
            {
                "job_id": job_id,
                "round_idx": 0,
                "topic": topic,
                "query": q,
                "count": per_q,
                "raw_dir": str(raw_dir),
                "source": source,
                "min_dim": min_dim,
                "convert_to": convert_to,
                "max_resize": list(max_resize),
            },
        )
    return job_id


def wait_for_job(
    state: StateStore,
    job_id: str,
    *,
    poll_interval_s: float = 0.5,
    timeout_s: float = 3600.0,
    quiet: bool = False,
) -> dict[str, Any]:
    """Poll Redis live job counters until `status == completed` and return final result."""
    t_start = time.time()
    last_line = ""
    while True:
        meta = state.get_job_meta(job_id)
        stats = state.get_stats(job_id)
        inflight = state.get_inflight(job_id)
        status = meta.get("status", "unknown")

        line = (
            f"[{job_id}] status={status} | round={int(meta.get('round', 0)) + 1} | "
            f"scraped={stats.get('scraped', 0)} | tech={stats.get('tech_passed', 0)} | "
            f"early_exit={stats.get('early_exit', 0)} | gpu={stats.get('gpu_scored', 0)} "
            f"(cache={stats.get('gpu_cache_hits', 0)}) | inflight={inflight}"
        )
        if not quiet and line != last_line:
            print(line, flush=True)
            last_line = line

        if status == "completed":
            return state.get_job_result(job_id) or {"job_id": job_id, "status": "completed"}
        if status == "failed":
            raise RuntimeError(f"Distributed job {job_id} failed.")
        if time.time() - t_start > timeout_s:
            raise TimeoutError(f"Timed out waiting for job {job_id} after {timeout_s}s.")
        time.sleep(poll_interval_s)


def run_local_simulation(
    *,
    topic: str,
    target: int,
    task: str,
    output_dir: Path | None,
    use_semantic: bool,
    device: str,
    observer_dir: Path,
    extra_queries: Sequence[str] = (),
    source: str = "auto",
) -> dict[str, Any]:
    """Run the full 4-worker RabbitMQ+Redis topology locally in threads (zero Docker required)."""
    broker = InMemoryBroker()
    state = InMemoryStateStore()
    cfg = DistributedConfig()
    stop_event = threading.Event()

    threads = [
        threading.Thread(target=ScrapeWorker(broker, state, cfg).run, args=(stop_event,), daemon=True),
        threading.Thread(target=TechnicalWorker(broker, state, cfg).run, args=(stop_event,), daemon=True),
        threading.Thread(
            target=FinalizeWorker(broker, state, cfg).run, args=(stop_event,), daemon=True
        ),
    ]
    if use_semantic:
        threads.append(
            threading.Thread(
                target=GPUWorker(broker, state, cfg, device=device).run,
                args=(stop_event,),
                daemon=True,
            )
        )
    for t in threads:
        t.start()

    try:
        job_id = submit_job(
            broker,
            state,
            topic=topic,
            target=target,
            task=task,
            output_dir=output_dir,
            extra_queries=extra_queries,
            source=source,
            use_semantic=use_semantic,
            observer_dir=observer_dir,
        )
        return wait_for_job(state, job_id, poll_interval_s=0.3)
    finally:
        stop_event.set()
        for t in threads:
            t.join(timeout=2.0)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Submit a distributed topic-to-dataset job via RabbitMQ + Redis."
    )
    parser.add_argument("topic", nargs="+", help="Target topic/class name")
    parser.add_argument("-n", "--target", type=scraper.parse_positive_int, default=100)
    parser.add_argument(
        "--task",
        choices=("general", "classification", "object_detection"),
        default="general",
    )
    parser.add_argument("-o", "--output", dest="output_dir", type=Path, default=None)
    parser.add_argument("--config", dest="recipe_path", type=Path, default=None)
    parser.add_argument("--extra-queries", type=str, default="")
    parser.add_argument("-s", "--source", type=str, default="auto")
    parser.add_argument("--no-semantic", action="store_true")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--observer-dir", type=Path, default=DEFAULT_OBSERVER_DIR)
    parser.add_argument("--rabbitmq-url", default=DistributedConfig.rabbitmq_url)
    parser.add_argument("--redis-url", default=DistributedConfig.redis_url)
    parser.add_argument("--no-wait", action="store_true", help="Submit and exit without watching progress")
    parser.add_argument(
        "--local-sim",
        action="store_true",
        help="Run all 4 workers locally with in-memory broker/state (no Docker required)",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s [%(name)s]: %(message)s",
        stream=sys.stderr,
    )
    topic = " ".join(args.topic).strip()
    extra = tuple(q.strip() for q in (args.extra_queries or "").split(",") if q.strip())

    if args.local_sim:
        result = run_local_simulation(
            topic=topic,
            target=args.target,
            task=args.task,
            output_dir=args.output_dir,
            use_semantic=not args.no_semantic,
            device=args.device,
            observer_dir=args.observer_dir,
            extra_queries=extra,
            source=args.source,
        )
        print(f"\nLocal distributed simulation complete: {result}")
        return 0

    broker = RabbitMQBroker(args.rabbitmq_url)
    state = RedisStateStore(args.redis_url)
    try:
        job_id = submit_job(
            broker,
            state,
            topic=topic,
            target=args.target,
            task=args.task,
            output_dir=args.output_dir,
            recipe_path=args.recipe_path,
            extra_queries=extra,
            source=args.source,
            use_semantic=not args.no_semantic,
            observer_dir=args.observer_dir,
        )
        print(f"Submitted job '{job_id}' to RabbitMQ ({args.rabbitmq_url}).")
        if args.no_wait:
            return 0
        result = wait_for_job(state, job_id)
        print(f"\nDistributed dataset ready: {result}")
    finally:
        broker.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
