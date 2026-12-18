"""Connection settings, exchange/queue topology, and routing keys for RabbitMQ + Redis."""

from __future__ import annotations

import os
from dataclasses import dataclass


class Exchanges:
    MAIN = "curator.events"
    RETRY = "curator.retry"
    DLX = "curator.dlx"


class Queues:
    SCRAPE = "q.scrape.queries"
    TECHNICAL = "q.eval.technical"
    GPU = "q.eval.gpu"
    FINALIZE = "q.observer.finalize"
    RETRY_1S = "q.retry.1s"
    RETRY_5S = "q.retry.5s"
    RETRY_30S = "q.retry.30s"
    DLQ = "q.dlq"


# Tiered fixed-TTL retry queues eliminate RabbitMQ per-message TTL head-of-line blocking.
RETRY_TIERS: tuple[tuple[str, int], ...] = (
    (Queues.RETRY_1S, 1_000),
    (Queues.RETRY_5S, 5_000),
    (Queues.RETRY_30S, 30_000),
)


class RoutingKeys:
    SCRAPE = "scrape.query"
    TECHNICAL = "eval.technical"
    GPU = "eval.gpu"
    FINALIZE = "observer.finalize"


QUEUE_BINDINGS: tuple[tuple[str, str], ...] = (
    (Queues.SCRAPE, RoutingKeys.SCRAPE),
    (Queues.TECHNICAL, RoutingKeys.TECHNICAL),
    (Queues.GPU, RoutingKeys.GPU),
    (Queues.FINALIZE, RoutingKeys.FINALIZE),
)


@dataclass
class DistributedConfig:
    """Runtime settings for connecting workers and job submitters to RabbitMQ & Redis."""

    rabbitmq_url: str = os.environ.get("RABBITMQ_URL", "amqp://guest:guest@localhost:5672/%2F")
    redis_url: str = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
    s3_bucket: str = os.environ.get("S3_BUCKET", "")
    s3_endpoint_url: str = os.environ.get("S3_ENDPOINT_URL", "")
    s3_prefix: str = os.environ.get("S3_PREFIX", "curator")
    max_retries: int = 3
    gpu_batch_size: int = 16
    gpu_batch_wait_ms: int = 150
    embedding_cache_ttl_s: int = 7 * 24 * 3600
    job_ttl_s: int = 24 * 3600
    provider_rps_limit: int = 4  # polite shared requests/sec per search provider
