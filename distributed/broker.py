"""Production RabbitMQ message broker (pika) with complete ACK / NACK, tiered retries & micro-batching.

Guarantees implemented:
1. Publisher Confirms (`confirm_delivery()` + `mandatory=True`): verifies broker persistence.
2. Manual Consumer ACK (`auto_ack=False`): messages are ACKed only after `handler()` succeeds.
3. Poison-Pill Immediate NACK (`requeue=False` -> `curator.dlx` -> `q.dlq`): malformed JSON,
   schema/key errors, missing files, or `NonRetryableError` bypass retries immediately.
4. Tiered Fixed-TTL Retry Queues (`q.retry.1s`, `q.retry.5s`, `q.retry.30s`): eliminates
   RabbitMQ per-message TTL head-of-line blocking AND avoids blocking `time.sleep()` in workers.
5. True Micro-Batch Consumption (`consume_batch`): drains up to `batch_size` queued deliveries
   within `batch_wait_ms` so GPU workers run a single batched CUDA forward pass per batch and
   individually ACK/retry/NACK each item cleanly.
6. `on_dead_letter(payload, exc)` hook + DLQ `inspect_dlq` / `replay_dlq` / `purge_dlq`.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from abc import ABC, abstractmethod
from typing import Any, Callable, Sequence

from distributed.config import QUEUE_BINDINGS, RETRY_TIERS, Exchanges, Queues

logger = logging.getLogger("distributed.broker")

MessageHandler = Callable[[dict[str, Any]], None]
BatchHandler = Callable[[Sequence[dict[str, Any]]], list[Exception | None]]
DeadLetterCallback = Callable[[dict[str, Any] | None, Exception], None]


class NonRetryableError(Exception):
    """Raise from a worker handler to NACK straight to q.dlq without retrying."""


POISON_PILL_ERRORS: tuple[type[BaseException], ...] = (
    NonRetryableError,
    json.JSONDecodeError,
    UnicodeDecodeError,
    KeyError,
    ValueError,
    FileNotFoundError,
)


def select_retry_tier(retry_attempt_idx: int) -> tuple[str, int]:
    """Select the fixed-TTL retry queue (0 -> 1s, 1 -> 5s, >=2 -> 30s)."""
    idx = max(0, min(retry_attempt_idx, len(RETRY_TIERS) - 1))
    return RETRY_TIERS[idx]


class MessageBroker(ABC):
    """Abstract publish/consume broker interface for distributed pipeline workers."""

    @abstractmethod
    def declare_topology(self) -> None:
        """Declare main, tiered-retry, and dead-letter exchanges and durable queues."""

    @abstractmethod
    def publish(
        self,
        routing_key: str,
        payload: dict[str, Any],
        *,
        headers: dict[str, Any] | None = None,
    ) -> None:
        """Publish a persistent JSON payload to the main topic exchange (with broker confirm)."""

    @abstractmethod
    def publish_retry(
        self,
        routing_key: str,
        payload: dict[str, Any],
        *,
        retry_attempt_idx: int,
        headers: dict[str, Any] | None = None,
    ) -> str:
        """Publish a failed message to the matching fixed-TTL retry tier queue; returns queue name."""

    @abstractmethod
    def consume(
        self,
        queue_name: str,
        handler: MessageHandler,
        *,
        prefetch: int = 1,
        max_retries: int = 3,
        on_dead_letter: DeadLetterCallback | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        """Consume messages one-by-one with manual ACK, tiered TTL retries, and poison-pill NACK."""

    @abstractmethod
    def consume_batch(
        self,
        queue_name: str,
        batch_handler: BatchHandler,
        *,
        batch_size: int = 16,
        batch_wait_ms: int = 150,
        max_retries: int = 3,
        on_dead_letter: DeadLetterCallback | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        """Drain up to *batch_size* messages within *batch_wait_ms* for true GPU micro-batching.

        *batch_handler* receives the list of valid payloads and returns a list of length N where
        element `i` is `None` on success or an `Exception` if item `i` failed.
        """

    @abstractmethod
    def inspect_dlq(self, limit: int = 20) -> list[dict[str, Any]]: ...

    @abstractmethod
    def replay_dlq(self, limit: int | None = None, *, routing_key_filter: str | None = None) -> int: ...

    @abstractmethod
    def purge_dlq(self) -> int: ...

    @abstractmethod
    def close(self) -> None: ...


class RabbitMQBroker(MessageBroker):
    """Production RabbitMQ broker built on `pika.BlockingConnection` with full ACK/NACK."""

    def __init__(self, amqp_url: str = "amqp://guest:guest@localhost:5672/%2F") -> None:
        try:
            import pika
        except ImportError as exc:
            raise ImportError(
                "The 'pika' package is required for RabbitMQBroker. "
                "Install it with: pip install pika"
            ) from exc

        self._pika = pika
        self._amqp_url = amqp_url
        params = pika.URLParameters(amqp_url)
        params.heartbeat = 60
        params.blocked_connection_timeout = 300
        self._conn = pika.BlockingConnection(params)
        self._ch = self._conn.channel()
        self._ch.confirm_delivery()
        self.declare_topology()

    def declare_topology(self) -> None:
        self._ch.exchange_declare(exchange=Exchanges.MAIN, exchange_type="topic", durable=True)
        # Headers exchange routes each failed message to its fixed-TTL tier queue while
        # preserving the original routing_key (e.g. `eval.gpu`) for dead-letter return!
        self._ch.exchange_declare(exchange=Exchanges.RETRY, exchange_type="headers", durable=True)
        self._ch.exchange_declare(exchange=Exchanges.DLX, exchange_type="topic", durable=True)

        # Dead-Letter Queue
        self._ch.queue_declare(queue=Queues.DLQ, durable=True)
        self._ch.queue_bind(queue=Queues.DLQ, exchange=Exchanges.DLX, routing_key="#")

        # Tiered Fixed-TTL Retry Queues (zero head-of-line blocking!)
        for tier_queue, ttl_ms in RETRY_TIERS:
            self._ch.queue_declare(
                queue=tier_queue,
                durable=True,
                arguments={
                    "x-message-ttl": ttl_ms,
                    "x-dead-letter-exchange": Exchanges.MAIN,
                },
            )
            self._ch.queue_bind(
                queue=tier_queue,
                exchange=Exchanges.RETRY,
                routing_key="",
                arguments={"x-match": "all", "x-retry-tier": tier_queue},
            )

        # Stage queues (NACK requeue=False -> Exchanges.DLX -> q.dlq)
        for q_name, r_key in QUEUE_BINDINGS:
            self._ch.queue_declare(
                queue=q_name,
                durable=True,
                arguments={"x-dead-letter-exchange": Exchanges.DLX},
            )
            self._ch.queue_bind(queue=q_name, exchange=Exchanges.MAIN, routing_key=r_key)

    def publish(
        self,
        routing_key: str,
        payload: dict[str, Any],
        *,
        headers: dict[str, Any] | None = None,
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        props = self._pika.BasicProperties(
            content_type="application/json",
            delivery_mode=2,
            headers=headers or {},
        )
        self._ch.basic_publish(
            exchange=Exchanges.MAIN,
            routing_key=routing_key,
            body=body,
            properties=props,
            mandatory=True,
        )

    def publish_retry(
        self,
        routing_key: str,
        payload: dict[str, Any],
        *,
        retry_attempt_idx: int,
        headers: dict[str, Any] | None = None,
    ) -> str:
        tier_queue, _ = select_retry_tier(retry_attempt_idx)
        hdrs = dict(headers or {})
        hdrs["x-retry-tier"] = tier_queue
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        props = self._pika.BasicProperties(
            content_type="application/json",
            delivery_mode=2,
            headers=hdrs,
        )
        # Preserve original routing_key; headers exchange routes strictly to matching fixed-TTL tier!
        self._ch.basic_publish(
            exchange=Exchanges.RETRY,
            routing_key=routing_key,
            body=body,
            properties=props,
            mandatory=True,
        )
        return tier_queue

    def _settle_failure(
        self,
        *,
        queue_name: str,
        routing_key: str,
        delivery_tag: int,
        payload: dict[str, Any] | None,
        headers: dict[str, Any],
        exc: Exception,
        max_retries: int,
        on_dead_letter: DeadLetterCallback | None,
    ) -> None:
        retry_count = int(headers.get("x-retry-count", 0))
        if isinstance(exc, POISON_PILL_ERRORS) or payload is None or retry_count >= max_retries:
            logger.error("NACK -> DLQ on %s (retries=%d): %s", queue_name, retry_count, exc)
            self._ch.basic_nack(delivery_tag=delivery_tag, requeue=False)
            if on_dead_letter is not None:
                self._safe_dlq_callback(on_dead_letter, payload, exc)
            return

        headers["x-retry-count"] = retry_count + 1
        headers["x-last-error"] = str(exc)[:300]
        headers["x-origin-queue"] = queue_name
        tier_q = self.publish_retry(
            routing_key,
            payload,
            retry_attempt_idx=retry_count,
            headers=headers,
        )
        logger.warning(
            "Transient error on %s -> routed to %s (attempt %d/%d): %s",
            queue_name,
            tier_q,
            retry_count + 1,
            max_retries,
            exc,
        )
        self._ch.basic_ack(delivery_tag=delivery_tag)

    def consume(
        self,
        queue_name: str,
        handler: MessageHandler,
        *,
        prefetch: int = 1,
        max_retries: int = 3,
        on_dead_letter: DeadLetterCallback | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        self._ch.basic_qos(prefetch_count=max(1, prefetch))
        logger.info("Consuming RabbitMQ queue '%s' (prefetch=%d)...", queue_name, prefetch)

        for method, properties, body in self._ch.consume(queue_name, inactivity_timeout=1.0):
            if stop_event is not None and stop_event.is_set():
                break
            if method is None:
                continue

            headers = dict(getattr(properties, "headers", None) or {})
            payload: dict[str, Any] | None = None
            try:
                payload = json.loads(body.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise NonRetryableError(f"Expected JSON object payload, got {type(payload).__name__}")
                handler(payload)
                self._ch.basic_ack(delivery_tag=method.delivery_tag)
            except Exception as exc:
                self._settle_failure(
                    queue_name=queue_name,
                    routing_key=method.routing_key,
                    delivery_tag=method.delivery_tag,
                    payload=payload,
                    headers=headers,
                    exc=exc,
                    max_retries=max_retries,
                    on_dead_letter=on_dead_letter,
                )

        self._ch.cancel()

    def consume_batch(
        self,
        queue_name: str,
        batch_handler: BatchHandler,
        *,
        batch_size: int = 16,
        batch_wait_ms: int = 150,
        max_retries: int = 3,
        on_dead_letter: DeadLetterCallback | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        self._ch.basic_qos(prefetch_count=max(1, batch_size * 2))
        logger.info(
            "Batch-consuming RabbitMQ queue '%s' (batch_size=%d, wait=%dms)...",
            queue_name,
            batch_size,
            batch_wait_ms,
        )

        wait_s = max(0.01, batch_wait_ms / 1000.0)
        pending: list[tuple[Any, dict[str, Any], dict[str, Any]]] = []
        batch_start: float | None = None

        def _flush() -> None:
            nonlocal batch_start
            if not pending:
                return
            current = list(pending)
            pending.clear()
            batch_start = None
            payloads = [item[2] for item in current]
            try:
                outcomes = batch_handler(payloads)
            except Exception as exc:
                outcomes = [exc] * len(current)

            for (method, headers, payload), err in zip(current, outcomes):
                if err is None:
                    self._ch.basic_ack(delivery_tag=method.delivery_tag)
                else:
                    self._settle_failure(
                        queue_name=queue_name,
                        routing_key=method.routing_key,
                        delivery_tag=method.delivery_tag,
                        payload=payload,
                        headers=headers,
                        exc=err,
                        max_retries=max_retries,
                        on_dead_letter=on_dead_letter,
                    )

        for method, properties, body in self._ch.consume(queue_name, inactivity_timeout=wait_s):
            if stop_event is not None and stop_event.is_set():
                _flush()
                break
            if method is None:
                _flush()
                continue

            headers = dict(getattr(properties, "headers", None) or {})
            try:
                payload = json.loads(body.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise NonRetryableError("Payload must be a JSON object")
            except Exception as exc:
                self._settle_failure(
                    queue_name=queue_name,
                    routing_key=method.routing_key,
                    delivery_tag=method.delivery_tag,
                    payload=None,
                    headers=headers,
                    exc=exc,
                    max_retries=max_retries,
                    on_dead_letter=on_dead_letter,
                )
                continue

            if batch_start is None:
                batch_start = time.monotonic()
            pending.append((method, headers, payload))
            if len(pending) >= batch_size or (time.monotonic() - batch_start) >= wait_s:
                _flush()

        _flush()
        self._ch.cancel()

    def inspect_dlq(self, limit: int = 20) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        tags: list[int] = []
        for _ in range(max(0, limit)):
            method, properties, body = self._ch.basic_get(queue=Queues.DLQ, auto_ack=False)
            if method is None:
                break
            tags.append(method.delivery_tag)
            headers = dict(getattr(properties, "headers", None) or {})
            try:
                decoded: Any = json.loads(body.decode("utf-8"))
            except Exception:
                decoded = body.decode("utf-8", errors="replace")
            items.append(
                {
                    "routing_key": method.routing_key,
                    "retry_count": int(headers.get("x-retry-count", 0)),
                    "last_error": headers.get("x-last-error", ""),
                    "origin_queue": headers.get("x-origin-queue", ""),
                    "payload": decoded,
                }
            )
        for tag in reversed(tags):
            self._ch.basic_nack(delivery_tag=tag, requeue=True)
        return items

    def replay_dlq(self, limit: int | None = None, *, routing_key_filter: str | None = None) -> int:
        replayed = 0
        skipped_tags: list[int] = []
        while limit is None or replayed < limit:
            method, properties, body = self._ch.basic_get(queue=Queues.DLQ, auto_ack=False)
            if method is None:
                break
            if routing_key_filter and method.routing_key != routing_key_filter:
                skipped_tags.append(method.delivery_tag)
                continue
            try:
                payload = json.loads(body.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("Non-dict DLQ payload")
            except Exception:
                skipped_tags.append(method.delivery_tag)
                continue

            headers = dict(getattr(properties, "headers", None) or {})
            headers["x-retry-count"] = 0
            headers["x-replayed"] = True
            self.publish(method.routing_key, payload, headers=headers)
            self._ch.basic_ack(delivery_tag=method.delivery_tag)
            replayed += 1

        for tag in reversed(skipped_tags):
            self._ch.basic_nack(delivery_tag=tag, requeue=True)
        return replayed

    def purge_dlq(self) -> int:
        res = self._ch.queue_purge(queue=Queues.DLQ)
        return int(res.method.message_count)

    @staticmethod
    def _safe_dlq_callback(cb: DeadLetterCallback, payload: dict[str, Any] | None, exc: Exception) -> None:
        try:
            cb(payload, exc)
        except Exception as cb_exc:
            logger.exception("on_dead_letter callback failed: %s", cb_exc)

    def close(self) -> None:
        try:
            if self._conn and self._conn.is_open:
                self._conn.close()
        except Exception:
            pass


class InMemoryBroker(MessageBroker):
    """Thread-safe in-memory broker mirroring tiered TTL retries, batching, and DLQ APIs."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._queues: dict[str, queue.Queue[tuple[str, bytes, dict[str, Any]]]] = {}
        self._bindings: dict[str, list[str]] = {}
        self.dlq_messages: list[dict[str, Any]] = []
        self.retry_tiers_used: list[str] = []
        self.retry_dispatches: int = 0
        self.ack_count: int = 0
        self.nack_count: int = 0
        self.batch_sizes_seen: list[int] = []
        self.declare_topology()

    def declare_topology(self) -> None:
        self._queues.setdefault(Queues.DLQ, queue.Queue())
        for tier_q, _ in RETRY_TIERS:
            self._queues.setdefault(tier_q, queue.Queue())
        for q_name, r_key in QUEUE_BINDINGS:
            self._queues.setdefault(q_name, queue.Queue())
            bound = self._bindings.setdefault(r_key, [])
            if q_name not in bound:
                bound.append(q_name)

    def publish_raw(
        self,
        routing_key: str,
        raw_body: bytes,
        *,
        headers: dict[str, Any] | None = None,
    ) -> None:
        for q_name in self._bindings.get(routing_key, []):
            self._queues[q_name].put((routing_key, raw_body, dict(headers or {})))

    def publish(
        self,
        routing_key: str,
        payload: dict[str, Any],
        *,
        headers: dict[str, Any] | None = None,
    ) -> None:
        raw_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.publish_raw(routing_key, raw_body, headers=headers)

    def publish_retry(
        self,
        routing_key: str,
        payload: dict[str, Any],
        *,
        retry_attempt_idx: int,
        headers: dict[str, Any] | None = None,
    ) -> str:
        tier_queue, ttl_ms = select_retry_tier(retry_attempt_idx)
        with self._lock:
            self.retry_dispatches += 1
            self.retry_tiers_used.append(tier_queue)
        sim_delay_s = min(0.04, max(0.005, ttl_ms / 10000.0))
        hdrs = dict(headers or {})
        hdrs["x-retry-tier"] = tier_queue

        def _republish() -> None:
            self.publish(routing_key, payload, headers=hdrs)

        timer = threading.Timer(sim_delay_s, _republish)
        timer.daemon = True
        timer.start()
        return tier_queue

    def _handle_failure(
        self,
        *,
        queue_name: str,
        routing_key: str,
        raw_body: bytes,
        payload: dict[str, Any] | None,
        headers: dict[str, Any],
        exc: Exception,
        max_retries: int,
        on_dead_letter: DeadLetterCallback | None,
    ) -> None:
        retry_count = int(headers.get("x-retry-count", 0))
        if isinstance(exc, POISON_PILL_ERRORS) or payload is None or retry_count >= max_retries:
            self._nack_to_dlq(queue_name, routing_key, raw_body, payload, headers, exc, on_dead_letter)
            return

        headers["x-retry-count"] = retry_count + 1
        headers["x-last-error"] = str(exc)
        headers["x-origin-queue"] = queue_name
        self.publish_retry(routing_key, payload, retry_attempt_idx=retry_count, headers=headers)
        with self._lock:
            self.ack_count += 1

    def consume(
        self,
        queue_name: str,
        handler: MessageHandler,
        *,
        prefetch: int = 1,
        max_retries: int = 3,
        on_dead_letter: DeadLetterCallback | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        del prefetch
        q = self._queues[queue_name]
        while stop_event is None or not stop_event.is_set():
            try:
                routing_key, raw_body, headers = q.get(timeout=0.05)
            except queue.Empty:
                continue

            payload: dict[str, Any] | None = None
            try:
                payload = json.loads(raw_body.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise NonRetryableError("Payload must be a JSON object")
                handler(payload)
                with self._lock:
                    self.ack_count += 1
            except Exception as exc:
                self._handle_failure(
                    queue_name=queue_name,
                    routing_key=routing_key,
                    raw_body=raw_body,
                    payload=payload,
                    headers=headers,
                    exc=exc,
                    max_retries=max_retries,
                    on_dead_letter=on_dead_letter,
                )
            finally:
                q.task_done()

    def consume_batch(
        self,
        queue_name: str,
        batch_handler: BatchHandler,
        *,
        batch_size: int = 16,
        batch_wait_ms: int = 150,
        max_retries: int = 3,
        on_dead_letter: DeadLetterCallback | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        q = self._queues[queue_name]
        wait_s = max(0.01, batch_wait_ms / 1000.0)

        while stop_event is None or not stop_event.is_set():
            batch: list[tuple[str, bytes, dict[str, Any], dict[str, Any]]] = []
            try:
                first = q.get(timeout=0.05)
            except queue.Empty:
                continue

            deadline = time.monotonic() + wait_s
            raw_items = [first]
            while len(raw_items) < batch_size:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                try:
                    raw_items.append(q.get(timeout=min(0.02, rem)))
                except queue.Empty:
                    break

            for routing_key, raw_body, headers in raw_items:
                try:
                    payload = json.loads(raw_body.decode("utf-8"))
                    if not isinstance(payload, dict):
                        raise NonRetryableError("Payload must be a JSON object")
                    batch.append((routing_key, raw_body, headers, payload))
                except Exception as exc:
                    self._handle_failure(
                        queue_name=queue_name,
                        routing_key=routing_key,
                        raw_body=raw_body,
                        payload=None,
                        headers=headers,
                        exc=exc,
                        max_retries=max_retries,
                        on_dead_letter=on_dead_letter,
                    )
                    q.task_done()

            if not batch:
                continue

            with self._lock:
                self.batch_sizes_seen.append(len(batch))

            payloads = [item[3] for item in batch]
            try:
                outcomes = batch_handler(payloads)
            except Exception as exc:
                outcomes = [exc] * len(batch)

            for (routing_key, raw_body, headers, payload), err in zip(batch, outcomes):
                if err is None:
                    with self._lock:
                        self.ack_count += 1
                else:
                    self._handle_failure(
                        queue_name=queue_name,
                        routing_key=routing_key,
                        raw_body=raw_body,
                        payload=payload,
                        headers=headers,
                        exc=err,
                        max_retries=max_retries,
                        on_dead_letter=on_dead_letter,
                    )
                q.task_done()

    def _nack_to_dlq(
        self,
        queue_name: str,
        routing_key: str,
        raw_body: bytes,
        payload: dict[str, Any] | None,
        headers: dict[str, Any],
        exc: Exception,
        on_dead_letter: DeadLetterCallback | None,
    ) -> None:
        entry = {
            "routing_key": routing_key,
            "origin_queue": queue_name,
            "retry_count": int(headers.get("x-retry-count", 0)),
            "last_error": str(exc),
            "payload": payload if payload is not None else raw_body.decode("utf-8", errors="replace"),
        }
        with self._lock:
            self.nack_count += 1
            self.dlq_messages.append(entry)
        if on_dead_letter is not None:
            try:
                on_dead_letter(payload, exc)
            except Exception as cb_exc:
                logger.exception("on_dead_letter callback failed: %s", cb_exc)

    def inspect_dlq(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in self.dlq_messages[:limit]]

    def replay_dlq(self, limit: int | None = None, *, routing_key_filter: str | None = None) -> int:
        replayed = 0
        kept: list[dict[str, Any]] = []
        with self._lock:
            snapshot = list(self.dlq_messages)
            self.dlq_messages.clear()

        for item in snapshot:
            can_replay = (
                (limit is None or replayed < limit)
                and isinstance(item.get("payload"), dict)
                and (not routing_key_filter or item["routing_key"] == routing_key_filter)
            )
            if can_replay:
                self.publish(
                    item["routing_key"],
                    item["payload"],
                    headers={"x-retry-count": 0, "x-replayed": True},
                )
                replayed += 1
            else:
                kept.append(item)

        with self._lock:
            self.dlq_messages = kept + self.dlq_messages
        return replayed

    def purge_dlq(self) -> int:
        with self._lock:
            count = len(self.dlq_messages)
            self.dlq_messages.clear()
            return count

    def close(self) -> None:
        pass
