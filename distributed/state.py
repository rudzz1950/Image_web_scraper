"""Redis-backed shared state layer (dedupe, rate limiting, policy cache, embeddings, job tracking).

Provides both:
- RedisStateStore: production Redis implementation (`redis-py`)
- InMemoryStateStore: thread-safe in-memory implementation for unit tests & zero-Docker local runs
"""

from __future__ import annotations

import base64
import json
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Sequence

import numpy as np


class StateStore(ABC):
    """Abstract coordination and hot-cache interface shared across all distributed workers."""

    # --- Job lifecycle & live progress ---
    @abstractmethod
    def create_job(self, job_id: str, meta: dict[str, Any]) -> None: ...

    @abstractmethod
    def get_job_meta(self, job_id: str) -> dict[str, Any]: ...

    @abstractmethod
    def update_job_meta(self, job_id: str, fields: dict[str, Any]) -> None: ...

    @abstractmethod
    def incr_stat(self, job_id: str, field: str, delta: int = 1) -> int: ...

    @abstractmethod
    def get_stats(self, job_id: str) -> dict[str, int]: ...

    @abstractmethod
    def set_job_result(self, job_id: str, result: dict[str, Any]) -> None: ...

    @abstractmethod
    def get_job_result(self, job_id: str) -> dict[str, Any] | None: ...

    # --- Atomic in-flight tracking (deterministic round termination) ---
    @abstractmethod
    def add_inflight(self, job_id: str, delta: int) -> int: ...

    @abstractmethod
    def get_inflight(self, job_id: str) -> int: ...

    # --- Distributed lock (SET NX EX) for exactly-once round finalization ---
    @abstractmethod
    def acquire_lock(self, lock_key: str, ttl_s: int = 300) -> bool: ...

    @abstractmethod
    def release_lock(self, lock_key: str) -> None: ...

    # --- Early-stop signal ---
    @abstractmethod
    def request_stop(self, job_id: str) -> None: ...

    @abstractmethod
    def is_stopped(self, job_id: str) -> bool: ...

    # --- Distributed deduplication ---
    @abstractmethod
    def mark_url_seen(self, job_id: str, url: str) -> bool:
        """Atomically mark *url* seen. Returns True if newly added (not seen before)."""

    @abstractmethod
    def mark_sha256_seen(self, job_id: str, sha256: str) -> bool:
        """Atomically mark *sha256* seen. Returns True if newly added (not seen before)."""

    # --- Distributed sliding-window rate limiter ---
    @abstractmethod
    def acquire_rate_slot(self, bucket: str, max_per_sec: int) -> bool:
        """Return True if a request is allowed within the current 1-second window."""

    # --- Live learned policy cache ---
    @abstractmethod
    def sync_policy_from_file(self, policy_path: Path) -> None: ...

    @abstractmethod
    def get_blocked_domains(self) -> set[str]: ...

    @abstractmethod
    def get_preferred_providers(self) -> list[str]: ...

    # --- GPU Embedding hot cache ---
    @abstractmethod
    def get_cached_embedding(self, sha256: str) -> np.ndarray | None: ...

    @abstractmethod
    def set_cached_embedding(self, sha256: str, embedding: np.ndarray, ttl_s: int = 604800) -> None: ...

    # --- Per-job scored record accumulator ---
    @abstractmethod
    def append_record(self, job_id: str, record: dict[str, Any]) -> int: ...

    @abstractmethod
    def get_records(self, job_id: str) -> list[dict[str, Any]]: ...


class RedisStateStore(StateStore):
    """Production Redis coordination store powered by `redis-py`."""

    def __init__(self, redis_url: str = "redis://localhost:6379/0", *, job_ttl_s: int = 86400) -> None:
        try:
            import redis
        except ImportError as exc:
            raise ImportError(
                "The 'redis' package is required for RedisStateStore. "
                "Install it with: pip install redis"
            ) from exc

        self._r = redis.Redis.from_url(redis_url, decode_responses=True)
        self._r.ping()
        self._job_ttl_s = job_ttl_s

    def create_job(self, job_id: str, meta: dict[str, Any]) -> None:
        key = f"job:{job_id}:meta"
        encoded = {k: json.dumps(v) for k, v in meta.items()}
        pipe = self._r.pipeline()
        pipe.hset(key, mapping=encoded)
        pipe.expire(key, self._job_ttl_s)
        pipe.set(f"job:{job_id}:inflight", 0, ex=self._job_ttl_s)
        pipe.execute()

    def get_job_meta(self, job_id: str) -> dict[str, Any]:
        raw = self._r.hgetall(f"job:{job_id}:meta")
        return {k: json.loads(v) for k, v in raw.items()}

    def update_job_meta(self, job_id: str, fields: dict[str, Any]) -> None:
        key = f"job:{job_id}:meta"
        encoded = {k: json.dumps(v) for k, v in fields.items()}
        self._r.hset(key, mapping=encoded)

    def incr_stat(self, job_id: str, field: str, delta: int = 1) -> int:
        key = f"job:{job_id}:stats"
        val = int(self._r.hincrby(key, field, delta))
        self._r.expire(key, self._job_ttl_s)
        return val

    def get_stats(self, job_id: str) -> dict[str, int]:
        raw = self._r.hgetall(f"job:{job_id}:stats")
        return {k: int(v) for k, v in raw.items()}

    def set_job_result(self, job_id: str, result: dict[str, Any]) -> None:
        self._r.set(f"job:{job_id}:result", json.dumps(result), ex=self._job_ttl_s)

    def get_job_result(self, job_id: str) -> dict[str, Any] | None:
        raw = self._r.get(f"job:{job_id}:result")
        return json.loads(raw) if raw else None

    def add_inflight(self, job_id: str, delta: int) -> int:
        key = f"job:{job_id}:inflight"
        val = int(self._r.incrby(key, delta))
        self._r.expire(key, self._job_ttl_s)
        return val

    def get_inflight(self, job_id: str) -> int:
        raw = self._r.get(f"job:{job_id}:inflight")
        return int(raw) if raw is not None else 0

    def acquire_lock(self, lock_key: str, ttl_s: int = 300) -> bool:
        return bool(self._r.set(f"lock:{lock_key}", "1", nx=True, ex=max(1, ttl_s)))

    def release_lock(self, lock_key: str) -> None:
        self._r.delete(f"lock:{lock_key}")

    def request_stop(self, job_id: str) -> None:
        self._r.set(f"job:{job_id}:stop", "1", ex=self._job_ttl_s)

    def is_stopped(self, job_id: str) -> bool:
        return self._r.get(f"job:{job_id}:stop") == "1"

    def mark_url_seen(self, job_id: str, url: str) -> bool:
        key = f"job:{job_id}:seen_urls"
        added = int(self._r.sadd(key, url))
        self._r.expire(key, self._job_ttl_s)
        return added == 1

    def mark_sha256_seen(self, job_id: str, sha256: str) -> bool:
        key = f"job:{job_id}:seen_sha256"
        added = int(self._r.sadd(key, sha256))
        self._r.expire(key, self._job_ttl_s)
        return added == 1

    def acquire_rate_slot(self, bucket: str, max_per_sec: int) -> bool:
        sec_key = f"ratelimit:{bucket}:{int(time.time())}"
        pipe = self._r.pipeline()
        pipe.incr(sec_key)
        pipe.expire(sec_key, 2)
        count = int(pipe.execute()[0])
        return count <= max_per_sec

    def sync_policy_from_file(self, policy_path: Path) -> None:
        if not policy_path.exists():
            return
        data = json.loads(policy_path.read_text(encoding="utf-8"))
        blocked = [str(d).lower().removeprefix("www.") for d in data.get("blocked_domains") or []]
        preferred = [str(p).lower() for p in data.get("preferred_providers") or []]
        pipe = self._r.pipeline()
        pipe.delete("policy:blocked_domains")
        if blocked:
            pipe.sadd("policy:blocked_domains", *blocked)
        pipe.delete("policy:preferred_providers")
        if preferred:
            pipe.rpush("policy:preferred_providers", *preferred)
        pipe.execute()

    def get_blocked_domains(self) -> set[str]:
        return set(self._r.smembers("policy:blocked_domains"))

    def get_preferred_providers(self) -> list[str]:
        return list(self._r.lrange("policy:preferred_providers", 0, -1))

    def get_cached_embedding(self, sha256: str) -> np.ndarray | None:
        raw = self._r.get(f"cache:emb:{sha256}")
        if not raw:
            return None
        return np.frombuffer(base64.b64decode(raw), dtype=np.float16).astype(np.float32)

    def set_cached_embedding(self, sha256: str, embedding: np.ndarray, ttl_s: int = 604800) -> None:
        b64 = base64.b64encode(np.asarray(embedding, dtype=np.float16).tobytes()).decode("ascii")
        self._r.set(f"cache:emb:{sha256}", b64, ex=ttl_s)

    def append_record(self, job_id: str, record: dict[str, Any]) -> int:
        key = f"job:{job_id}:records"
        length = int(self._r.rpush(key, json.dumps(record, ensure_ascii=False)))
        self._r.expire(key, self._job_ttl_s)
        return length

    def get_records(self, job_id: str) -> list[dict[str, Any]]:
        raw_list = self._r.lrange(f"job:{job_id}:records", 0, -1)
        return [json.loads(x) for x in raw_list]


class InMemoryStateStore(StateStore):
    """Thread-safe in-memory StateStore matching RedisStateStore semantics for tests & local-sim."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._meta: dict[str, dict[str, Any]] = {}
        self._stats: dict[str, dict[str, int]] = {}
        self._results: dict[str, dict[str, Any]] = {}
        self._inflight: dict[str, int] = {}
        self._stopped: set[str] = set()
        self._locks: dict[str, float] = {}
        self._seen_urls: dict[str, set[str]] = {}
        self._seen_sha: dict[str, set[str]] = {}
        self._rate: dict[str, int] = {}
        self._blocked_domains: set[str] = set()
        self._preferred_providers: list[str] = []
        self._emb_cache: dict[str, np.ndarray] = {}
        self._records: dict[str, list[dict[str, Any]]] = {}

    def create_job(self, job_id: str, meta: dict[str, Any]) -> None:
        with self._lock:
            self._meta[job_id] = dict(meta)
            self._stats[job_id] = {}
            self._inflight[job_id] = 0
            self._records[job_id] = []

    def get_job_meta(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            return dict(self._meta.get(job_id, {}))

    def update_job_meta(self, job_id: str, fields: dict[str, Any]) -> None:
        with self._lock:
            self._meta.setdefault(job_id, {}).update(fields)

    def incr_stat(self, job_id: str, field: str, delta: int = 1) -> int:
        with self._lock:
            s = self._stats.setdefault(job_id, {})
            s[field] = s.get(field, 0) + delta
            return s[field]

    def get_stats(self, job_id: str) -> dict[str, int]:
        with self._lock:
            return dict(self._stats.get(job_id, {}))

    def set_job_result(self, job_id: str, result: dict[str, Any]) -> None:
        with self._lock:
            self._results[job_id] = dict(result)

    def get_job_result(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            res = self._results.get(job_id)
            return dict(res) if res is not None else None

    def add_inflight(self, job_id: str, delta: int) -> int:
        with self._lock:
            self._inflight[job_id] = self._inflight.get(job_id, 0) + delta
            return self._inflight[job_id]

    def get_inflight(self, job_id: str) -> int:
        with self._lock:
            return self._inflight.get(job_id, 0)

    def acquire_lock(self, lock_key: str, ttl_s: int = 300) -> bool:
        now = time.time()
        with self._lock:
            exp = self._locks.get(lock_key)
            if exp is not None and exp > now:
                return False
            self._locks[lock_key] = now + max(1, ttl_s)
            return True

    def release_lock(self, lock_key: str) -> None:
        with self._lock:
            self._locks.pop(lock_key, None)

    def request_stop(self, job_id: str) -> None:
        with self._lock:
            self._stopped.add(job_id)

    def is_stopped(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._stopped

    def mark_url_seen(self, job_id: str, url: str) -> bool:
        with self._lock:
            s = self._seen_urls.setdefault(job_id, set())
            if url in s:
                return False
            s.add(url)
            return True

    def mark_sha256_seen(self, job_id: str, sha256: str) -> bool:
        with self._lock:
            s = self._seen_sha.setdefault(job_id, set())
            if sha256 in s:
                return False
            s.add(sha256)
            return True

    def acquire_rate_slot(self, bucket: str, max_per_sec: int) -> bool:
        with self._lock:
            sec_key = f"{bucket}:{int(time.time())}"
            self._rate[sec_key] = self._rate.get(sec_key, 0) + 1
            return self._rate[sec_key] <= max_per_sec

    def sync_policy_from_file(self, policy_path: Path) -> None:
        if not policy_path.exists():
            return
        data = json.loads(policy_path.read_text(encoding="utf-8"))
        with self._lock:
            self._blocked_domains = {
                str(d).lower().removeprefix("www.") for d in data.get("blocked_domains") or []
            }
            self._preferred_providers = [
                str(p).lower() for p in data.get("preferred_providers") or []
            ]

    def get_blocked_domains(self) -> set[str]:
        with self._lock:
            return set(self._blocked_domains)

    def get_preferred_providers(self) -> list[str]:
        with self._lock:
            return list(self._preferred_providers)

    def get_cached_embedding(self, sha256: str) -> np.ndarray | None:
        with self._lock:
            emb = self._emb_cache.get(sha256)
            return emb.copy() if emb is not None else None

    def set_cached_embedding(self, sha256: str, embedding: np.ndarray, ttl_s: int = 604800) -> None:
        del ttl_s
        with self._lock:
            self._emb_cache[sha256] = np.asarray(embedding, dtype=np.float32).copy()

    def append_record(self, job_id: str, record: dict[str, Any]) -> int:
        with self._lock:
            lst = self._records.setdefault(job_id, [])
            lst.append(dict(record))
            return len(lst)

    def get_records(self, job_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self._records.get(job_id, [])]
