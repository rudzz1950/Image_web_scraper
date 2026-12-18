"""Multi-node object storage abstraction (Local / NFS disk + S3 / MinIO / Cloudflare R2 via boto3)."""

from __future__ import annotations

import os
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from urllib.parse import urlparse

import scraper
from distributed.config import DistributedConfig


class ObjectStorage(ABC):
    """Unified URI-based image storage so distributed workers run on 1 or N machines."""

    @abstractmethod
    def put_bytes(self, relative_key: str, data: bytes, *, local_root: Path | None = None) -> str:
        """Persist *data* and return a portable URI (local path or `s3://bucket/key`)."""

    @abstractmethod
    def ensure_local(self, uri: str) -> Path:
        """Return a readable local Path for *uri* (downloading to worker cache if remote)."""


class LocalStorage(ObjectStorage):
    """Zero-config local filesystem or shared NFS/SMB storage."""

    def put_bytes(self, relative_key: str, data: bytes, *, local_root: Path | None = None) -> str:
        base = local_root or Path(".")
        target = base / Path(relative_key).name if local_root is not None else Path(relative_key)
        scraper.write_bytes_atomic(target, data)
        return str(target)

    def ensure_local(self, uri: str) -> Path:
        if uri.startswith("file://"):
            return Path(urlparse(uri).path)
        return Path(uri)


class S3Storage(ObjectStorage):
    """S3-compatible object storage (AWS S3, MinIO, Cloudflare R2) powered by `boto3`."""

    def __init__(
        self,
        bucket: str,
        *,
        prefix: str = "curator",
        endpoint_url: str | None = None,
        cache_dir: Path | None = None,
        s3_client: object | None = None,
    ) -> None:
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self.endpoint_url = endpoint_url or None
        self.cache_dir = cache_dir or (Path(tempfile.gettempdir()) / "curator_s3_cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        if s3_client is not None:
            self._s3 = s3_client
        else:
            import boto3

            kwargs: dict[str, object] = {}
            if self.endpoint_url:
                kwargs["endpoint_url"] = self.endpoint_url
            access_key = os.environ.get("S3_ACCESS_KEY") or os.environ.get("AWS_ACCESS_KEY_ID")
            secret_key = os.environ.get("S3_SECRET_KEY") or os.environ.get("AWS_SECRET_ACCESS_KEY")
            if access_key and secret_key:
                kwargs["aws_access_key_id"] = access_key
                kwargs["aws_secret_access_key"] = secret_key
            self._s3 = boto3.client("s3", **kwargs)

    def put_bytes(self, relative_key: str, data: bytes, *, local_root: Path | None = None) -> str:
        del local_root
        clean_rel = relative_key.replace("\\", "/").lstrip("/")
        key = f"{self.prefix}/{clean_rel}" if self.prefix else clean_rel
        self._s3.put_object(Bucket=self.bucket, Key=key, Body=data)
        return f"s3://{self.bucket}/{key}"

    def ensure_local(self, uri: str) -> Path:
        if not uri.startswith("s3://"):
            return Path(uri)
        parsed = urlparse(uri)
        bucket = parsed.netloc
        key = parsed.path.lstrip("/")
        local_path = self.cache_dir / bucket / key
        if local_path.exists() and local_path.stat().st_size > 0:
            return local_path
        local_path.parent.mkdir(parents=True, exist_ok=True)
        resp = self._s3.get_object(Bucket=bucket, Key=key)
        body = resp["Body"].read()
        scraper.write_bytes_atomic(local_path, body)
        return local_path


def create_storage(config: DistributedConfig | None = None) -> ObjectStorage:
    """Return S3Storage when S3_BUCKET is configured, else LocalStorage."""
    cfg = config or DistributedConfig()
    if cfg.s3_bucket:
        return S3Storage(
            bucket=cfg.s3_bucket,
            prefix=cfg.s3_prefix,
            endpoint_url=cfg.s3_endpoint_url or None,
        )
    return LocalStorage()
