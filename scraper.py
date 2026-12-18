"""Async multi-source image scraper with validation, deduplication, and resume support."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import logging
import os
import random
import re
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence
from urllib.parse import urlparse

import httpx
from PIL import Image, ImageOps, UnidentifiedImageError
from tqdm import tqdm

from providers import (
    AUTO_PROVIDER_ORDER,
    BROWSER_USER_AGENT,
    PROVIDER_REGISTRY,
    ImageCandidate,
    get_providers,
)

logger = logging.getLogger("image_scraper")

WINDOWS_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}

FORMAT_TO_EXT = {
    "JPEG": "jpg",
    "JPG": "jpg",
    "PNG": "png",
    "WEBP": "webp",
    "GIF": "gif",
    "BMP": "bmp",
    "TIFF": "tiff",
}

EXT_TO_PIL_FORMAT = {
    "jpg": "JPEG",
    "jpeg": "JPEG",
    "png": "PNG",
    "webp": "WEBP",
    "bmp": "BMP",
    "gif": "GIF",
}

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
DEFAULT_ALLOWED_FORMATS = ("jpg", "jpeg", "png", "webp", "bmp", "gif")


@dataclass
class ScrapeConfig:
    """Configuration options for a single scrape run."""

    query: str
    count: int = 10
    directory: Path = Path(".")
    concurrency: int = 16
    source: str = "auto"
    min_width: int = 0
    min_height: int = 0
    allowed_formats: tuple[str, ...] = DEFAULT_ALLOWED_FORMATS
    convert_to: str | None = None
    max_resize: tuple[int, int] | None = None
    max_size_mb: float = 25.0
    timeout: float = 15.0
    retries: int = 2
    dedupe: bool = True
    resume: bool = True
    safe_search: str = "moderate"
    manifest_name: str = "manifest.jsonl"
    max_pages: int = 30
    policy_path: Path | None = None
    cc_only: bool = False
    verbose: bool = False


@dataclass
class ScrapeStats:
    """Counters and timing summarizing the outcome of a scrape run."""

    saved: int = 0
    skipped_duplicate: int = 0
    skipped_filtered: int = 0
    blocked_by_policy: int = 0
    failed: int = 0
    candidates_seen: int = 0
    wall_time_s: float = 0.0
    bytes_downloaded: int = 0


@dataclass
class ManifestRecord:
    """Metadata saved per downloaded image in manifest.jsonl."""

    filename: str
    query: str
    source: str
    url: str
    page_url: str
    title: str
    license: str
    creator: str
    width: int
    height: int
    format: str
    bytes: int
    sha256: str
    downloaded_at: str


def get_download_path() -> Path:
    """Return the user's Downloads directory across Windows, macOS, and Linux."""
    if os.name == "nt":
        try:
            import winreg

            sub_key = r"SOFTWARE\Microsoft\Windows\CurrentVersion\Explorer\Shell Folders"
            downloads_guid = "{374DE290-123F-4565-9164-39C4925E467B}"
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, sub_key) as key:
                location = winreg.QueryValueEx(key, downloads_guid)[0]
            if location:
                return Path(location)
        except OSError:
            pass
    return Path.home() / "Downloads"


def sanitize_filename(name: str, *, max_length: int = 64, fallback: str = "images") -> str:
    """Convert arbitrary text into a safe, cross-platform (including Windows) path component."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name.strip())
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip(" ._")
    if not cleaned:
        cleaned = fallback
    if cleaned.upper() in WINDOWS_RESERVED_NAMES:
        cleaned = f"_{cleaned}"
    return cleaned[:max_length].rstrip(" ._") or fallback


def get_default_dir(search_key: str) -> Path:
    """Return the default output directory for *search_key*."""
    return get_download_path() / "image-scraper" / sanitize_filename(search_key)


def parse_positive_int(val: str) -> int:
    """Argparse type validator for strictly positive integers."""
    try:
        parsed = int(val)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected a positive integer, got '{val}'") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"Expected a positive integer, got '{val}'")
    return parsed


def parse_non_negative_int(val: str) -> int:
    """Argparse type validator for non-negative integers."""
    try:
        parsed = int(val)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected a non-negative integer, got '{val}'") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError(f"Expected a non-negative integer, got '{val}'")
    return parsed


def parse_positive_float(val: str) -> float:
    """Argparse type validator for strictly positive floats."""
    try:
        parsed = float(val)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected a positive number, got '{val}'") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"Expected a positive number, got '{val}'")
    return parsed


def parse_resize_spec(spec: str) -> tuple[int, int]:
    """Parse a resize spec like '1024x1024' or '1024' into (max_width, max_height)."""
    cleaned = spec.strip().lower()
    if "x" in cleaned:
        parts = cleaned.split("x", 1)
        w, h = parse_positive_int(parts[0]), parse_positive_int(parts[1])
        return (w, h)
    dim = parse_positive_int(cleaned)
    return (dim, dim)


def parse_formats(spec: str) -> tuple[str, ...]:
    """Parse comma-separated allowed image formats."""
    normalized: list[str] = []
    for raw in spec.split(","):
        fmt = raw.strip().lower().lstrip(".")
        if not fmt:
            continue
        if fmt == "jpeg":
            fmt = "jpg"
        if fmt not in EXT_TO_PIL_FORMAT and fmt != "tiff":
            raise argparse.ArgumentTypeError(
                f"Unsupported format '{raw}'. Supported: jpg, png, webp, gif, bmp, tiff"
            )
        if fmt not in normalized:
            normalized.append(fmt)
    if not normalized:
        raise argparse.ArgumentTypeError("At least one image format must be provided.")
    return tuple(normalized)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser (backwards-compatible with v1 flags)."""
    valid_sources = ", ".join(("auto", "all", *PROVIDER_REGISTRY.keys()))
    parser = argparse.ArgumentParser(
        description="Async multi-source image scraper with validation and deduplication."
    )
    parser.add_argument(
        "keyword",
        help="Search query phrase used to find images",
        type=str,
        nargs="+",
    )
    parser.add_argument(
        "-c",
        "--count",
        help="Target number of valid images to download (default: 10)",
        type=parse_positive_int,
        default=10,
    )
    parser.add_argument(
        "-d",
        "--directory",
        help="Directory to save scraped images (default: ~/Downloads/image-scraper/<query>)",
        type=str,
        default=None,
    )
    parser.add_argument(
        "-t",
        "--threads",
        "--concurrency",
        dest="concurrency",
        help="Maximum concurrent async downloads (default: 16)",
        type=parse_positive_int,
        default=16,
    )
    parser.add_argument(
        "-s",
        "--source",
        help=f"Image source(s): {valid_sources}, or comma-separated list (default: auto)",
        type=str,
        default="auto",
    )
    parser.add_argument(
        "--min-width",
        help="Minimum image width in pixels (default: 0)",
        type=parse_non_negative_int,
        default=0,
    )
    parser.add_argument(
        "--min-height",
        help="Minimum image height in pixels (default: 0)",
        type=parse_non_negative_int,
        default=0,
    )
    parser.add_argument(
        "--formats",
        help="Comma-separated allowed formats, e.g. jpg,png,webp (default: jpg,png,webp,bmp,gif)",
        type=parse_formats,
        default=DEFAULT_ALLOWED_FORMATS,
    )
    parser.add_argument(
        "--convert",
        help="Convert all downloaded images to a uniform format (jpg, png, webp)",
        choices=("jpg", "png", "webp"),
        default=None,
    )
    parser.add_argument(
        "--resize",
        help="Resize images to fit within WxH (or S for SxS) preserving aspect ratio",
        type=parse_resize_spec,
        default=None,
    )
    parser.add_argument(
        "--max-size-mb",
        help="Maximum single image download size in MB (default: 25)",
        type=parse_positive_float,
        default=25.0,
    )
    parser.add_argument(
        "--timeout",
        help="Per-request HTTP timeout in seconds (default: 15)",
        type=parse_positive_float,
        default=15.0,
    )
    parser.add_argument(
        "--retries",
        help="Max retries on transient network/HTTP errors (default: 2)",
        type=parse_non_negative_int,
        default=2,
    )
    parser.add_argument(
        "--safe-search",
        help="Safe-search level for supporting providers (default: moderate)",
        choices=("strict", "moderate", "off"),
        default="moderate",
    )
    parser.add_argument(
        "--no-dedupe",
        action="store_true",
        help="Disable SHA-256 content deduplication",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore existing manifest.jsonl when checking for previously downloaded images",
    )
    parser.add_argument(
        "--manifest",
        help="Metadata manifest filename inside output directory (default: manifest.jsonl)",
        type=str,
        default="manifest.jsonl",
    )
    parser.add_argument(
        "--max-pages",
        help="Maximum search result pages to fetch per provider (default: 30)",
        type=parse_positive_int,
        default=30,
    )
    parser.add_argument(
        "--policy",
        help="Optional learned_policy.json from Quality Observer (skips low-quality hosts & prioritizes top providers)",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--cc-only",
        action="store_true",
        help="Strict Creative Commons / open-license mode (restricts to openverse,wikimedia & enforces license allowlist)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose debug logging",
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> ScrapeConfig:
    """Parse CLI arguments into a ScrapeConfig."""
    parser = build_parser()
    ns = parser.parse_args(argv)
    query = " ".join(ns.keyword).strip()
    if not query:
        parser.error("Search keyword cannot be empty.")

    # Validate source eagerly so invalid names fail fast before creating directories.
    try:
        get_providers(ns.source)
    except ValueError as exc:
        parser.error(str(exc))

    directory = Path(ns.directory) if ns.directory else get_default_dir(query)
    return ScrapeConfig(
        query=query,
        count=ns.count,
        directory=directory,
        concurrency=ns.concurrency,
        source=ns.source,
        min_width=ns.min_width,
        min_height=ns.min_height,
        allowed_formats=ns.formats,
        convert_to=ns.convert,
        max_resize=ns.resize,
        max_size_mb=ns.max_size_mb,
        timeout=ns.timeout,
        retries=ns.retries,
        dedupe=not ns.no_dedupe,
        resume=not ns.no_resume,
        safe_search=ns.safe_search,
        manifest_name=ns.manifest,
        max_pages=ns.max_pages,
        policy_path=ns.policy,
        cc_only=ns.cc_only,
        verbose=ns.verbose,
    )


def load_existing_manifest(manifest_path: Path) -> tuple[set[str], set[str]]:
    """Load previously seen URLs and SHA-256 hashes from an existing JSONL manifest."""
    seen_urls: set[str] = set()
    seen_hashes: set[str] = set()
    if not manifest_path.exists():
        return seen_urls, seen_hashes

    try:
        with manifest_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if url := entry.get("url"):
                    seen_urls.add(str(url))
                if digest := entry.get("sha256"):
                    seen_hashes.add(str(digest))
    except OSError as exc:
        logger.warning("Could not read existing manifest %s: %s", manifest_path, exc)
    return seen_urls, seen_hashes


def validate_and_process_image(
    raw_bytes: bytes,
    *,
    allowed_formats: tuple[str, ...],
    min_width: int = 0,
    min_height: int = 0,
    convert_to: str | None = None,
    max_resize: tuple[int, int] | None = None,
) -> tuple[bytes, str, int, int] | None:
    """Verify an image via Pillow, filter by format/size, and optionally resize/convert.

    Returns (output_bytes, extension, width, height) or None if rejected.
    """
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.verify()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        logger.debug("Pillow verification rejected image: %s", exc)
        return None

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            pil_format = (img.format or "").upper()
            ext = FORMAT_TO_EXT.get(pil_format)
            if not ext:
                logger.debug("Unsupported decoded image format: %s", pil_format)
                return None

            normalized_allowed = {"jpg" if f == "jpeg" else f for f in allowed_formats}
            if ext not in normalized_allowed:
                logger.debug("Image format '%s' excluded by filter %s", ext, normalized_allowed)
                return None

            width, height = img.size
            if width < min_width or height < min_height:
                logger.debug(
                    "Image %dx%d smaller than minimum %dx%d",
                    width,
                    height,
                    min_width,
                    min_height,
                )
                return None

            if not convert_to and not max_resize:
                return (raw_bytes, ext, width, height)

            img = ImageOps.exif_transpose(img)
            if max_resize is not None:
                img.thumbnail(max_resize, Image.Resampling.LANCZOS)

            target_ext = convert_to or ext
            target_pil_format = EXT_TO_PIL_FORMAT.get(target_ext, pil_format)

            if target_pil_format in ("JPEG", "BMP"):
                if img.mode in ("RGBA", "LA") or (
                    img.mode == "P" and "transparency" in img.info
                ):
                    rgba = img.convert("RGBA")
                    bg = Image.new("RGB", rgba.size, (255, 255, 255))
                    bg.paste(rgba, mask=rgba.split()[-1])
                    img = bg
                elif img.mode != "RGB":
                    img = img.convert("RGB")
            elif target_pil_format == "PNG" and img.mode not in ("RGB", "RGBA", "L", "LA", "P"):
                img = img.convert("RGBA")

            out_buf = io.BytesIO()
            save_kwargs: dict[str, object] = {}
            if target_pil_format in ("JPEG", "WEBP"):
                save_kwargs["quality"] = 92
                save_kwargs["optimize"] = True
            elif target_pil_format == "PNG":
                save_kwargs["optimize"] = True

            img.save(out_buf, format=target_pil_format, **save_kwargs)
            final_w, final_h = img.size
            return (out_buf.getvalue(), target_ext, final_w, final_h)
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        logger.debug("Failed processing image: %s", exc)
        return None


def write_bytes_atomic(target_path: Path, data: bytes) -> None:
    """Atomically write *data* to *target_path* so interrupted runs leave no partial files."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target_path.parent, prefix=".tmp_", suffix=".part")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp_path, target_path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


async def fetch_image_bytes(
    client: httpx.AsyncClient,
    url: str,
    *,
    max_bytes: int,
    retries: int,
    referer: str = "",
) -> bytes | None:
    """Stream image bytes from *url* with size limit enforcement and retry backoff."""
    headers = {
        "User-Agent": BROWSER_USER_AGENT,
        "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
    }
    if referer:
        headers["Referer"] = referer

    for attempt in range(retries + 1):
        try:
            async with client.stream("GET", url, headers=headers) as response:
                if response.status_code in RETRYABLE_STATUS_CODES:
                    if attempt < retries:
                        delay = 0.5 * (2**attempt) + random.uniform(0.0, 0.25)
                        await asyncio.sleep(delay)
                        continue
                    logger.debug("HTTP %d for %s after retries", response.status_code, url)
                    return None

                if response.status_code != 200:
                    logger.debug("HTTP %d for %s", response.status_code, url)
                    return None

                content_type = response.headers.get("content-type", "").lower()
                if content_type and not (
                    "image" in content_type or "octet-stream" in content_type
                ):
                    logger.debug("Non-image content-type '%s' for %s", content_type, url)
                    return None

                content_length = response.headers.get("content-length")
                if content_length:
                    try:
                        if int(content_length) > max_bytes:
                            logger.debug("Skipping oversized image (%s bytes): %s", content_length, url)
                            return None
                    except ValueError:
                        pass

                chunks: list[bytes] = []
                total = 0
                async for chunk in response.aiter_bytes(chunk_size=65536):
                    total += len(chunk)
                    if total > max_bytes:
                        logger.debug("Aborted oversized stream (>%d bytes): %s", max_bytes, url)
                        return None
                    chunks.append(chunk)
                return b"".join(chunks)

        except (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError) as exc:
            if attempt < retries:
                delay = 0.5 * (2**attempt) + random.uniform(0.0, 0.25)
                await asyncio.sleep(delay)
                continue
            logger.debug("Transient error fetching %s: %s", url, exc)
            return None
        except httpx.HTTPError as exc:
            logger.debug("HTTP error fetching %s: %s", url, exc)
            return None

    return None


async def scrape_images_async(config: ScrapeConfig) -> ScrapeStats:
    """Run the async multi-provider scrape pipeline and return run statistics."""
    config.directory.mkdir(parents=True, exist_ok=True)
    manifest_path = config.directory / config.manifest_name
    slug = sanitize_filename(config.query, max_length=32, fallback="img")

    seen_urls: set[str] = set()
    seen_hashes: set[str] = set()
    if config.resume:
        seen_urls, seen_hashes = load_existing_manifest(manifest_path)
        if seen_urls or seen_hashes:
            logger.info(
                "Resume loaded %d seen URLs and %d hashes from %s",
                len(seen_urls),
                len(seen_hashes),
                manifest_path,
            )

    effective_source = "openverse,wikimedia" if config.cc_only and config.source.strip().lower() in ("auto", "all") else config.source
    providers = get_providers(effective_source)
    t_start = time.perf_counter()
    blocked_domains: set[str] = set()
    if config.policy_path is not None and config.policy_path.exists():
        try:
            policy_data = json.loads(config.policy_path.read_text(encoding="utf-8"))
            blocked_domains = {
                str(d).lower().removeprefix("www.")
                for d in policy_data.get("blocked_domains") or []
            }
            preferred = [
                str(p).lower() for p in policy_data.get("preferred_providers") or []
            ]
            if config.source.strip().lower() in ("auto", "all") and preferred:
                rank = {name: idx for idx, name in enumerate(preferred)}
                providers.sort(key=lambda p: rank.get(p.name, len(preferred)))
            logger.info(
                "Loaded observer policy %s (blocked_domains=%d, provider_order=%s)",
                config.policy_path,
                len(blocked_domains),
                [p.name for p in providers],
            )
        except Exception as exc:
            logger.warning("Could not load scraping policy %s: %s", config.policy_path, exc)
    stats = ScrapeStats()
    max_bytes = int(config.max_size_mb * 1024 * 1024)
    queue: asyncio.Queue[ImageCandidate | None] = asyncio.Queue(
        maxsize=max(config.concurrency * 2, 16)
    )
    stop_event = asyncio.Event()
    state_lock = asyncio.Lock()

    timeout = httpx.Timeout(
        connect=min(config.timeout, 10.0),
        read=config.timeout,
        write=10.0,
        pool=10.0,
    )
    limits = httpx.Limits(
        max_connections=max(config.concurrency + 8, 24),
        max_keepalive_connections=min(config.concurrency, 20),
    )

    progress = tqdm(
        total=config.count,
        desc=f"Scraping '{config.query}'",
        unit="img",
        dynamic_ncols=True,
    )

    try:
        async with httpx.AsyncClient(
            timeout=timeout,
            limits=limits,
            follow_redirects=True,
            max_redirects=5,
        ) as client:

            async def producer() -> None:
                try:
                    for provider in providers:
                        if stop_event.is_set():
                            break
                        logger.info("Querying provider '%s' for '%s'", provider.name, config.query)
                        async for candidate in provider.search(
                            client,
                            config.query,
                            safe_search=config.safe_search,
                            max_pages=config.max_pages,
                        ):
                            if stop_event.is_set():
                                break
                            if candidate.url in seen_urls:
                                stats.skipped_duplicate += 1
                                continue
                            if config.cc_only:
                                from curator.compliance import is_license_allowed

                                if not is_license_allowed(candidate.license):
                                    stats.skipped_filtered += 1
                                    continue
                            if blocked_domains:
                                host = (urlparse(candidate.url).hostname or "").lower().removeprefix("www.")
                                if host in blocked_domains:
                                    stats.blocked_by_policy += 1
                                    continue
                            # Pre-filter using provider-reported dimensions when available.
                            if (
                                candidate.width is not None
                                and candidate.width < config.min_width
                            ) or (
                                candidate.height is not None
                                and candidate.height < config.min_height
                            ):
                                stats.skipped_filtered += 1
                                continue
                            seen_urls.add(candidate.url)
                            stats.candidates_seen += 1
                            await queue.put(candidate)
                finally:
                    if not stop_event.is_set():
                        for _ in range(config.concurrency):
                            await queue.put(None)

            async def worker() -> None:
                while True:
                    candidate = await queue.get()
                    try:
                        if candidate is None:
                            return
                        if stop_event.is_set():
                            continue

                        raw_bytes = await fetch_image_bytes(
                            client,
                            candidate.url,
                            max_bytes=max_bytes,
                            retries=config.retries,
                            referer=candidate.page_url,
                        )
                        if not raw_bytes:
                            stats.failed += 1
                            continue

                        raw_hash = hashlib.sha256(raw_bytes).hexdigest()
                        if config.dedupe and raw_hash in seen_hashes:
                            stats.skipped_duplicate += 1
                            continue

                        processed = await asyncio.to_thread(
                            validate_and_process_image,
                            raw_bytes,
                            allowed_formats=config.allowed_formats,
                            min_width=config.min_width,
                            min_height=config.min_height,
                            convert_to=config.convert_to,
                            max_resize=config.max_resize,
                        )
                        if processed is None:
                            stats.skipped_filtered += 1
                            continue

                        out_bytes, ext, width, height = processed
                        out_hash = hashlib.sha256(out_bytes).hexdigest()

                        async with state_lock:
                            if stats.saved >= config.count:
                                stop_event.set()
                                continue
                            if config.dedupe and (
                                raw_hash in seen_hashes or out_hash in seen_hashes
                            ):
                                stats.skipped_duplicate += 1
                                continue

                            filename = f"{slug}_{out_hash[:12]}.{ext}"
                            target_path = config.directory / filename
                            await asyncio.to_thread(write_bytes_atomic, target_path, out_bytes)

                            seen_hashes.add(raw_hash)
                            seen_hashes.add(out_hash)

                            record = ManifestRecord(
                                filename=filename,
                                query=config.query,
                                source=candidate.source,
                                url=candidate.url,
                                page_url=candidate.page_url,
                                title=candidate.title,
                                license=candidate.license,
                                creator=candidate.creator,
                                width=width,
                                height=height,
                                format=ext,
                                bytes=len(out_bytes),
                                sha256=out_hash,
                                downloaded_at=datetime.now(timezone.utc).isoformat(),
                            )
                            with manifest_path.open("a", encoding="utf-8") as mf:
                                mf.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")

                            stats.saved += 1
                            stats.bytes_downloaded += len(out_bytes)
                            progress.update(1)
                            if stats.saved >= config.count:
                                stop_event.set()
                    finally:
                        queue.task_done()

            producer_task = asyncio.create_task(producer())
            worker_tasks = [asyncio.create_task(worker()) for _ in range(config.concurrency)]
            stop_waiter = asyncio.create_task(stop_event.wait())
            workers_done = asyncio.gather(*worker_tasks, return_exceptions=True)

            try:
                done, _ = await asyncio.wait(
                    {workers_done, stop_waiter},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if stop_waiter in done and not workers_done.done():
                    # Target count reached: hold state_lock so no worker is mid-write,
                    # then cancel trailing network fetches immediately.
                    async with state_lock:
                        producer_task.cancel()
                        for wt in worker_tasks:
                            wt.cancel()
                    await asyncio.gather(producer_task, workers_done, return_exceptions=True)
                else:
                    stop_waiter.cancel()
                    await asyncio.gather(
                        producer_task, workers_done, stop_waiter, return_exceptions=True
                    )
            except asyncio.CancelledError:
                stop_event.set()
                stop_waiter.cancel()
                producer_task.cancel()
                for wt in worker_tasks:
                    wt.cancel()
                await asyncio.gather(
                    producer_task, workers_done, stop_waiter, return_exceptions=True
                )
                raise
    finally:
        progress.close()

    stats.wall_time_s = round(time.perf_counter() - t_start, 3)
    scrape_stats_path = config.directory / "scrape_stats.json"
    scrape_record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "query": config.query,
        "source": config.source,
        "saved": stats.saved,
        "candidates_seen": stats.candidates_seen,
        "skipped_duplicate": stats.skipped_duplicate,
        "skipped_filtered": stats.skipped_filtered,
        "blocked_by_policy": stats.blocked_by_policy,
        "failed": stats.failed,
        "wall_time_s": stats.wall_time_s,
        "bytes_downloaded": stats.bytes_downloaded,
        "images_per_sec": round(stats.saved / max(stats.wall_time_s, 0.001), 2),
    }
    try:
        scrape_stats_path.write_text(json.dumps(scrape_record, indent=2), encoding="utf-8")
    except OSError as exc:
        logger.debug("Could not write scrape_stats.json: %s", exc)

    return stats


def configure_logging(verbose: bool) -> None:
    """Configure application logging without clobbering tqdm output."""
    level = logging.DEBUG if verbose else logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(levelname)s [%(name)s]: %(message)s",
        stream=sys.stderr,
    )
    # Keep noisy HTTP client internals quiet unless debugging.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    config = parse_args(argv)
    configure_logging(config.verbose)

    try:
        stats = asyncio.run(scrape_images_async(config))
    except KeyboardInterrupt:
        print("\nInterrupted by user. Partial results and manifest were preserved.", file=sys.stderr)
        return 130

    manifest_path = config.directory / config.manifest_name
    print(
        f"Done: saved={stats.saved}/{config.count} | "
        f"duplicates={stats.skipped_duplicate} | "
        f"filtered={stats.skipped_filtered} | "
        f"failed={stats.failed} | "
        f"dir={config.directory}"
    )
    if stats.saved > 0:
        print(f"Metadata manifest: {manifest_path}")
    elif stats.candidates_seen == 0:
        print(
            f"No candidates returned from source '{config.source}' "
            f"(available: {', '.join(AUTO_PROVIDER_ORDER)}). Try -v for details.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
