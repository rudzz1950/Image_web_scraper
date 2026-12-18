"""Unit and async integration tests for Image Web Scraper."""

from __future__ import annotations

import asyncio
import io
import json
import sys
from pathlib import Path
from typing import AsyncIterator

import httpx
import pytest
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import providers
import scraper


def make_image_bytes(
    width: int = 120,
    height: int = 80,
    *,
    fmt: str = "PNG",
    mode: str = "RGB",
    color: tuple[int, ...] = (40, 120, 200),
) -> bytes:
    """Create a real encoded image in memory for testing."""
    buf = io.BytesIO()
    img = Image.new(mode, (width, height), color)
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_sanitize_filename_windows_safe():
    assert scraper.sanitize_filename('cats: "wild" / * ? < > |') == "cats_wild"
    assert scraper.sanitize_filename("CON") == "_CON"
    assert scraper.sanitize_filename("   ...   ") == "images"
    assert len(scraper.sanitize_filename("a" * 200, max_length=32)) == 32


def test_parse_args_backwards_compatible():
    cfg = scraper.parse_args(
        ["auto-rickshaw", "-c", "200", "-d", "T:/img/d", "-t", "50"]
    )
    assert cfg.query == "auto-rickshaw"
    assert cfg.count == 200
    assert cfg.directory == Path("T:/img/d")
    assert cfg.concurrency == 50
    assert cfg.source == "auto"

    cfg2 = scraper.parse_args(
        ["bear", "breeches", "leaves", "--resize", "512x256", "--convert", "jpg"]
    )
    assert cfg2.query == "bear breeches leaves"
    assert cfg2.max_resize == (512, 256)
    assert cfg2.convert_to == "jpg"


def test_parse_args_invalid_source_exits():
    with pytest.raises(SystemExit):
        scraper.parse_args(["cats", "-s", "nonexistent_engine"])


def test_get_providers():
    auto = providers.get_providers("auto")
    assert [p.name for p in auto] == list(providers.AUTO_PROVIDER_ORDER)

    subset = providers.get_providers("openverse, bing, openverse")
    assert [p.name for p in subset] == ["openverse", "bing"]

    with pytest.raises(ValueError):
        providers.get_providers("unknown")


def test_bing_html_parser():
    sample = (
        '<a class="iusc" m="{&quot;murl&quot;:&quot;https://example.com/a.jpg&quot;,'
        '&quot;purl&quot;:&quot;https://example.com/page&quot;,'
        '&quot;t&quot;:&quot;Sample A&quot;}"></a>'
    )
    results = providers.BingProvider._parse_html(sample)
    assert len(results) == 1
    assert results[0].url == "https://example.com/a.jpg"
    assert results[0].page_url == "https://example.com/page"
    assert results[0].title == "Sample A"


def test_validate_and_process_image_filters_and_converts():
    # Rejects HTML masquerading as an image.
    assert (
        scraper.validate_and_process_image(
            b"<html><body>Not an image</body></html>",
            allowed_formats=("jpg", "png"),
        )
        is None
    )

    # Enforces min_width / min_height.
    small_png = make_image_bytes(64, 64, fmt="PNG")
    assert (
        scraper.validate_and_process_image(
            small_png,
            allowed_formats=("png",),
            min_width=128,
            min_height=128,
        )
        is None
    )

    # Enforces allowed formats.
    assert (
        scraper.validate_and_process_image(
            small_png,
            allowed_formats=("jpg",),
        )
        is None
    )

    # Converts RGBA PNG to RGB JPEG and resizes preserving aspect ratio.
    rgba_png = make_image_bytes(400, 200, fmt="PNG", mode="RGBA", color=(10, 20, 30, 128))
    processed = scraper.validate_and_process_image(
        rgba_png,
        allowed_formats=("png",),
        convert_to="jpg",
        max_resize=(200, 200),
    )
    assert processed is not None
    out_bytes, ext, width, height = processed
    assert ext == "jpg"
    assert (width, height) == (200, 100)
    with Image.open(io.BytesIO(out_bytes)) as verified:
        assert verified.format == "JPEG"
        assert verified.mode == "RGB"
        assert verified.size == (200, 100)


def test_scrape_pipeline_dedupe_validation_and_resume(tmp_path: Path, monkeypatch):
    """End-to-end async pipeline test with mocked provider & HTTP responses."""
    img_1 = make_image_bytes(200, 150, fmt="PNG", color=(255, 0, 0))
    img_2 = make_image_bytes(200, 150, fmt="PNG", color=(0, 255, 0))
    img_3 = make_image_bytes(200, 150, fmt="PNG", color=(0, 0, 255))
    tiny_img = make_image_bytes(32, 32, fmt="PNG", color=(255, 255, 0))

    payloads = {
        "https://img.test/1.png": img_1,
        "https://img.test/1_dup.png": img_1,  # exact duplicate bytes
        "https://img.test/bad.png": b"not-an-image-at-all",
        "https://img.test/tiny.png": tiny_img,
        "https://img.test/2.png": img_2,
        "https://img.test/3.png": img_3,
    }

    class FakeProvider(providers.ImageProvider):
        name = "fake"

        async def search(
            self,
            client: httpx.AsyncClient,
            query: str,
            *,
            safe_search: str = "moderate",
            max_pages: int = 30,
        ) -> AsyncIterator[providers.ImageCandidate]:
            del client, query, safe_search, max_pages
            for url in payloads:
                yield providers.ImageCandidate(url=url, source="fake", title=url)

    async def fake_fetch(client, url, *, max_bytes, retries, referer=""):
        del client, max_bytes, retries, referer
        return payloads.get(url)

    monkeypatch.setattr(scraper, "get_providers", lambda source: [FakeProvider()])
    monkeypatch.setattr(scraper, "fetch_image_bytes", fake_fetch)

    # First run: ask for 2 valid images >= 100x100 -> skips dup, corrupt, tiny, saves 2.
    cfg = scraper.ScrapeConfig(
        query="test leaf",
        count=2,
        directory=tmp_path,
        concurrency=1,
        min_width=100,
        min_height=100,
        convert_to="jpg",
    )
    stats1 = asyncio.run(scraper.scrape_images_async(cfg))
    assert stats1.saved == 2
    assert stats1.skipped_duplicate == 1
    assert stats1.skipped_filtered == 2  # corrupt + tiny

    manifest_path = tmp_path / "manifest.jsonl"
    lines1 = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines1) == 2
    assert all((tmp_path / rec["filename"]).exists() for rec in lines1)
    assert all(rec["format"] == "jpg" for rec in lines1)

    # Second run with resume=True: skips already-downloaded URLs/hashes, saves the remaining 3rd image.
    stats2 = asyncio.run(scraper.scrape_images_async(cfg))
    assert stats2.saved == 1
    lines2 = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines2) == 3
