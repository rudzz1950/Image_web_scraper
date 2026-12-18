"""Async image search providers for Image Web Scraper."""

from __future__ import annotations

import asyncio
import html
import json
import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import AsyncIterator, Iterable
from urllib.parse import urlparse

import httpx

logger = logging.getLogger(__name__)

BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

API_USER_AGENT = "ImageWebScraper/2.0 (https://github.com/rudzz1950/Web-scraper)"


@dataclass(frozen=True)
class ImageCandidate:
    """A single candidate image discovered by a search provider."""

    url: str
    source: str
    title: str = ""
    page_url: str = ""
    license: str = ""
    creator: str = ""
    width: int | None = None
    height: int | None = None


def is_valid_http_url(url: str) -> bool:
    """Return True if *url* is an http/https URL with a valid network host."""
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


class ImageProvider(ABC):
    """Abstract base class for paginated async image search providers."""

    name: str = "base"

    @abstractmethod
    async def search(
        self,
        client: httpx.AsyncClient,
        query: str,
        *,
        safe_search: str = "moderate",
        max_pages: int = 30,
    ) -> AsyncIterator[ImageCandidate]:
        """Yield candidate images for *query* across paginated results."""
        if False:  # pragma: no cover
            yield


class BingProvider(ImageProvider):
    """Bing Images async HTML/JSON provider."""

    name = "bing"
    _ENDPOINT = "https://www.bing.com/images/async"
    _PAGE_SIZE = 35
    _IUSC_PATTERN = re.compile(r'class="iusc"[^>]*?\bm="([^"]+)"')
    _MURL_FALLBACK_PATTERN = re.compile(r'murl&quot;:&quot;(https?://[^&]+?)&quot;')
    _SAFE_MAP = {
        "strict": "strict",
        "moderate": "demote",
        "off": "off",
    }

    async def search(
        self,
        client: httpx.AsyncClient,
        query: str,
        *,
        safe_search: str = "moderate",
        max_pages: int = 30,
    ) -> AsyncIterator[ImageCandidate]:
        seen_urls: set[str] = set()
        consecutive_empty = 0
        adlt = self._SAFE_MAP.get(safe_search, "demote")

        for page in range(max_pages):
            first = page * self._PAGE_SIZE + 1
            params = {
                "q": query,
                "first": first,
                "count": self._PAGE_SIZE,
                "mmasync": 1,
                "adlt": adlt,
            }
            headers = {
                "User-Agent": BROWSER_USER_AGENT,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9",
                "Referer": "https://www.bing.com/images/search",
            }
            try:
                response = await client.get(self._ENDPOINT, params=params, headers=headers)
            except httpx.HTTPError as exc:
                logger.warning("Bing request failed on page %d: %s", page + 1, exc)
                break

            if response.status_code == 429:
                logger.warning("Bing rate-limited (HTTP 429) on page %d.", page + 1)
                break
            if response.status_code != 200:
                logger.warning(
                    "Bing returned HTTP %d on page %d.", response.status_code, page + 1
                )
                break

            candidates = self._parse_html(response.text)
            new_count = 0
            for candidate in candidates:
                if candidate.url not in seen_urls and is_valid_http_url(candidate.url):
                    seen_urls.add(candidate.url)
                    new_count += 1
                    yield candidate

            if new_count == 0:
                consecutive_empty += 1
                if consecutive_empty >= 2:
                    logger.debug("Bing exhausted after page %d.", page + 1)
                    break
            else:
                consecutive_empty = 0

            await asyncio.sleep(0.25)

    @classmethod
    def _parse_html(cls, html_text: str) -> list[ImageCandidate]:
        results: list[ImageCandidate] = []
        matches = cls._IUSC_PATTERN.findall(html_text)
        if matches:
            for raw_meta in matches:
                try:
                    meta = json.loads(html.unescape(raw_meta))
                except json.JSONDecodeError:
                    continue
                url = meta.get("murl")
                if not url:
                    continue
                results.append(
                    ImageCandidate(
                        url=url,
                        source=cls.name,
                        title=str(meta.get("t") or ""),
                        page_url=str(meta.get("purl") or ""),
                    )
                )
            return results

        # Fallback regex if markup attributes shift slightly.
        for raw_url in cls._MURL_FALLBACK_PATTERN.findall(html_text):
            results.append(
                ImageCandidate(
                    url=html.unescape(raw_url),
                    source=cls.name,
                )
            )
        return results


class OpenverseProvider(ImageProvider):
    """Openverse public Creative Commons image search API."""

    name = "openverse"
    _ENDPOINT = "https://api.openverse.org/v1/images/"
    _PAGE_SIZE = 20

    async def search(
        self,
        client: httpx.AsyncClient,
        query: str,
        *,
        safe_search: str = "moderate",
        max_pages: int = 20,
    ) -> AsyncIterator[ImageCandidate]:
        seen_urls: set[str] = set()
        # Unauthenticated Openverse API caps pagination at 20 pages.
        effective_max_pages = min(max_pages, 20)

        for page in range(1, effective_max_pages + 1):
            params: dict[str, str | int] = {
                "q": query,
                "page": page,
                "page_size": self._PAGE_SIZE,
            }
            if safe_search == "off":
                params["mature"] = "true"

            headers = {
                "User-Agent": API_USER_AGENT,
                "Accept": "application/json",
            }
            try:
                response = await client.get(self._ENDPOINT, params=params, headers=headers)
            except httpx.HTTPError as exc:
                logger.warning("Openverse request failed on page %d: %s", page, exc)
                break

            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After")
                logger.warning(
                    "Openverse rate-limited (HTTP 429, retry_after=%s) on page %d.",
                    retry_after,
                    page,
                )
                break
            if response.status_code != 200:
                logger.warning(
                    "Openverse returned HTTP %d on page %d.", response.status_code, page
                )
                break

            try:
                payload = response.json()
            except ValueError as exc:
                logger.warning("Openverse returned invalid JSON on page %d: %s", page, exc)
                break

            items = payload.get("results") or []
            if not items:
                break

            new_count = 0
            for item in items:
                url = item.get("url")
                if not url or url in seen_urls or not is_valid_http_url(url):
                    continue
                seen_urls.add(url)
                new_count += 1
                yield ImageCandidate(
                    url=url,
                    source=self.name,
                    title=str(item.get("title") or ""),
                    page_url=str(item.get("foreign_landing_url") or ""),
                    license=str(item.get("license") or ""),
                    creator=str(item.get("creator") or ""),
                    width=_safe_int(item.get("width")),
                    height=_safe_int(item.get("height")),
                )

            page_count = _safe_int(payload.get("page_count")) or 0
            if new_count == 0 or (page_count and page >= page_count):
                break

            await asyncio.sleep(0.35)


class WikimediaProvider(ImageProvider):
    """Wikimedia Commons public MediaWiki API provider."""

    name = "wikimedia"
    _ENDPOINT = "https://commons.wikimedia.org/w/api.php"
    _PAGE_SIZE = 50
    _ALLOWED_MIMES = {
        "image/jpeg",
        "image/png",
        "image/webp",
        "image/gif",
        "image/bmp",
    }

    async def search(
        self,
        client: httpx.AsyncClient,
        query: str,
        *,
        safe_search: str = "moderate",
        max_pages: int = 20,
    ) -> AsyncIterator[ImageCandidate]:
        del safe_search  # Wikimedia Commons search does not take a safe_search toggle.
        seen_urls: set[str] = set()
        gsroffset: int | None = None

        for page in range(max_pages):
            params: dict[str, str | int] = {
                "action": "query",
                "format": "json",
                "generator": "search",
                "gsrsearch": query,
                "gsrnamespace": 6,  # File: namespace
                "gsrlimit": self._PAGE_SIZE,
                "prop": "imageinfo",
                "iiprop": "url|size|mime|extmetadata",
            }
            if gsroffset is not None:
                params["gsroffset"] = gsroffset

            headers = {
                "User-Agent": API_USER_AGENT,
                "Accept": "application/json",
            }
            try:
                response = await client.get(self._ENDPOINT, params=params, headers=headers)
            except httpx.HTTPError as exc:
                logger.warning("Wikimedia request failed on page %d: %s", page + 1, exc)
                break

            if response.status_code != 200:
                logger.warning(
                    "Wikimedia returned HTTP %d on page %d.", response.status_code, page + 1
                )
                break

            try:
                payload = response.json()
            except ValueError as exc:
                logger.warning("Wikimedia returned invalid JSON on page %d: %s", page + 1, exc)
                break

            if "error" in payload:
                err_info = payload["error"].get("info", payload["error"])
                logger.warning("Wikimedia API error: %s", err_info)
                break

            pages = (payload.get("query") or {}).get("pages") or {}
            if not pages:
                break

            for page_obj in pages.values():
                info_list = page_obj.get("imageinfo") or []
                if not info_list:
                    continue
                info = info_list[0]
                mime = str(info.get("mime") or "").lower()
                if mime not in self._ALLOWED_MIMES:
                    continue
                url = info.get("url")
                if not url or url in seen_urls or not is_valid_http_url(url):
                    continue
                seen_urls.add(url)
                extmeta = info.get("extmetadata") or {}
                license_val = (extmeta.get("LicenseShortName") or {}).get("value", "")
                artist_val = (extmeta.get("Artist") or {}).get("value", "")
                yield ImageCandidate(
                    url=url,
                    source=self.name,
                    title=str(page_obj.get("title") or "").removeprefix("File:"),
                    page_url=str(info.get("descriptionurl") or ""),
                    license=str(license_val),
                    creator=_strip_html(str(artist_val)),
                    width=_safe_int(info.get("width")),
                    height=_safe_int(info.get("height")),
                )

            cont = payload.get("continue") or {}
            next_offset = _safe_int(cont.get("gsroffset"))
            if next_offset is None:
                break
            gsroffset = next_offset
            await asyncio.sleep(0.35)


PROVIDER_REGISTRY: dict[str, type[ImageProvider]] = {
    "bing": BingProvider,
    "openverse": OpenverseProvider,
    "wikimedia": WikimediaProvider,
}

AUTO_PROVIDER_ORDER: tuple[str, ...] = ("bing", "openverse", "wikimedia")


def get_providers(source: str) -> list[ImageProvider]:
    """Resolve a provider name ('auto', 'all', or comma-separated names) to instances."""
    normalized = source.strip().lower()
    if normalized in ("auto", "all"):
        names: Iterable[str] = AUTO_PROVIDER_ORDER
    else:
        names = [part.strip() for part in normalized.split(",") if part.strip()]

    providers: list[ImageProvider] = []
    seen: set[str] = set()
    for name in names:
        if name not in PROVIDER_REGISTRY:
            valid = ", ".join(("auto", "all", *PROVIDER_REGISTRY.keys()))
            raise ValueError(f"Unknown source '{name}'. Choose from: {valid}")
        if name not in seen:
            seen.add(name)
            providers.append(PROVIDER_REGISTRY[name]())
    if not providers:
        raise ValueError("At least one image source must be specified.")
    return providers


def _safe_int(value: object) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _strip_html(text: str) -> str:
    return re.sub(r"<[^>]+>", "", html.unescape(text)).strip()
