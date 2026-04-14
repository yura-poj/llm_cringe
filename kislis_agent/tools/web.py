from __future__ import annotations

import ipaddress
from dataclasses import dataclass
from typing import Iterable
from urllib.parse import urlparse, urlunparse

import requests
from bs4 import BeautifulSoup
from duckduckgo_search import DDGS

from ..config import WebConfig


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str
    domain: str


@dataclass
class SearchBundle:
    results: list[SearchResult]
    offline: bool = False
    error: str = ""


class WebTools:
    def __init__(self, config: WebConfig) -> None:
        self.config = config

    def search(self, query: str) -> SearchBundle:
        query = query.strip()
        if not query:
            return SearchBundle(results=[])
        raw_results: list[SearchResult] = []
        try:
            with DDGS() as ddgs:
                for item in ddgs.text(query, max_results=self.config.max_results * 2):
                    if not isinstance(item, dict):
                        continue
                    raw_url = str(item.get("href", "")).strip()
                    normalized_url = self.normalize_url(raw_url)
                    if not normalized_url:
                        continue
                    domain = self.extract_domain(normalized_url)
                    raw_results.append(
                        SearchResult(
                            title=str(item.get("title", "")).strip(),
                            url=normalized_url,
                            snippet=str(item.get("body", "")).strip(),
                            domain=domain,
                        )
                    )
        except Exception as exc:
            return SearchBundle(results=[], offline=True, error=str(exc))

        return SearchBundle(
            results=self._dedupe(raw_results)[: self.config.max_results],
            offline=False,
        )

    def read_url(self, url: str) -> str:
        normalized = self.normalize_url(url)
        if not normalized:
            raise ValueError("Некорректный URL.")
        response = requests.get(
            normalized,
            timeout=self.config.request_timeout_seconds,
            headers={"User-Agent": self.config.user_agent},
        )
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.extract()
        parts = [line.strip() for line in soup.get_text("\n").splitlines() if line.strip()]
        text = "\n".join(parts)
        return text[: self.config.max_page_chars]

    def normalize_url(self, url: str) -> str:
        try:
            parsed = urlparse(url.strip())
        except Exception:
            return ""
        if parsed.scheme.lower() not in self.config.allowed_schemes:
            return ""
        host = (parsed.hostname or "").lower()
        if not host:
            return ""
        if host in set(self.config.blocked_domains):
            return ""
        try:
            ip = ipaddress.ip_address(host)
            if ip.is_private or ip.is_loopback or ip.is_link_local:
                return ""
        except ValueError:
            pass

        cleaned = parsed._replace(query="", fragment="")
        return urlunparse(cleaned)

    @staticmethod
    def extract_domain(url: str) -> str:
        parsed = urlparse(url)
        return (parsed.hostname or "").lower()

    def _dedupe(self, results: Iterable[SearchResult]) -> list[SearchResult]:
        deduped: list[SearchResult] = []
        seen_urls: set[str] = set()
        seen_domains: set[str] = set()
        for item in results:
            if item.url in seen_urls:
                continue
            if self.config.dedupe_by_domain and item.domain in seen_domains:
                continue
            seen_urls.add(item.url)
            seen_domains.add(item.domain)
            deduped.append(item)
        return deduped

    @staticmethod
    def search_to_context(bundle: SearchBundle) -> tuple[str, list[str]]:
        if bundle.offline:
            return (
                f"Интернет недоступен или поиск не сработал: {bundle.error or 'unknown error'}",
                [],
            )
        if not bundle.results:
            return ("По запросу ничего не найдено.", [])
        lines: list[str] = []
        citations: list[str] = []
        for idx, item in enumerate(bundle.results, start=1):
            lines.append(f"[{idx}] {item.title}")
            lines.append(f"URL: {item.url}")
            if item.snippet:
                lines.append(f"Snippet: {item.snippet}")
            lines.append("")
            citations.append(item.url)
        return ("\n".join(lines).strip(), citations)

