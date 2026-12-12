"""Tools the agent can call: web search (Tavily, Brave, or a local corpus) and page fetching."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import httpx

from .text import BM25, html_to_text


@dataclass
class SearchResult:
    url: str
    title: str
    snippet: str = ""


class LocalCorpus:
    """Offline search over markdown files with `url:` / `title:` front matter (used for the demo and tests)."""

    name = "local"

    def __init__(self, folder: str | Path):
        self.docs: dict[str, tuple[str, str]] = {}
        for path in sorted(Path(folder).glob("*.md")):
            raw = path.read_text(encoding="utf-8")
            meta, body = {}, raw
            m = re.match(r"---\n(.*?)\n---\n(.*)", raw, re.S)
            if m:
                body = m.group(2)
                for line in m.group(1).splitlines():
                    k, _, v = line.partition(":")
                    meta[k.strip()] = v.strip()
            url = meta.get("url", f"file://{path.name}")
            self.docs[url] = (meta.get("title", path.stem), body.strip())
        self._urls = list(self.docs)
        self._bm25 = BM25([f"{t} {b}" for t, b in self.docs.values()])

    def search(self, query: str, k: int = 5) -> list[SearchResult]:
        return [
            SearchResult(self._urls[i], self.docs[self._urls[i]][0], self.docs[self._urls[i]][1][:200])
            for i, _ in self._bm25.top(query, k)
        ]

    def fetch(self, url: str) -> tuple[str, str]:
        return self.docs[url]


class TavilySearch:
    name = "tavily"

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.environ["TAVILY_API_KEY"]

    def search(self, query: str, k: int = 5) -> list[SearchResult]:
        r = httpx.post("https://api.tavily.com/search", timeout=30,
                       json={"api_key": self.api_key, "query": query, "max_results": k})
        r.raise_for_status()
        return [SearchResult(x["url"], x.get("title", ""), x.get("content", "")) for x in r.json().get("results", [])]

    fetch = staticmethod(lambda url: fetch_page(url))


class BraveSearch:
    name = "brave"

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.environ["BRAVE_API_KEY"]

    def search(self, query: str, k: int = 5) -> list[SearchResult]:
        r = httpx.get("https://api.search.brave.com/res/v1/web/search", timeout=30,
                      params={"q": query, "count": k},
                      headers={"X-Subscription-Token": self.api_key, "Accept": "application/json"})
        r.raise_for_status()
        return [SearchResult(x["url"], x.get("title", ""), x.get("description", ""))
                for x in r.json().get("web", {}).get("results", [])]

    fetch = staticmethod(lambda url: fetch_page(url))


def fetch_page(url: str, max_bytes: int = 2_000_000) -> tuple[str, str]:
    """Download a web page and return (title, readable text). Only http(s) URLs."""
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"refusing to fetch non-http URL: {url}")
    with httpx.Client(follow_redirects=True, timeout=20,
                      headers={"User-Agent": "research-agent/0.1 (+https://github.com)"}) as c:
        r = c.get(url)
        r.raise_for_status()
        if "html" not in r.headers.get("content-type", "html"):
            return url, r.text[:max_bytes]
        return html_to_text(r.text[:max_bytes])


def make_search(backend: str, corpus: str | None = None):
    if backend == "local":
        return LocalCorpus(corpus or Path(__file__).resolve().parent.parent / "sample_data" / "corpus")
    if backend == "tavily":
        return TavilySearch()
    if backend == "brave":
        return BraveSearch()
    raise ValueError(f"unknown search backend {backend!r}")
