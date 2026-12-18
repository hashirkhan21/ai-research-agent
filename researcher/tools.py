"""Tools the agent can call: web search (Tavily, Brave, or a local corpus) and page fetching."""
from __future__ import annotations

import ipaddress
import os
import re
import socket
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from .text import BM25, html_to_text


@dataclass
class SearchResult:
    url: str
    title: str
    snippet: str = ""


def _results(items, snippet_key: str, k: int) -> list[SearchResult]:
    """Turn a search API's result list into SearchResults, skipping entries that cannot be read.

    One malformed entry (no URL, a non-web link, a null title) used to raise and lose the whole query.
    """
    out: list[SearchResult] = []
    seen: set[str] = set()
    for x in items if isinstance(items, list) else []:
        if not isinstance(x, dict):
            continue
        url = str(x.get("url") or "").strip()
        if not url.lower().startswith(("http://", "https://")) or url in seen:
            continue
        seen.add(url)
        out.append(SearchResult(url, str(x.get("title") or ""), str(x.get(snippet_key) or "")))
        if len(out) >= k:
            break
    return out


class LocalCorpus:
    """Offline search over markdown files with `url:` / `title:` front matter (used for the demo and tests)."""

    name = "local"

    def __init__(self, folder: str | Path):
        self.docs: dict[str, tuple[str, str]] = {}
        for path in sorted(Path(folder).glob("*.md")):
            raw = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n")  # files saved on Windows
            meta, body = {}, raw
            m = re.match(r"---\n(.*?)\n---\n?(.*)", raw, re.S)
            if m:
                body = m.group(2)
                for line in m.group(1).splitlines():
                    k, _, v = line.partition(":")
                    v = v.strip()
                    if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":  # title: "A: B"
                        v = v[1:-1]
                    meta[k.strip()] = v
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


def _call_search_api(send, attempts: int = 3, sleep=time.sleep) -> httpx.Response:
    """Send a search API request, retrying rate limits (429), server errors and dropped connections.

    Search APIs on free or small plans return 429 under bursts; without a retry the whole query was lost.
    Other 4xx errors (a bad key, say) are raised straight away.
    """
    for attempt in range(1, attempts + 1):
        try:
            r = send()
        except httpx.TransportError:
            if attempt == attempts:
                raise
        else:
            if r.status_code != 429 and r.status_code < 500:
                r.raise_for_status()
                return r
            if attempt == attempts:
                r.raise_for_status()
            wait = r.headers.get("retry-after", "")
            if wait.isdigit():
                sleep(min(float(wait), 30))
                continue
        sleep(min(2 ** attempt, 30))
    raise RuntimeError("unreachable")


class TavilySearch:
    name = "tavily"

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.environ["TAVILY_API_KEY"]

    def search(self, query: str, k: int = 5) -> list[SearchResult]:
        r = _call_search_api(lambda: httpx.post("https://api.tavily.com/search", timeout=30,
                                                json={"api_key": self.api_key, "query": query, "max_results": k}))
        return _results((r.json() or {}).get("results"), "content", k)

    fetch = staticmethod(lambda url: fetch_page(url))


class BraveSearch:
    name = "brave"

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.environ["BRAVE_API_KEY"]

    def search(self, query: str, k: int = 5) -> list[SearchResult]:
        r = _call_search_api(lambda: httpx.get("https://api.search.brave.com/res/v1/web/search", timeout=30,
                                               params={"q": query, "count": k},
                                               headers={"X-Subscription-Token": self.api_key, "Accept": "application/json"}))
        return _results(((r.json() or {}).get("web") or {}).get("results"), "description", k)

    fetch = staticmethod(lambda url: fetch_page(url))


class FetchError(ValueError):
    pass


def _check_public_host(request: httpx.Request) -> None:
    """Refuse URLs that point at this machine or a private network (also checked on every redirect).

    Search results and redirects come from the open web, so a page could try to make the
    agent read http://127.0.0.1, a router admin page or a cloud metadata address.
    """
    if request.url.scheme not in ("http", "https"):
        raise FetchError(f"refusing to fetch non-http URL: {request.url}")
    host = request.url.host
    try:
        infos = socket.getaddrinfo(host, request.url.port or (443 if request.url.scheme == "https" else 80))
    except socket.gaierror as exc:
        raise FetchError(f"cannot resolve {host}: {exc}") from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if not ip.is_global:
            raise FetchError(f"refusing to fetch {host}: it resolves to a non-public address ({ip})")


_TEXT_TYPES = ("text/html", "application/xhtml+xml", "text/plain", "text/markdown")


_META_CHARSET = re.compile(rb"""<meta[^>]+charset\s*=\s*["']?\s*([\w.:-]+)""", re.I)


def _decode(body: bytes, charset: str | None, html: bool = True) -> str:
    """Decode with the header's charset, else the page's own <meta charset>, else UTF-8.

    Many older sites declare windows-1252 only in a meta tag; read as UTF-8 their curly quotes and
    accented letters turn into replacement characters, and quotes no longer match the source.
    An unknown charset name falls back to UTF-8 instead of failing the page.
    """
    if not charset and html and (m := _META_CHARSET.search(body[:4096])):
        charset = m.group(1).decode("ascii", "ignore")
    try:
        return body.decode(charset or "utf-8", errors="replace")
    except LookupError:
        return body.decode("utf-8", errors="replace")


def fetch_page(url: str, max_bytes: int = 2_000_000, transport: httpx.BaseTransport | None = None) -> tuple[str, str]:
    """Download a web page and return (title, readable text).

    Only public http(s) hosts, only HTML or plain text (a PDF or image would come back as
    noise), and at most ``max_bytes`` are read, however large the response is.
    """
    if not url.startswith(("http://", "https://")):
        raise FetchError(f"refusing to fetch non-http URL: {url}")
    with httpx.Client(follow_redirects=True, max_redirects=5, timeout=20, transport=transport,
                      event_hooks={"request": [_check_public_host]},
                      headers={"User-Agent": "research-agent/0.1 (+https://github.com)"}) as c:
        with c.stream("GET", url) as r:
            r.raise_for_status()
            ctype = r.headers.get("content-type", "text/html").split(";")[0].strip().lower()
            if ctype not in _TEXT_TYPES:
                raise FetchError(f"skipping {url}: unsupported content type {ctype}")
            body = b""
            for chunk in r.iter_bytes():
                body += chunk
                if len(body) >= max_bytes:
                    break
            charset = r.charset_encoding  # only what the Content-Type header says, None if it says nothing
            text = _decode(body[:max_bytes], charset, html=ctype not in ("text/plain", "text/markdown"))
    if ctype in ("text/plain", "text/markdown"):
        # No <title> to read: a Markdown file's first heading, else "" so the search result's title is used
        # (the URL used to stand in as the title and showed up as such in the Sources list).
        heading = re.search(r"^#\s+(.+?)\s*#*\s*$", text[:4096], re.M) if ctype == "text/markdown" else None
        return (heading.group(1) if heading else ""), text
    return html_to_text(text)


def make_search(backend: str, corpus: str | None = None):
    if backend == "local":
        return LocalCorpus(corpus or Path(__file__).resolve().parent.parent / "sample_data" / "corpus")
    if backend == "tavily":
        return TavilySearch()
    if backend == "brave":
        return BraveSearch()
    raise ValueError(f"unknown search backend {backend!r}")
