"""Search API responses are parsed defensively (HTTP faked, no network)."""
import httpx

from researcher import tools
from researcher.tools import BraveSearch, TavilySearch

MESSY = [
    {"url": "https://a.example.com/1", "title": "One", "content": "first", "description": "first"},
    {"title": "no url at all"},
    {"url": "javascript:alert(1)", "title": "not a web page"},
    {"url": "https://a.example.com/1", "title": "duplicate"},
    {"url": "https://b.example.com/2", "title": None, "content": None, "description": None},
    "not even a dict",
    {"url": "https://c.example.com/3", "title": "Three"},
]


def _fake(monkeypatch, payload):
    def respond(*a, **k):
        return httpx.Response(200, json=payload, request=httpx.Request("GET", "https://api.example.com"))
    monkeypatch.setattr(tools.httpx, "post", respond)
    monkeypatch.setattr(tools.httpx, "get", respond)


def test_tavily_skips_unreadable_results(monkeypatch):
    _fake(monkeypatch, {"results": MESSY})
    got = TavilySearch(api_key="x").search("q", k=5)
    assert [r.url for r in got] == ["https://a.example.com/1", "https://b.example.com/2", "https://c.example.com/3"]
    assert got[0].snippet == "first" and got[1].title == "" and got[1].snippet == ""


def test_brave_skips_unreadable_results_and_respects_k(monkeypatch):
    _fake(monkeypatch, {"web": {"results": MESSY}})
    got = BraveSearch(api_key="x").search("q", k=2)
    assert [r.url for r in got] == ["https://a.example.com/1", "https://b.example.com/2"]


def test_empty_or_odd_responses_give_no_results(monkeypatch):
    for payload in ({}, {"results": None}, {"web": None}, {"results": "oops"}):
        _fake(monkeypatch, payload)
        assert TavilySearch(api_key="x").search("q") == []
        assert BraveSearch(api_key="x").search("q") == []
