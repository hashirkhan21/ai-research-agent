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


def _resp(code, headers=None):
    return httpx.Response(code, json={"results": [{"url": "https://ok.example/1"}]}, headers=headers or {},
                          request=httpx.Request("POST", "https://api.example.com"))


def test_search_api_retries_rate_limits_and_server_errors():
    from researcher.tools import _call_search_api
    waits = []
    replies = iter([_resp(429, {"retry-after": "3"}), _resp(503), _resp(200)])
    r = _call_search_api(lambda: next(replies), sleep=waits.append)
    assert r.status_code == 200 and waits == [3.0, 4]


def test_search_api_gives_up_and_does_not_retry_bad_keys():
    import pytest

    from researcher.tools import _call_search_api
    calls = []

    def bad_key():
        calls.append(1)
        return _resp(401)

    with pytest.raises(httpx.HTTPStatusError):
        _call_search_api(bad_key, sleep=lambda s: None)
    assert len(calls) == 1
    with pytest.raises(httpx.HTTPStatusError):
        _call_search_api(lambda: _resp(500), attempts=2, sleep=lambda s: None)

    def drop():
        raise httpx.ConnectError("reset")

    with pytest.raises(httpx.ConnectError):
        _call_search_api(drop, attempts=2, sleep=lambda s: None)
