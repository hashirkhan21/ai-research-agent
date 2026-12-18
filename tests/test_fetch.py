"""fetch_page safety checks, with DNS and HTTP faked (no network)."""
import socket

import httpx
import pytest

from researcher.tools import FetchError, fetch_page


def _dns(monkeypatch, table):
    def fake(host, port, *a, **k):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (table[host], port))]
    monkeypatch.setattr(socket, "getaddrinfo", fake)


def _transport(handler):
    return httpx.MockTransport(handler)


HTML = b"<html><title>Pricing</title><nav>menu</nav><p>Plans start at 10 dollars a month.</p></html>"


def test_reads_a_public_html_page(monkeypatch):
    _dns(monkeypatch, {"news.example.com": "93.184.216.34"})
    t = _transport(lambda req: httpx.Response(200, content=HTML, headers={"content-type": "text/html; charset=utf-8"}))
    title, text = fetch_page("https://news.example.com/pricing", transport=t)
    assert title == "Pricing" and "10 dollars" in text and "menu" not in text


@pytest.mark.parametrize("ip", ["127.0.0.1", "10.0.0.5", "192.168.1.1", "169.254.169.254", "::1"])
def test_refuses_private_and_local_addresses(monkeypatch, ip):
    _dns(monkeypatch, {"internal.example.com": ip})
    t = _transport(lambda req: httpx.Response(200, content=HTML))
    with pytest.raises(FetchError, match="non-public"):
        fetch_page("http://internal.example.com/", transport=t)


def test_refuses_a_redirect_into_the_private_network(monkeypatch):
    _dns(monkeypatch, {"blog.example.com": "93.184.216.34", "metadata.internal": "169.254.169.254"})

    def handler(req):
        if req.url.host == "blog.example.com":
            return httpx.Response(302, headers={"location": "http://metadata.internal/latest/"})
        return httpx.Response(200, content=b"secret")

    with pytest.raises(FetchError, match="non-public"):
        fetch_page("https://blog.example.com/post", transport=_transport(handler))


def test_skips_binary_content(monkeypatch):
    _dns(monkeypatch, {"files.example.com": "93.184.216.34"})
    t = _transport(lambda req: httpx.Response(200, content=b"%PDF-1.7", headers={"content-type": "application/pdf"}))
    with pytest.raises(FetchError, match="content type"):
        fetch_page("https://files.example.com/report.pdf", transport=t)


def test_caps_how_much_is_read(monkeypatch):
    _dns(monkeypatch, {"big.example.com": "93.184.216.34"})
    t = _transport(lambda req: httpx.Response(200, content=b"x" * 50_000, headers={"content-type": "text/plain"}))
    _, text = fetch_page("https://big.example.com/huge.txt", max_bytes=1_000, transport=t)
    assert len(text) == 1_000


def test_rejects_non_http_schemes():
    with pytest.raises(FetchError):
        fetch_page("file:///etc/passwd")


def test_table_cells_and_block_tags_do_not_glue_words_together():
    from researcher.text import html_to_text

    _, text = html_to_text(
        "<table><tr><td>Plan</td><td>Price</td></tr><tr><td>Pro</td><td>$20</td></tr></table>"
        "<h4>Limits</h4><p>Ten seats.</p><section>Annual billing.</section>"
    )
    lines = [line for line in text.splitlines() if line]
    assert lines == ["Plan Price", "Pro $20", "Limits", "Ten seats.", "Annual billing."]


@pytest.mark.parametrize("ctype, body, expected", [
    ("text/html", '<meta charset="windows-1252"><p>The \u201cfree tier\u201d ends.</p>'.encode("cp1252"),
     "The \u201cfree tier\u201d ends."),
    ("text/html; charset=utf8mb4", "<p>Caf\u00e9 pricing.</p>".encode("utf-8"), "Caf\u00e9 pricing."),
    ("text/html", "<p>Caf\u00e9 pricing.</p>".encode("utf-8"), "Caf\u00e9 pricing."),
])
def test_page_charset_comes_from_the_header_or_the_meta_tag(monkeypatch, ctype, body, expected):
    _dns(monkeypatch, {"example.com": "93.184.216.34"})
    t = _transport(lambda req: httpx.Response(200, headers={"content-type": ctype}, content=body))
    _, text = fetch_page("https://example.com/p", transport=t)
    assert text == expected


@pytest.mark.parametrize("ctype, body, title", [
    ("text/plain", b"Plain notes about pricing.", ""),
    ("text/markdown", b"Intro line\n\n# Pricing guide #\n\nPlans start at 10 dollars.", "Pricing guide"),
    ("text/markdown", b"No heading here.", ""),
])
def test_text_pages_do_not_use_the_url_as_their_title(monkeypatch, ctype, body, title):
    _dns(monkeypatch, {"docs.example.com": "93.184.216.34"})
    t = _transport(lambda req: httpx.Response(200, content=body, headers={"content-type": ctype}))
    got, text = fetch_page("https://docs.example.com/pricing.txt", transport=t)
    assert got == title and text == body.decode()
