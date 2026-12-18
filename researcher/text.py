"""Text utilities: HTML to text, sentence splitting, and a small BM25 ranker (no dependencies)."""
from __future__ import annotations

import math
import re
from collections import Counter
from html.parser import HTMLParser

STOP = set("""a an the and or but if of to in on for with by at from as is are was were be been being this that these
those it its into than then so such can could should would will may might do does did not no yes how what which who
whom why when where there their they them we our you your i he she his her about over under more most less very also
my me us please hi hello thanks
""".split())


def _stem(t: str) -> str:
    """Very light stemming so 'subscriptions' matches 'subscription' and 'shipped' matches 'ship'."""
    for suf, min_len in (("ies", 5), ("ing", 6), ("ed", 5), ("s", 4)):
        if t.endswith(suf) and len(t) >= min_len and not t.endswith("ss"):
            t = t[: -len(suf)] + ("y" if suf == "ies" else "")
            break
    if len(t) > 3 and t[-1] == t[-2] and t[-1] not in "aeiouls":
        t = t[:-1]
    return t


def tokens(text: str) -> list[str]:
    return [_stem(t) for t in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", text.lower()) if t not in STOP and len(t) > 1]


# A period after these is not the end of a sentence: "Dr. Smith", "the U.S. Census", "Jan. 5".
_NO_BREAK = re.compile(
    r"(?:\b(?:mr|mrs|ms|dr|prof|st|sr|jr|vs|no|fig|approx|est|dept|e\.g|i\.e|"
    r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)|\b[A-Z])\.$",
    re.I,
)


def sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    parts: list[str] = []
    for piece in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", text):
        if parts and _NO_BREAK.search(parts[-1]):
            parts[-1] += " " + piece
        else:
            parts.append(piece)
    return [p.strip() for p in parts if 30 <= len(p.strip()) <= 400]


class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "nav", "footer", "header", "aside", "noscript", "form", "svg", "template", "iframe"}
    # Tags that start a new line, so "<td>Pro</td><td>$20</td>" or "</h4><p>" don't glue words together.
    BLOCK = {"p", "li", "h1", "h2", "h3", "h4", "h5", "h6", "br", "div", "tr", "section", "article", "main",
             "blockquote", "pre", "ul", "ol", "dl", "dt", "dd", "table", "figcaption", "hr"}
    CELL = {"td", "th"}

    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self.depth = 0
        self.title = ""
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.depth += 1
        if tag == "title" and not self.depth and not self.title:  # not an <svg><title> icon label
            self._in_title = True
        if tag in self.BLOCK:
            self.parts.append("\n")
        elif tag in self.CELL:
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.depth:
            self.depth -= 1
        if tag in self.BLOCK:
            self.parts.append("\n")
        if tag == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self.depth:
            self.parts.append(data)


def html_to_text(html: str) -> tuple[str, str]:
    p = _TextExtractor()
    p.feed(html)
    text = re.sub(r"[ \t]*\n[ \t]*", "\n", "".join(p.parts))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return p.title.strip(), text.strip()


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs = [tokens(d) for d in docs]
        self.k1, self.b = k1, b
        self.avgdl = sum(map(len, self.docs)) / max(len(self.docs), 1)
        df = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in self.docs]

    def scores(self, query: str) -> list[float]:
        q = tokens(query)
        out = []
        for tf, d in zip(self.tf, self.docs):
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / (self.avgdl or 1)))
            out.append(s)
        return out

    def top(self, query: str, k: int) -> list[tuple[int, float]]:
        ranked = sorted(enumerate(self.scores(query)), key=lambda x: -x[1])
        return [(i, s) for i, s in ranked[:k] if s > 0]
