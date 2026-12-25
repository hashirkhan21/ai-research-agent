"""CLI: python -m researcher "your question" --search local --out reports/"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import time
import unicodedata
from pathlib import Path

from .agent import ResearchAgent
from .llm import LLMClient, LLMError
from .tools import make_search


def slugify(question: str) -> str:
    """File name for a report; falls back to a timestamp when the question has no latin letters or digits.

    A long question is cut short and given a few characters of its hash, so two questions that start the
    same way ("...for a customer support assistant?" and "...for a sales assistant?") get two files.
    """
    # "Café in São Paulo" -> "cafe-in-sao-paulo" rather than "caf-in-s-o-paulo"
    ascii_q = unicodedata.normalize("NFKD", question).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_q.lower()).strip("-")
    if len(slug) > 60:
        slug = slug[:53].strip("-") + "-" + hashlib.sha1(question.strip().encode("utf-8")).hexdigest()[:6]
    return slug or time.strftime("report-%Y%m%d-%H%M%S")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Research a question and write a cited Markdown brief.")
    p.add_argument("question")
    p.add_argument("--search", default="local", choices=["local", "tavily", "brave"])
    p.add_argument("--corpus", help="folder of .md files for --search local")
    p.add_argument("--out", default="reports")
    p.add_argument("--max-sources", type=int, default=10)
    p.add_argument("--rounds", type=int, default=2, help="search rounds including reflection")
    a = p.parse_args(argv)
    if not a.question.strip():
        p.error("the question is empty")
    if a.max_sources < 1 or a.rounds < 1:
        p.error("--max-sources and --rounds must be at least 1")
    key = {"tavily": "TAVILY_API_KEY", "brave": "BRAVE_API_KEY"}.get(a.search)
    if key and not os.getenv(key):
        p.error(f"--search {a.search} needs {key} set (or use --search local)")
    if a.search == "local" and a.corpus:
        if not Path(a.corpus).is_dir():
            p.error(f"--corpus {a.corpus!r} is not a folder")
        if not any(Path(a.corpus).glob("*.md")):
            p.error(f"--corpus {a.corpus!r} has no .md files in it")
    try:
        llm = LLMClient()
    except LLMError as exc:
        p.error(str(exc))
    out = Path(a.out)
    try:  # checked now: finding out after a run of paid searches and model calls would waste them
        out.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        p.error(f"--out {a.out!r} can't be used as the reports folder: {exc.strerror or exc}")

    print(f"research-agent: llm={llm.config.provider} search={a.search}")
    t0 = time.perf_counter()
    report = ResearchAgent(llm, make_search(a.search, a.corpus), max_sources=a.max_sources, max_rounds=a.rounds).run(a.question)
    slug = slugify(a.question)
    (out / f"{slug}.md").write_text(report.markdown, encoding="utf-8")
    (out / f"{slug}.trace.json").write_text(report.trace_json(), encoding="utf-8")
    print(f"\ndone in {time.perf_counter() - t0:.2f}s -> {out / (slug + '.md')} (+ .trace.json)")


if __name__ == "__main__":
    main()
