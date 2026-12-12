"""CLI: python -m researcher "your question" --search local --out reports/"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

from .agent import ResearchAgent
from .llm import LLMClient
from .tools import make_search


def main() -> None:
    p = argparse.ArgumentParser(description="Research a question and write a cited Markdown brief.")
    p.add_argument("question")
    p.add_argument("--search", default="local", choices=["local", "tavily", "brave"])
    p.add_argument("--corpus", help="folder of .md files for --search local")
    p.add_argument("--out", default="reports")
    p.add_argument("--max-sources", type=int, default=10)
    p.add_argument("--rounds", type=int, default=2, help="search rounds including reflection")
    a = p.parse_args()

    llm = LLMClient()
    print(f"research-agent: llm={llm.config.provider} search={a.search}")
    t0 = time.perf_counter()
    report = ResearchAgent(llm, make_search(a.search, a.corpus), max_sources=a.max_sources, max_rounds=a.rounds).run(a.question)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", a.question.lower()).strip("-")[:60]
    (out / f"{slug}.md").write_text(report.markdown, encoding="utf-8")
    (out / f"{slug}.trace.json").write_text(report.trace_json(), encoding="utf-8")
    print(f"\ndone in {time.perf_counter() - t0:.2f}s -> {out / (slug + '.md')} (+ .trace.json)")


if __name__ == "__main__":
    main()
