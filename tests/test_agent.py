import json
from pathlib import Path

import pytest

from researcher.agent import Note, ResearchAgent, citation_ids, clean_brief, offline_plan
from researcher.llm import LLMClient, LLMConfig
from researcher.text import BM25, html_to_text, sentences
from researcher.tools import LocalCorpus

CORPUS = Path(__file__).resolve().parent.parent / "sample_data" / "corpus"
Q = "Should a small business use RAG or fine-tuning for a customer support assistant?"


def offline():
    return LLMClient(LLMConfig(provider="offline"))


class ScriptedLLM(LLMClient):
    """Fake model that answers by prompt type, so the LLM code path runs without a network."""

    def __init__(self):
        self.config = LLMConfig(provider="fake", model="fake")
        self.calls = []

    def complete(self, system, user, max_tokens=1024):
        self.calls.append(system[:20])
        if system.startswith("You plan"):
            return json.dumps({"sub_questions": [
                {"question": "What does RAG cost?", "queries": ["RAG cost per request"]},
                {"question": "What is fine-tuning good for?", "queries": ["fine-tuning good for"]},
            ]})
        if system.startswith("You take research notes"):
            if "[1]" in user:
                return json.dumps({"notes": [
                    {"claim": "real", "quote": user.split("\n")[3].split(". ")[0]},       # copied from source
                    {"claim": "invented", "quote": "RAG is always 90% cheaper than fine-tuning."},  # not in source
                ]})
            return json.dumps({"notes": []})
        if system.startswith("You review"):
            return json.dumps({"gaps": []})
        return "## Summary\n\nRAG costs are mostly ongoing [1]. Made-up source [9]."


def test_offline_plan_handles_comparisons():
    plan = offline_plan(Q)
    assert len(plan) == 5 and plan[0][0] == "How does RAG work?"
    assert "customer support assistant" in plan[-1][0]


def test_offline_run_cites_only_real_relevant_sources():
    agent = ResearchAgent(offline(), LocalCorpus(CORPUS))
    report = agent.run(Q)
    assert report.checks["invalid_citations"] == []
    cited, total = map(int, report.checks["lines_with_citation"].split("/"))
    assert cited == total and total > 5
    assert "winter-roses" not in report.markdown  # the off-topic document is never cited
    assert report.markdown.count("](https://") == report.checks["sources_cited"]


def test_invented_quotes_are_dropped_and_bad_citations_flagged():
    llm = ScriptedLLM()
    report = ResearchAgent(llm, LocalCorpus(CORPUS)).run(Q)
    claims = [n.claim for n in report.notes]
    assert "real" in claims and "invented" not in claims
    assert report.checks["invalid_citations"] == [9]
    assert "**Warning:** [9] do not match any source" in report.markdown.split("## Checks")[1]


def test_grounding_ignores_whitespace_differences():
    agent = ResearchAgent(offline(), LocalCorpus(CORPUS))
    agent.gather("RAG how it works")
    src = next(iter(agent.sources.values()))
    first = sentences(src.text)[0]
    assert agent._grounded(Note("q", "c", "  " + first.replace(" ", "\n", 1), src.id))


def test_html_to_text_strips_navigation_and_scripts():
    title, text = html_to_text("<html><title>T</title><nav>menu</nav><script>x()</script><p>Hello world.</p></html>")
    assert title == "T" and "Hello world." in text and "menu" not in text and "x()" not in text


def test_bm25_ranks_relevant_doc_first():
    bm = BM25(["roses need mulch in winter", "retrieval augmented generation uses a vector database"])
    assert bm.top("vector database retrieval", 1)[0][0] == 1


def test_citation_ids_reads_grouped_forms():
    assert citation_ids("A [2]. B [1][3]. C [1, 4]. D [5; 6]. Year [2024 report] is not a citation.") == [2, 1, 3, 1, 4, 5, 6]


def test_grouped_citations_count_and_list_their_sources():
    class GroupedCitations(ScriptedLLM):
        def complete(self, system, user, max_tokens=1024):
            if system.startswith("You write"):
                return "## Summary\n\nRAG costs are mostly ongoing [1, 2].\nUnsupported line."
            return super().complete(system, user, max_tokens)

    report = ResearchAgent(GroupedCitations(), LocalCorpus(CORPUS)).run(Q)
    assert report.checks["lines_with_citation"] == "1/2"
    assert report.checks["sources_cited"] == 2 and report.checks["invalid_citations"] == []
    assert report.markdown.split("## Sources")[1].count("](") == 2  # both grouped sources are listed


def test_malformed_model_json_never_crashes_the_run():
    class Sloppy(ScriptedLLM):
        def complete(self, system, user, max_tokens=1024):
            if system.startswith("You plan"):
                return json.dumps({"sub_questions": "RAG vs fine-tuning"})   # a string, not a list
            if system.startswith("You take research notes"):
                if "[1]" in user:
                    quote = user.split("\n")[3].split(". ")[0]
                    return json.dumps({"notes": ["a bare string", {"claim": "no quote"}, {"quote": quote}]})
                return json.dumps({"notes": {"claim": "x"}})                  # a dict, not a list
            if system.startswith("You review"):
                return json.dumps({"gaps": ["not a dict", {"sub_question": "unknown"}]})
            return super().complete(system, user, max_tokens)

    report = ResearchAgent(Sloppy(), LocalCorpus(CORPUS)).run(Q)
    assert len(report.sub_questions) == 5  # fell back to the template plan
    assert report.notes and all(n.quote for n in report.notes)  # only usable notes kept, claim falls back to quote


def test_report_file_name_never_empty():
    from researcher.__main__ import slugify
    assert slugify("RAG or fine-tuning?") == "rag-or-fine-tuning"
    assert slugify("Café prices in São Paulo") == "cafe-prices-in-sao-paulo"
    assert slugify("كيف تعمل نماذج اللغة؟").startswith("report-")
    assert not slugify("a" * 59 + " b").endswith("-")
    long_a = slugify("Should a small business use RAG or fine-tuning for a customer support assistant?")
    long_b = slugify("Should a small business use RAG or fine-tuning for a customer sales assistant?")
    assert long_a != long_b and len(long_a) <= 60 and long_a.startswith("should-a-small-business-use-rag")


@pytest.mark.parametrize("argv, env, message", [
    (["   "], {}, "question is empty"),
    (["q", "--search", "tavily"], {}, "TAVILY_API_KEY"),
    (["q", "--search", "brave"], {}, "BRAVE_API_KEY"),
    (["q", "--max-sources", "0"], {}, "at least 1"),
    (["q", "--corpus", "no/such/dir"], {}, "is not a folder"),
    (["q", "--corpus", "tests"], {}, "has no .md files"),
    (["q"], {"LLM_PROVIDER": "openai"}, "LLM_MODEL"),
    (["q", "--out", "README.md"], {}, "can't be used as the reports folder"),  # a file, not a folder
])
def test_cli_explains_bad_setup(monkeypatch, capsys, argv, env, message):
    from researcher.__main__ import main
    for var in ("TAVILY_API_KEY", "BRAVE_API_KEY", "LLM_PROVIDER", "LLM_MODEL"):
        monkeypatch.delenv(var, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(SystemExit) as exit_info:
        main(argv)
    assert exit_info.value.code == 2 and message in capsys.readouterr().err


def test_offline_brief_ends_with_a_clean_checks_section():
    report = ResearchAgent(offline(), LocalCorpus(CORPUS)).run(Q)
    footer = report.markdown.split("## Checks")[1]
    assert "15 of 15 factual lines cite a source" in footer and "Warning" not in footer


@pytest.mark.parametrize("a, b", [
    ("https://www.example.com/post/", "http://example.com/post"),
    ("https://example.com/post?utm_source=x&id=3", "https://example.com/post?id=3#intro"),
    ("https://EXAMPLE.com:443/a?b=2&a=1", "https://example.com/a?a=1&b=2"),
])
def test_canonical_url_merges_the_same_page(a, b):
    from researcher.agent import canonical_url
    assert canonical_url(a) == canonical_url(b)


def test_canonical_url_keeps_different_pages_apart():
    from researcher.agent import canonical_url
    assert canonical_url("https://example.com/a?id=1") != canonical_url("https://example.com/a?id=2")
    assert canonical_url("https://example.com/a") != canonical_url("https://example.org/a")
    assert canonical_url("https://example.com/a?reference=7") != canonical_url("https://example.com/a")


def test_same_article_under_two_urls_is_one_source():
    from researcher.tools import SearchResult

    class TwoUrls:
        page = "Retrieval adds documents to the prompt so answers can cite them. " * 10

        def search(self, query, k):
            return [SearchResult("https://www.example.com/rag?utm_source=x", "RAG"),
                    SearchResult("http://example.com/rag/", "RAG (copy)")]

        def fetch(self, url):
            return "RAG", self.page

    agent = ResearchAgent(offline(), TwoUrls())
    assert len(agent.gather("rag")) == 1 and len(agent.sources) == 1


def test_reflection_never_repeats_a_search():
    corpus = LocalCorpus(CORPUS)
    queries = []

    class Counting:
        def search(self, q, k=5):
            queries.append(q.strip().lower())
            return corpus.search(q, k)

        fetch = staticmethod(corpus.fetch)

    class StuckReviewer(ScriptedLLM):  # keeps naming the same gap every round
        def complete(self, system, user, max_tokens=1024):
            if system.startswith("You review"):
                return json.dumps({"gaps": [{"sub_question": "What does RAG cost?", "query": "RAG pricing per month"}]})
            return super().complete(system, user, max_tokens)

    ResearchAgent(StuckReviewer(), Counting(), max_rounds=4).run(Q)
    assert queries.count("rag pricing per month") == 1
    assert len(queries) == len(set(queries))


def test_icon_titles_and_inline_svg_do_not_leak_into_the_page():
    html = ("<html><head><title>Pricing guide</title></head><body>"
            "<svg><title>Search icon</title><text>Q</text></svg>"
            "<p>Plans start at ten dollars.</p><template><p>hidden row</p></template>"
            "<svg><title>Close</title></svg><title>second title</title></body></html>")
    title, text = html_to_text(html)
    assert title == "Pricing guide"
    assert "Plans start at ten dollars." in text
    assert "icon" not in text and "hidden row" not in text and "Close" not in text


def test_clean_brief_removes_fences_titles_and_model_sources():
    raw = ("```markdown\n# RAG or fine-tuning?\n\n## Summary\n\nStart with RAG [1].\n\n"
           "## Sources\n\n1. Some page\n2. Another\n\n## Open questions\n\n- Cost at scale.\n```")
    out = clean_brief(raw)
    assert out.startswith("## Summary") and "```" not in out and "# RAG" not in out
    assert "Some page" not in out and "## Open questions" in out and "Cost at scale" in out
    assert clean_brief("## Summary\n\nPlain [2].") == "## Summary\n\nPlain [2]."
    assert clean_brief("## Summary\n\nSee references below [1].") == "## Summary\n\nSee references below [1]."


def test_notes_are_taken_in_parallel_but_kept_in_source_order():
    import threading
    import time as _time

    from researcher.agent import Source

    class SlowNotes(ScriptedLLM):
        def __init__(self):
            super().__init__()
            self.active = self.peak = 0
            self.lock = threading.Lock()

        def complete(self, system, user, max_tokens=1024):
            with self.lock:
                self.active += 1
                self.peak = max(self.peak, self.active)
            _time.sleep(0.05)
            with self.lock:
                self.active -= 1
            sid = user.split("Source [")[1].split("]")[0]
            return json.dumps({"notes": [{"claim": f"c{sid}", "quote": f"Fact number {sid} is stated here."}]})

    llm = SlowNotes()
    agent = ResearchAgent(llm, LocalCorpus(CORPUS), workers=4)
    srcs = [Source(i, f"https://e.example/{i}", f"t{i}", f"Intro. Fact number {i} is stated here. More.") for i in range(1, 7)]
    agent.sources = {s.url: s for s in srcs}
    t0 = _time.perf_counter()
    notes = agent.take_notes("q", srcs)
    assert llm.peak > 1 and _time.perf_counter() - t0 < 0.05 * 6
    assert [n.source_id for n in notes][:3] == [1, 2, 3]


def test_quotes_with_plain_typography_still_count_as_grounded():
    from researcher.agent import Source
    agent = ResearchAgent(offline(), LocalCorpus(CORPUS))
    src = Source(1, "https://e.example/a", "t", "It\u2019s the \u201cbest\u201d option \u2014 for now\u2026 at\u00a0least.")
    agent.sources = {src.url: src}
    assert agent._grounded(Note("q", "c", 'It\'s the "best" option - for now... at least.', 1))
    assert not agent._grounded(Note("q", "c", "It's the worst option.", 1))
    assert not agent._grounded(Note("q", "c", "   ", 1))


def test_abbreviations_do_not_split_a_sentence():
    text = ("According to the U.S. Census Bureau, retail sales rose 3% in 2024. "
            "Dr. Smith of Acme said growth will continue next year. Sales peaked on Jan. 5 and stayed flat after that.")
    assert sentences(text) == [
        "According to the U.S. Census Bureau, retail sales rose 3% in 2024.",
        "Dr. Smith of Acme said growth will continue next year.",
        "Sales peaked on Jan. 5 and stayed flat after that.",
    ]


def test_corpus_reads_windows_line_endings_and_quoted_titles(tmp_path):
    (tmp_path / "a.md").write_bytes(
        b'---\r\nurl: https://example.com/a\r\ntitle: "Pricing: a guide"\r\n---\r\nUsage pricing lowers churn.\r\n'
    )
    corpus = LocalCorpus(tmp_path)
    assert corpus.fetch("https://example.com/a") == ("Pricing: a guide", "Usage pricing lowers churn.")


def test_offline_report_says_so_when_the_sources_miss_the_topic():
    report = ResearchAgent(offline(), LocalCorpus(CORPUS)).run("zzqx flibber")
    assert "The sources searched had nothing on this question." in report.markdown
    assert report.notes == [] and report.checks["citations"] == 0


def test_a_page_that_failed_is_not_fetched_again_in_the_same_run():
    from researcher.tools import SearchResult

    fetched = []

    class Flaky:
        def search(self, query, k):
            return [SearchResult("https://slow.example/page", "Slow"), SearchResult("https://tiny.example/", "Tiny")]

        def fetch(self, url):
            fetched.append(url)
            if "slow" in url:
                raise TimeoutError("read timed out")
            return "Tiny", "too short"

    agent = ResearchAgent(offline(), Flaky())
    agent.gather("first query")
    agent.gather("second query")
    assert sorted(fetched) == ["https://slow.example/page", "https://tiny.example/"]


def test_a_repeated_or_empty_planned_sub_question_is_skipped():
    class Repeating(ScriptedLLM):
        def complete(self, system, user, max_tokens=1024):
            if system.startswith("You plan"):
                return json.dumps({"sub_questions": [
                    {"question": "What does RAG cost?", "queries": ["RAG cost per request"]},
                    {"question": "  ", "queries": ["anything"]},
                    {"question": "what does  RAG cost?", "queries": ["RAG pricing"]},
                    {"question": "What is fine-tuning good for?", "queries": ["", None]},
                ]})
            return super().complete(system, user, max_tokens)

    agent = ResearchAgent(Repeating(), LocalCorpus(CORPUS))
    assert agent.plan(Q) == [
        ("What does RAG cost?", ["RAG cost per request"]),
        ("What is fine-tuning good for?", ["What is fine-tuning good for?"]),
    ]


def test_the_same_quote_twice_from_one_source_is_one_note():
    class Repeats(ScriptedLLM):
        def complete(self, system, user, max_tokens=1024):
            if system.startswith("You take research notes") and "[1]" in user:
                quote = user.split("\n")[3].split(". ")[0]
                return json.dumps({"notes": [{"claim": "a", "quote": quote}, {"claim": "b", "quote": " " + quote + " "}]})
            return super().complete(system, user, max_tokens)

    report = ResearchAgent(Repeats(), LocalCorpus(CORPUS)).run(Q)
    pairs = [(n.source_id, " ".join(n.quote.split())) for n in report.notes if n.sub_question == "What does RAG cost?"]
    assert pairs and len(pairs) == len(set(pairs))


@pytest.mark.parametrize("title, url, expected", [
    ("Pricing", "https://a.example/p", "[Pricing](https://a.example/p)"),
    ("[PDF] Pricing  guide", "https://a.example/p", "[\\[PDF\\] Pricing guide](https://a.example/p)"),
    ("Wiki", "https://en.wiki.example/RAG_(AI)", "[Wiki](<https://en.wiki.example/RAG_(AI)>)"),
    ("", "https://a.example/a b", "[https://a.example/a b](https://a.example/a%20b)"),
])
def test_source_links_stay_valid_markdown(title, url, expected):
    from researcher.agent import md_link
    assert md_link(title, url) == expected


def test_a_gap_naming_its_sub_question_loosely_is_still_researched():
    corpus = LocalCorpus(CORPUS)
    queries = []

    class Counting:
        def search(self, q, k=5):
            queries.append(q)
            return corpus.search(q, k)

        fetch = staticmethod(corpus.fetch)

    class LooseReviewer(ScriptedLLM):
        def complete(self, system, user, max_tokens=1024):
            if system.startswith("You review"):
                return json.dumps({"gaps": [{"sub_question": "what does RAG cost", "query": "RAG  hosting cost"},
                                            {"sub_question": "Unknown question", "query": "ignored"},
                                            {"sub_question": "What does RAG cost?", "query": 7}]})
            return super().complete(system, user, max_tokens)

    ResearchAgent(LooseReviewer(), Counting(), max_rounds=2).run(Q)
    assert "RAG hosting cost" in queries and "ignored" not in queries
