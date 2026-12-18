"""The research agent: plan -> search -> read -> take grounded notes -> reflect -> write -> verify.

Every note carries a verbatim quote from a fetched source. Quotes the model
invents (text that is not actually in the page) are dropped before writing,
and the final report is checked so every citation points at a real source.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
import re
import time
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from dataclasses import asdict, dataclass, field

from .llm import LLMClient, LLMError
from .text import BM25, sentences, tokens

# ------------------------------------------------------------------ data


@dataclass
class Source:
    id: int
    url: str
    title: str
    text: str


@dataclass
class Note:
    sub_question: str
    claim: str
    quote: str
    source_id: int


@dataclass
class Step:
    kind: str
    detail: str
    seconds: float


@dataclass
class Report:
    question: str
    sub_questions: list[str]
    markdown: str
    sources: list[Source]
    notes: list[Note]
    trace: list[Step]
    checks: dict = field(default_factory=dict)

    def trace_json(self) -> str:
        return json.dumps(
            {
                "question": self.question,
                "sub_questions": self.sub_questions,
                "steps": [asdict(s) for s in self.trace],
                "sources": [{"id": s.id, "url": s.url, "title": s.title} for s in self.sources],
                "notes": [asdict(n) for n in self.notes],
                "checks": self.checks,
            },
            indent=2,
        )


# --------------------------------------------------------------- prompts

PLAN_PROMPT = """You plan web research. Split the user's question into 3-5 focused sub-questions that together
answer it, and give 1-2 search queries for each. Return ONLY JSON:
{"sub_questions": [{"question": "...", "queries": ["...", "..."]}]}"""

NOTES_PROMPT = """You take research notes. Given a sub-question and one source text, return ONLY JSON:
{"notes": [{"claim": "one sentence in your words", "quote": "exact sentence copied from the source"}]}
Return at most 4 notes, only for facts that help answer the sub-question. The quote MUST be copied
character-for-character from the source. Return {"notes": []} if nothing is relevant."""

REFLECT_PROMPT = """You review research progress. Given the question and the notes gathered per sub-question,
return ONLY JSON: {"gaps": [{"sub_question": "...", "query": "a new search query"}]}
List at most 3 gaps, only where the notes clearly do not answer the sub-question. Return {"gaps": []} if covered."""

WRITE_PROMPT = """You write a concise research brief in Markdown using ONLY the numbered notes provided.
Structure: '## Summary' (3-4 sentences answering the question directly), then one '##' section per
sub-question, then '## Open questions'. Cite every factual sentence with the source number in square
brackets, like [2] or [1][3]. Do not use any facts that are not in the notes. Do not add a sources list."""

# ----------------------------------------------------------------- agent

_CITE_RE = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")


_TRACKING = {"fbclid", "gclid", "mc_cid", "mc_eid", "ref", "ref_src"}  # plus every utm_* parameter


def canonical_url(url: str) -> str:
    """One key per page: drops tracking params, fragments, "www.", default ports and trailing slashes.

    Search engines often return the same article as http/https, with and without "www." or with
    utm_ tags; without this it would be read, numbered and cited as two different sources.
    """
    parts = urlsplit(url.strip())
    if parts.scheme not in ("http", "https"):
        return url.strip()
    host = (parts.hostname or "").lower().removeprefix("www.")
    if parts.port and parts.port not in (80, 443):
        host = f"{host}:{parts.port}"
    query = urlencode(sorted((k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
                             if not (k.lower().startswith("utm_") or k.lower() in _TRACKING)))
    return urlunsplit(("https", host, parts.path.rstrip("/") or "/", query, ""))


def citation_ids(md: str) -> list[int]:
    """Every source number cited in a brief: [2], [1][3], and the [1, 3] / [1; 3] forms models often use."""
    return [int(x) for group in _CITE_RE.findall(md) for x in re.split(r"\s*[,;]\s*", group)]


def offline_plan(question: str) -> list[tuple[str, list[str]]]:
    """Template planner used when no LLM is configured. Handles 'A or B' / 'A vs B' questions specially."""
    q = question.strip().rstrip("?")
    m = re.search(r"(\S+)\s+(?:or|vs\.?|versus)\s+(\S+)(?:\s+(?:for|in|to)\s+(.+))?$", q, re.I)
    if m:
        a, b, ctx = m.group(1), m.group(2), (m.group(3) or "").strip()
        ctx_kw = " ".join(tokens(ctx))
        return [
            (f"How does {a} work?", [f"{a} how it works retrieves documents"]),
            (f"How does {b} work and what is it good for?", [f"{b} training weights good for"]),
            (f"How do the costs of {a} and {b} compare?", [f"cost {a} {b} upfront ongoing per request"]),
            (f"What risks and failure modes should you plan for?", [f"risk failure hallucination security {ctx_kw}"]),
            (f"Which should you choose{' for ' + ctx if ctx else ''}?", [f"start with {a} then {b} combine pattern {ctx_kw}"]),
        ]
    topic = " ".join(tokens(q))
    return [
        (f"What is it and how does it work? ({q})", [f"{topic} how it works"]),
        (f"What are the benefits? ({q})", [f"{topic} benefits advantages"]),
        (f"What are the costs, risks and limitations? ({q})", [f"{topic} costs risks limitations"]),
        (f"What do practitioners recommend? ({q})", [f"{topic} recommend best practice"]),
    ]


_OWN_SOURCES_RE = re.compile(r"^#{1,3}\s*(sources|references|bibliography)\b.*?(?=^#{1,2}\s|\Z)", re.I | re.M | re.S)


def clean_brief(md: str) -> str:
    """Tidy a model-written brief before the agent adds its own title, Sources list and checks.

    Models often wrap the answer in a ```markdown fence, repeat the question as a '# ' title, or add
    their own sources list despite being told not to; each would show up twice or as raw Markdown.
    """
    text = md.strip()
    fence = re.fullmatch(r"```[\w-]*\s*\n(.*?)\n?```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    text = re.sub(r"\A#\s[^\n]*\n+", "", text)  # a leading H1 title; the agent writes the question as the title
    text = _OWN_SOURCES_RE.sub("", text)
    return text.strip()


_TYPOGRAPHY = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201a": "'", "\u2032": "'",
                             "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u2033": '"',
                             "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u00a0": " ", "\u2026": "..."})


def normalize_quote(text: str) -> str:
    """Compare quotes the way a reader would: models routinely turn curly quotes, dashes and
    non-breaking spaces into plain ones, which made real quotes look invented."""
    return re.sub(r"\s+", " ", text.translate(_TYPOGRAPHY)).strip().lower()


def _key(sub_question: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", sub_question.lower()).split())


def md_link(title: str, url: str) -> str:
    """A Markdown link that survives page titles like "[PDF] Pricing" and URLs with brackets or spaces."""
    text = re.sub(r"([\\\[\]])", r"\\\1", " ".join(title.split()) or url)
    target = url.replace("<", "%3C").replace(">", "%3E").replace(" ", "%20")
    if "(" in target or ")" in target:
        target = f"<{target}>"
    return f"[{text}]({target})"


def checks_footer(checks: dict) -> str:
    """A short, honest note at the end of every brief, so a reader sees the checks without the trace file."""
    cited, total = checks["lines_with_citation"].split("/")
    lines = ["## Checks", "",
             f"- {cited} of {total} factual lines cite a source; {checks['sources_cited']} of "
             f"{checks['sources_read']} sources read are cited."]
    if checks["invalid_citations"]:
        bad = ", ".join(f"[{n}]" for n in checks["invalid_citations"])
        lines.append(f"- **Warning:** {bad} do not match any source that was read. Treat those lines as unsupported.")
    if cited != total:
        lines.append("- Lines without a citation are not backed by a source note.")
    return "\n".join(lines)


class ResearchAgent:
    def __init__(self, llm: LLMClient, search, results_per_query: int = 4, max_sources: int = 10,
                 max_rounds: int = 2, notes_per_sub_question: int = 3, workers: int = 4):
        self.llm, self.search = llm, search
        self.k, self.max_sources, self.max_rounds = results_per_query, max_sources, max_rounds
        self._searched: set[str] = set()
        self.notes_per_sq = notes_per_sub_question
        self.workers = workers  # parallel note-taking calls to the model
        self.sources: dict[str, Source] = {}
        self.trace: list[Step] = []
        self._used: set[str] = set()
        self._topic: set[str] = set()   # keywords of the question, for the offline relevance check
        self._skipped: set[str] = set()  # pages that failed to load or had too little text, this run

    # -- helpers
    def _log(self, kind: str, detail: str, t0: float) -> None:
        self.trace.append(Step(kind, detail, round(time.perf_counter() - t0, 3)))
        print(f"  [{kind}] {detail}")

    # -- 1. plan
    def plan(self, question: str) -> list[tuple[str, list[str]]]:
        t0 = time.perf_counter()
        if not self.llm.is_offline:
            try:
                data = self.llm.complete_json(PLAN_PROMPT, question, 800)
                plan, seen = [], set()
                for s in data["sub_questions"]:
                    sq = " ".join(str(s["question"]).split())
                    if not sq or sq.lower() in seen:  # a repeat would overwrite the first one's notes
                        continue
                    seen.add(sq.lower())
                    queries = [" ".join(q.split()) for q in (s.get("queries") or []) if isinstance(q, str)]
                    plan.append((sq, [q for q in queries if q][:2] or [sq]))
                plan = plan[:5]
                if plan:
                    self._log("plan", f"{len(plan)} sub-questions (llm)", t0)
                    return plan
            except (LLMError, KeyError, TypeError, AttributeError) as exc:
                print(f"  ! planning failed, using template plan: {exc}")
        plan = offline_plan(question)
        self._log("plan", f"{len(plan)} sub-questions (template)", t0)
        return plan

    # -- 2. search + read
    def gather(self, query: str) -> list[Source]:
        t0 = time.perf_counter()
        found = []
        self._searched.add(query.strip().lower())
        try:
            results = self.search.search(query, self.k)
        except Exception as exc:  # network/API errors should not kill the run
            self._log("search", f"{query!r} failed: {exc}", t0)
            return found
        for r in results:
            key = canonical_url(r.url)
            if key in self.sources:
                if self.sources[key] not in found:
                    found.append(self.sources[key])
                continue
            if key in self._skipped:  # failed or too short earlier in this run: a second try costs another timeout
                continue
            if len(self.sources) >= self.max_sources:
                break
            try:
                title, text = self.search.fetch(r.url)
            except Exception as exc:
                self._skipped.add(key)
                self._log("fetch", f"skip {r.url}: {exc}", t0)
                continue
            if len(text) < 200:
                self._skipped.add(key)
                continue
            src = Source(len(self.sources) + 1, r.url, title or r.title, text[:20000])
            self.sources[key] = src
            found.append(src)
        self._log("search", f"{query!r} -> {len(results)} results, {len(self.sources)} sources read so far", t0)
        return found

    # -- 3. notes
    def take_notes(self, sub_q: str, sources: list[Source], query: str = "") -> list[Note]:
        t0 = time.perf_counter()
        notes: list[Note] = []
        if not self.llm.is_offline:
            def read(src: Source) -> list[Note]:
                try:
                    data = self.llm.complete_json(NOTES_PROMPT, f"Sub-question: {sub_q}\n\nSource [{src.id}] {src.title}\n{src.text[:8000]}", 800)
                    raw = data.get("notes") if isinstance(data, dict) else None
                    if not isinstance(raw, list):
                        raise LLMError(f"expected a list of notes, got {type(raw).__name__}")
                    return [Note(sub_q, str(n.get("claim") or n["quote"]), str(n["quote"]), src.id)
                            for n in raw if isinstance(n, dict) and n.get("quote")]
                except LLMError as exc:
                    print(f"  ! notes failed for source {src.id}: {exc}")
                    return []

            # One model call per source; they are independent, so run a few at once. map keeps source order.
            with ThreadPoolExecutor(max_workers=max(1, min(self.workers, len(sources) or 1))) as pool:
                for found in pool.map(read, sources):
                    notes.extend(found)
        else:
            # The plan's generic words ("costs risks limitations") match almost any page. If none of the pages
            # found for this sub-question shares a keyword with the question itself, the search missed the
            # topic, and quoting them would answer a different question.
            if self._topic and not any(self._topic & set(tokens(f"{src.title} {src.text}")) for src in sources):
                sources = []
            cands = [(s, src) for src in sources for s in sentences(src.text) if s not in self._used]
            if cands:
                bm = BM25([c[0] for c in cands])
                for i, _ in bm.top(f"{sub_q} {query}", self.notes_per_sq):
                    s, src = cands[i]
                    notes.append(Note(sub_q, s, s, src.id))
                    self._used.add(s)
        kept, seen = [], set()
        for n in notes:
            if self._grounded(n) and (key := (n.source_id, normalize_quote(n.quote))) not in seen:
                seen.add(key)  # a model often returns the same sentence for two claims: one bullet is enough
                kept.append(n)
        dropped = sum(not self._grounded(n) for n in notes)
        self._log("notes", f"{len(kept)} grounded notes{f', {dropped} dropped (quote not in source)' if dropped else ''} for: {sub_q[:60]}", t0)
        return kept[: self.notes_per_sq + 2]

    def _grounded(self, n: Note) -> bool:
        src = next((s for s in self.sources.values() if s.id == n.source_id), None)
        return bool(src and n.quote.strip() and normalize_quote(n.quote) in normalize_quote(src.text))

    # -- 4. reflect
    def reflect(self, question: str, notes_by_sq: dict[str, list[Note]]) -> list[tuple[str, str]]:
        t0 = time.perf_counter()
        gaps: list[tuple[str, str]] = []
        if not self.llm.is_offline:
            try:
                summary = {sq: [n.claim for n in ns] for sq, ns in notes_by_sq.items()}
                data = self.llm.complete_json(REFLECT_PROMPT, json.dumps({"question": question, "notes": summary}), 500)
                # Models echo the sub-question back with small changes (case, spacing, a dropped "?"),
                # so match it loosely to the planned one instead of dropping the gap.
                known = {_key(sq): sq for sq in notes_by_sq}
                for g in data.get("gaps", []) if isinstance(data.get("gaps"), list) else []:
                    if isinstance(g, dict) and isinstance(g.get("query"), str) and g["query"].strip():
                        sq = known.get(_key(str(g.get("sub_question", ""))))
                        if sq:
                            gaps.append((sq, " ".join(g["query"].split())))
                gaps = gaps[:3]
            except (LLMError, KeyError, TypeError, AttributeError) as exc:
                print(f"  ! reflection failed: {exc}")
        else:
            gaps = [(sq, " ".join(tokens(sq))) for sq, ns in notes_by_sq.items() if len(ns) < 2]
        self._log("reflect", f"{len(gaps)} gaps to research further", t0)
        return gaps

    # -- 5. write
    def write(self, question: str, notes_by_sq: dict[str, list[Note]]) -> str:
        t0 = time.perf_counter()
        if not self.llm.is_offline:
            numbered = "\n".join(
                f"- [{n.source_id}] ({sq}) {n.claim}" for sq, ns in notes_by_sq.items() for n in ns
            )
            try:
                md = clean_brief(self.llm.complete(WRITE_PROMPT, f"Question: {question}\n\nNotes:\n{numbered}", 2000))
                if md:
                    self._log("write", "report drafted (llm)", t0)
                    return md
                print("  ! writer returned an empty brief, using extractive report")
            except LLMError as exc:
                print(f"  ! writing failed, using extractive report: {exc}")
        parts = ["## Summary", "", "_Extractive summary (offline mode): the most relevant sentences from the sources, quoted as written._", ""]
        for sq, ns in notes_by_sq.items():
            if ns:
                parts.append(f"- {ns[0].quote} [{ns[0].source_id}]")
        if not any(notes_by_sq.values()):
            parts.append("- The sources searched had nothing on this question.")
        for sq, ns in notes_by_sq.items():
            parts += ["", f"## {sq.split(' (')[0]}", ""]
            for n in ns[1:]:
                parts.append(f"- {n.quote} [{n.source_id}]")
        thin = [sq.split(" (")[0] for sq, ns in notes_by_sq.items() if len(ns) < 2]
        parts += ["", "## Open questions", ""]
        parts += [f"- Sources found little on: {t}" for t in thin] or ["- None flagged by the agent."]
        self._log("write", "report assembled (extractive)", t0)
        return "\n".join(parts)

    # -- 6. verify
    def verify(self, md: str) -> dict:
        ids = {s.id for s in self.sources.values()}
        cited = citation_ids(md)
        bad = sorted({c for c in cited if c not in ids})
        body = [l for l in md.splitlines() if l.strip() and not l.startswith(("#", "_")) and "Open questions" not in l]
        factual = [l for l in body if not l.startswith("- Sources found little") and not l.startswith("- None flagged")]
        with_cite = [l for l in factual if citation_ids(l)]
        return {
            "citations": len(cited),
            "invalid_citations": bad,
            "sources_cited": len(set(cited) & ids),
            "sources_read": len(ids),
            "lines_with_citation": f"{len(with_cite)}/{len(factual)}",
        }

    # -- the loop
    def run(self, question: str) -> Report:
        self.sources, self.trace, self._used, self._searched = {}, [], set(), set()
        self._topic, self._skipped = set(tokens(question)), set()
        plan = self.plan(question)
        notes_by_sq: dict[str, list[Note]] = {}
        for sq, queries in plan:
            found: dict[int, Source] = {}
            for q in queries:
                for s in self.gather(q):
                    found[s.id] = s
            notes_by_sq[sq] = self.take_notes(sq, list(found.values()), " ".join(queries))
        for _ in range(self.max_rounds - 1):
            # A query already run returns the same pages, so a repeated gap would only burn a round.
            gaps = [(sq, q) for sq, q in self.reflect(question, notes_by_sq)
                    if q.strip().lower() not in self._searched]
            if not gaps:
                break
            for sq, q in gaps:
                extra = self.take_notes(sq, self.gather(q), q)
                have = {(n.source_id, n.quote) for n in notes_by_sq[sq]}
                notes_by_sq[sq] += [n for n in extra if (n.source_id, n.quote) not in have]
        md = self.write(question, notes_by_sq)
        used = sorted(set(citation_ids(md)))
        srcs = sorted(self.sources.values(), key=lambda s: s.id)
        refs = "\n".join(f"{s.id}. {md_link(s.title, s.url)}" for s in srcs if s.id in used)
        checks = self.verify(md)
        full = f"# {question}\n\n{md}\n\n## Sources\n\n{refs}\n\n{checks_footer(checks)}\n"
        self.trace.append(Step("verify", json.dumps(checks), 0.0))
        print(f"  [verify] {checks}")
        notes = [n for ns in notes_by_sq.values() for n in ns]
        return Report(question, [sq for sq, _ in plan], full, srcs, notes, self.trace, checks)
