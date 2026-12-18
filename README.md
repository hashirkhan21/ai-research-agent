# Research Agent: question in, cited brief out

[![tests](https://github.com/hashirkhan21/ai-research-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/hashirkhan21/ai-research-agent/actions/workflows/tests.yml)

An AI agent that takes a research question, breaks it into sub-questions, searches the web, reads the pages,
takes notes backed by exact quotes, checks for gaps and searches again, then writes a Markdown brief where
every factual line cites its source. Built for market research, competitor scans, due-diligence summaries
and "what should we choose" questions, where a client needs an answer they can verify.

## Why it can be trusted

- **Grounded notes**: every note carries a verbatim quote from a page the agent actually fetched. Quotes the
  model invents are detected (the text is not in the source) and dropped before the report is written.
  With a model configured, sources are read four at a time (`workers=4`), so note-taking is not one long queue.
- **Citation check**: after writing, the agent verifies that every `[n]` points to a real source and counts
  how many factual lines carry a citation. The result ends every brief in a `## Checks` section, with a
  warning when a citation points at no source.
- **Full trace**: each run writes `*.trace.json` with the plan, every search, every note and its quote,
  and the checks, so a reviewer can see why the brief says what it says.
- **Safe fetching**: pages are read only from public http(s) hosts (checked again on every redirect, so a
  result cannot point the agent at `localhost`, a private network or a cloud metadata address), only HTML or
  plain text is read, and each page is capped at 2 MB.
- **Bounded**: caps on sources, results per query and research rounds keep cost and run time predictable.

## How it works

```mermaid
flowchart TD
    Q[Question] --> P[Plan: 3-5 sub-questions + search queries]
    P --> S[Search tool<br/>Tavily / Brave / local corpus]
    S --> F[Fetch + clean pages]
    F --> N[Take notes<br/>claim + exact quote]
    N --> G{Quote found<br/>in source?}
    G -- no --> X[Drop note]
    G -- yes --> R[Reflect: any gaps?]
    R -- gaps --> S
    R -- covered --> W[Write brief from notes only]
    W --> V[Verify citations]
    V --> O[report.md + trace.json]
```

| Module | Role |
| --- | --- |
| `researcher/agent.py` | The agent loop: plan, gather, notes, reflect, write, verify |
| `researcher/tools.py` | Search backends (Tavily, Brave, local corpus) and a safe page fetcher |
| `researcher/text.py` | HTML-to-text, sentence splitting, a dependency-free BM25 ranker |
| `researcher/llm.py` | One client for Anthropic, any OpenAI-compatible API, or offline mode |

## Run it

```bash
pip install -r requirements-dev.txt
python -m researcher "Should a small business use RAG or fine-tuning for a customer support assistant?"
pytest -q
```

With no keys this runs fully offline against `sample_data/corpus/` (eight short articles written for this
demo, on fictional `example` domains, one deliberately off-topic). In offline mode the planner uses
templates and the brief is **extractive**: it quotes the most relevant source sentences rather than writing
new prose.

For real research, set a model and a search API:

```bash
export LLM_PROVIDER=anthropic          # or openai (also Groq, Together, Ollama, vLLM via LLM_BASE_URL)
export LLM_MODEL=<a model your provider offers>
export LLM_API_KEY=...
export TAVILY_API_KEY=...              # or BRAVE_API_KEY with --search brave
python -m researcher "How are EU retailers using AI for demand forecasting?" --search tavily --max-sources 12
```

## Sample output

Run log (offline, sample corpus):

```
research-agent: llm=offline search=local
  [plan] 5 sub-questions (template)
  [search] 'RAG how it works retrieves documents' -> 4 results, 4 sources read so far
  [notes] 3 grounded notes for: How does RAG work?
  [search] 'fine-tuning training weights good for' -> 4 results, 5 sources read so far
  [notes] 3 grounded notes for: How does fine-tuning work and what is it good for?
  [search] 'cost RAG fine-tuning upfront ongoing per request' -> 4 results, 5 sources read so far
  [notes] 3 grounded notes for: How do the costs of RAG and fine-tuning compare?
  [search] 'risk failure hallucination security customer support assistant' -> 4 results, 7 sources read so far
  [notes] 3 grounded notes for: What risks and failure modes should you plan for?
  [search] 'start with RAG then fine-tuning combine pattern customer support assistant' -> 4 results, 7 sources read so far
  [notes] 3 grounded notes for: Which should you choose for a customer support assistant?
  [reflect] 0 gaps to research further
  [write] report assembled (extractive)
  [verify] {'citations': 15, 'invalid_citations': [], 'sources_cited': 5, 'sources_read': 7, 'lines_with_citation': '15/15'}

done in 0.00s -> reports/should-a-small-business-use-rag-or-fine-tuning-for-a-custome.md (+ .trace.json)
```

Excerpt of the brief it wrote (`reports/should-a-small-business-use-rag-or-fine-tuning-for-a-custome.md`):

```markdown
## How do the costs of RAG and fine-tuning compare?

- Fine-tuning has a larger upfront cost: preparing and labelling training data, running training jobs, and evaluating each new model version. [3]
- Once trained, a fine-tuned smaller model can be cheaper per request than a large model with long retrieved prompts. [3]

## Which should you choose for a customer support assistant?

- Teams that grounded their assistant in the help center through retrieval found it easier to keep answers current, because editing a help article immediately changed the assistant's answers. [6]
- Updating the assistant's knowledge only requires re-indexing documents, with no model training. [1]

## Sources

1. [Retrieval-augmented generation explained](https://docs.example.com/guides/retrieval-augmented-generation)
3. [Comparing the cost of RAG and fine-tuning](https://ai-economics.example.com/rag-vs-fine-tuning-costs)
6. [Lessons from deploying AI support assistants](https://cx-blog.example.net/ai-support-assistants-lessons)
```

The off-topic gardening article in the corpus is never cited.

## Tests

GitHub Actions runs the suite on Python 3.11 and 3.13 for every push and pull request (no API keys needed).

`pytest -q` runs the whole agent offline and with a scripted fake model. It checks that invented quotes are
dropped, that a citation to a source that does not exist is flagged, that the off-topic document is never
cited, and that HTML cleaning and BM25 ranking behave.
`tests/test_llm_client.py` fakes the HTTP layer to check the LLM client's retry rules: rate limits,
5xx errors and timeouts are retried, a bad key fails at once.
`tests/test_fetch.py` and `tests/test_search.py` fake DNS and HTTP to check page fetching (private
addresses, redirects, content types, size cap) and the Tavily / Brave clients (malformed results, retries).

The search APIs and model providers are only exercised through faked HTTP in these tests, and the sample
output above comes from offline mode; check a few briefs by hand when you first point it at live APIs.


## Extending

- Add a tool (arXiv, a company's Confluence, SEC filings) by giving it `search()` and `fetch()`.
- Swap the Markdown writer for a Google Doc or Notion page.
- Schedule weekly competitor briefs with cron or n8n and send the summary to Slack.
