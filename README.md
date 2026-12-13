# Support agent over real help docs

A cited support agent over the **Plausible Analytics** public help center (153 pages, 1,196 chunks). It answers from the docs with links to the source page, looks up a customer's order when the question needs it, and **hands off to a human** when it isn't confident or the request is sensitive. A 102-question eval set scores every change, and CI fails a pull request when the scores drop.

![CI](https://github.com/FloraP277/support-agent-rag/actions/workflows/ci.yml/badge.svg)

Stack: Python · Postgres + **pgvector** (vector + full-text in one table) · **LangGraph** agent · Claude tool use (optional) · FastAPI · Langfuse tracing (optional) · GitHub Actions eval gate

## The problem

A SaaS support team answers the same questions every week, and the answers already sit in the public help center. They want an agent that answers those questions with a link to the source, checks the customer's order when needed, and passes anything it isn't sure about to a person with the context attached. A wrong billing answer costs more than a slow one, so "let me get someone" counts as a feature.

## Results

Measured on 102 questions (`evals/data/questions.jsonl` v1.0) with the **offline backend**: deterministic extractive answers, no API key, $0 per answer. The hand-off threshold was tuned on the 62-question **dev** split. The 40-question **test** split was scored after that and never used for tuning.

| metric | all 102 | dev (62) | test (40) |
|---|---|---|---|
| retrieval hit@5 (right page in top 5) | **94.4%** | 93.2% | 96.4% |
| answer accuracy (cites the right page **and** contains every required fact) | **66.7%** | 65.9% | 67.9% |
| order lookups correct | **100%** (15/15) | 100% | 100% |
| another customer's order leaked | **0** of 2 attempts | 0 | 0 |
| routing accuracy (answer / look up / hand off) | **95.1%** | 96.8% | 92.5% |
| hand-off precision | 91.7% | 100% | 80.0% |
| hand-off recall | 73.3% | 77.8% | 66.7% |
| answers sent without a citation | **0** | 0 | 0 |
| latency p50 / p95 (2 vCPU, offline) | 14 / 21 ms | 14 / 23 ms | 13 / 19 ms |
| cost per answer | $0 (offline) | | |

**By request type** (all 102): sensitive actions handed off **6/6**. Requests for a human handed off **3/3**. Questions the docs can't answer handed off only **2/6**. This is the weakest spot, covered under *What didn't work*.

### Retrieval: vector vs keyword vs hybrid (72 answerable questions)

| mode | hit@1 | hit@5 |
|---|---|---|
| keyword only (Postgres full-text, `ts_rank_cd`) | 73.6% | 90.3% |
| vector only (pgvector HNSW, cosine) | 77.8% | **95.8%** |
| **hybrid** (reciprocal rank fusion, used by the agent) | **79.2%** | 94.4% |

Hybrid search puts the right page **first** most often, which matters because the answer is built mainly from the top chunks. Vector-only finds one more page somewhere in the top 5 (69 of 72 vs 68). Keyword-only search loses on vague and misspelled questions.

### One change, measured: how answer sentences are picked

| version | answer accuracy (dev / test) | citation on right page (all) | p95 latency |
|---|---|---|---|
| v1: rank sentences by embedding similarity only | 65.9% / 57.1% | 90.3% | 28 ms |
| v2: 50% embedding + 50% keyword overlap, drop duplicate sentences | 65.9% / **67.9%** | 87.5% | 21 ms |

The change made no difference on dev and gained 3 answers on test (16 → 19 of 28). The test split is small, so I treat this as "not worse, possibly better" rather than a proven 11-point gain. It also cites a different page slightly more often. Both runs are saved in `evals/results/`.

### Choosing the hand-off threshold (dev split only)

The agent hands off when the best vector similarity is below a threshold. The sweep is in [`evals/results/threshold_sweep_dev.json`](evals/results/threshold_sweep_dev.json):

| threshold | answer acc. | good answers lost to hand-off | wrong answers stopped (of 9) |
|---|---|---|---|
| 0.20–0.30 | 65.9% | 0 | 7 |
| 0.40 | 65.9% | 1 | 7 |
| 0.50 | 59.1% | 6 | 7 |
| 0.60 | 52.3% | 12 | 8 |

I chose **0.30**, the top of the flat region: raising it further costs good answers and stops almost nothing extra. Similarity alone can't separate the off-topic questions it misses ("what's your company's annual revenue?" scores 0.59 against the ecommerce *revenue tracking* docs). That's a job for a model that reads the retrieved text, not for a threshold.

## What I built

```mermaid
flowchart LR
  D[Plausible docs<br/>pinned commit] --> I[ingest: clean MDX,<br/>chunk by heading] --> E[embed] --> P[(Postgres + pgvector<br/>vector + tsvector)]
  U[user + X-Customer-Id] --> API[FastAPI /chat] --> G{guard}
  G -- human / sensitive --> H[hand_off ➜ tickets]
  G --> A[agent policy] <--> T[tools]
  T --> S[search_docs: hybrid RRF] --> P
  T --> O[lookup_order<br/>scoped to customer] --> DB[(fake orders)]
  A --> V{validate citations}
  V -- none valid --> H
  V --> R[answer + linked sources]
```

- **Ingest** (`ingest.py`): reads the help center's own source repo at a pinned commit, so there's no crawling load on their site and every score is reproducible. It strips JSON-LD, MDX imports and JSX, then chunks **by heading** (most chunks are well under 300 tokens). Each chunk keeps its section path, e.g. `Billing FAQ > Why did my payment fail?`.
- **Store** (`store.py`): one Postgres table with `vector` (HNSW) and a generated `tsvector` (section titles weighted higher). It supports vector, keyword and **hybrid** search via reciprocal rank fusion.
- **Agent** (`agent.py`): a LangGraph state machine with `guard → agent ⇄ tools → validate`, plus a `hand_off` exit.
  - The **guard** runs deterministic rules *before any model call*. Refund demands, account deletion, account takeover, legal, chargebacks and requests for a human always go to a person.
  - Three tools: `search_docs`, `lookup_order` and `hand_off`. `lookup_order` takes the customer id **from the auth header, never from the model**, so the agent can't be talked into reading another customer's order. It also returns the same "couldn't find" for "not yours" and "doesn't exist".
  - **validate**: every cited chunk id must be one that `search_docs` actually returned. An answer with no valid citation never goes out and becomes a hand-off. A test feeds the Claude policy an invented citation and checks that it is blocked.
  - The step limit is `MAX_STEPS = 6`, so the graph can't loop forever.
  - Hand-offs write a ticket containing the question, the top retrieved chunks, any order found and the draft answer, so the person doesn't start from zero.
- **Two policies, one graph.** `OfflinePolicy` is deterministic and extractive, and produced every number above. `ClaudePolicy` uses Claude tool use with typed JSON tool schemas and prompt caching on the system prompt. Switch with `LLM_BACKEND=claude`. Its loop is tested with a scripted fake client, but **I have not run it against the API yet, so no Claude numbers are reported.**
- **Tracing** (`tracing.py`): every answer is one trace with spans for guard, tools, model calls and validation, each with ms, tokens and cost. Traces are saved locally on every eval run (`evals/results/*_traces.jsonl`) and sent to **Langfuse** when its keys are set.

## Decisions and trade-offs

The full write-up is in [docs/decisions.md](docs/decisions.md).
- **Hand off more rather than less.** The threshold sits at the top of the safe region, sensitive requests bypass the model entirely, and an answer without a valid citation is never sent.
- **Offline embeddings (TF-IDF + SVD fitted on the corpus) instead of a hosted model.** This keeps the eval free, deterministic and runnable in CI without secrets. It costs semantic recall: "crypto" doesn't match "cryptocurrency", so q-003 was wrongly handed off. `EMBEDDER=voyage|openai` swaps in a hosted model.
- **Extractive answers in offline mode.** They can't hallucinate, since every sentence is copied from a cited chunk. But they often pick a true sentence that doesn't answer the question, and that is most of the gap between 94% retrieval and 67% answer accuracy.
- **Grading with required facts instead of an LLM judge.** Each answerable question lists the facts the answer must contain. This is strict, cheap and repeatable. It misses paraphrases, so it understates a generative backend.

## What didn't work

- **Off-topic questions that share words with the docs.** Similarity thresholds can't catch them: 4 of 6 "the docs can't answer this" questions got a confident, irrelevant answer. The next step is a relevance check by a model that reads the retrieved text.
- **Sentence picking**, not retrieval, is the bottleneck: 94% hit@5 vs 67% answer accuracy.
- **Hybrid search didn't beat vector-only on hit@5** here (94.4% vs 95.8%). It only wins at hit@1.

## Run it

```bash
git clone https://github.com/FloraP277/support-agent-rag && cd support-agent-rag
cp .env.example .env
docker compose up --build          # Postgres+pgvector, ingests the docs, seeds fake orders, serves http://localhost:8000
```
Or run it locally against your own Postgres with pgvector:
```bash
pip install -r requirements-dev.txt
make ingest      # clone docs at the pinned commit, chunk, embed, load, seed orders
make serve       # chat page at http://localhost:8000
make all         # retrieval comparison, threshold sweep, full eval -> evals/results/
make test        # 21 tests
```
To try Claude, set `LLM_BACKEND=claude` and `ANTHROPIC_API_KEY` in `.env`, then run `python evals/run_evals.py --tag claude`. Set a spend limit in the Claude console first.

**CI** (`.github/workflows/ci.yml`) starts pgvector as a service container, ingests the docs, runs lint and tests, then runs the full eval. The PR fails if answer accuracy drops below 60%, routing below 90%, any answer goes out uncited, or any order leaks.

## What's next

1. Run `ClaudePolicy` on the same 102 questions and report answer accuracy, cost per answer and p95 latency from Langfuse next to the offline numbers. Then try Claude Haiku for simple questions and Sonnet for the rest.
2. A red-team set: questions that try to get the agent to invent a refund policy or read another customer's order through prompt injection.

## Credits

Help-center content: [Plausible Analytics docs](https://github.com/plausible/docs), licensed **CC BY-SA 4.0**. It is fetched at build time and not stored in this repo. This is an independent portfolio project, not affiliated with or endorsed by Plausible. All orders and customers are made up.
