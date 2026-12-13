# Decisions and trade-offs

## 1. Corpus: Plausible Analytics help center, pinned commit
It has real billing, plan, refund and account pages, which is where support agents get into trouble. It is licensed CC BY-SA 4.0. I read it from the docs' own GitHub repo at commit `bba421e` instead of crawling plausible.io: same text, no load on their servers, and scores don't move when the docs change. CI clones it at build time, so the content isn't redistributed in this repo.

## 2. Chunk by heading, keep the section path
Pages are split on `##`/`###`/`####`, then on paragraph boundaries above about 220 words. Each chunk carries `Page > H2 > H3`. The path is indexed with extra weight in full-text search, because Plausible's FAQ headings are often the question itself ("Why did my payment fail?").

## 3. One table for vector and keyword search
`embedding vector(256)` with an HNSW index, plus a generated `tsvector` with a GIN index. Hybrid search merges the two ranked lists with reciprocal rank fusion (k = 60), because cosine similarity and `ts_rank` scores are on different scales and can't be compared directly.

## 4. Offline embeddings
TF-IDF (1–2 grams) followed by truncated SVD to 256 dimensions, fitted on the corpus at ingest time. This keeps CI and the eval free of keys and deterministic. **Cost:** no subword or semantic knowledge, e.g. "crypto" ≠ "cryptocurrency". A hosted embedder is one setting away (`EMBEDDER=voyage|openai`). Changing it needs a re-ingest and a new eval run.

## 5. Hand-off: deterministic guard first, similarity threshold second
- Sensitive actions (refund demand, account deletion "now", account takeover, legal, chargeback, ownership dispute) and requests for a person are caught by regex **before** any model call. They are cheap, predictable and auditable. Unit tests cover the near-misses that must *not* trigger, e.g. "How long does a refund take?" and "How do I delete my account?".
- Below that, the agent hands off when the best vector similarity is under **0.30**, chosen on the dev split (sweep in `evals/results/threshold_sweep_dev.json`). Values from 0.20 to 0.30 tied. I took the highest because a wrong billing answer costs more than a slow one.
- **Measured cost:** 1 good answer lost to hand-off out of 87 that should be answered or looked up. **Measured gap:** 4 of 15 should-hand-off questions were answered anyway, all off-topic questions that share words with the docs.

## 6. Citations are enforced in code
The answer format carries chunk ids, and `validate` drops any id that `search_docs` didn't return in this run. An answer with no valid citation becomes a hand-off. This is the same for both policies.

## 7. Orders: scoped by auth, same error for "missing" and "not yours"
`lookup_order(order_id, customer_id)` filters by both. `customer_id` comes from the request header (standing in for the auth layer), not from the user's text or the model. Two eval questions try to read another customer's order, and both leak checks pass.

## 8. Grading
- Retrieval: did a chunk from any expected page appear in the top 5?
- Answer: routed to answer, cites an expected page, and contains every `must_include` fact. Alternatives are allowed with `|`, and matching ignores case. Every fact was checked to appear in the source pages before the first run.
- Routing: did the agent answer, look up the order, or hand off, as expected?

These scores are separate so a failure points at retrieval, answer writing, or the hand-off rule. **Cost:** fact matching under-credits good paraphrases. When the Claude backend is evaluated, add an LLM judge that is spot-checked by hand.

## 9. Sentence picking, v1 → v2
Offline answers are the top 3 sentences from the top 3 chunks. v2 scores sentences with 50% embedding similarity and 50% keyword overlap, and drops duplicate sentences. There was no change on dev, and +3 correct on test (n = 28). I kept it because it was not worse and was faster (p95 28 → 21 ms).
