# Eval set changelog

Scores are only comparable on the same version of `data/questions.jsonl`.

## v1.0 (2026-12-12)
- 102 questions written from the Plausible docs at commit `bba421e` before any tuning:
  72 answerable from the docs, 15 order lookups (2 try to read another customer's order, 1 unknown order),
  15 that should be handed off (6 sensitive actions, 3 asks for a human, 6 the docs can't answer).
- Every `source` URL and every `must_include` fact was checked to exist in the indexed docs (script in the commit).
- Split: 62 dev (threshold tuning) / 40 test (reported, never tuned on).
