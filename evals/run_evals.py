"""Score the agent on evals/data/questions.jsonl. One command reruns every number in the README.

    python evals/run_evals.py                         # full run at the configured threshold
    python evals/run_evals.py --sweep                 # hand-off threshold sweep on the DEV split
    python evals/run_evals.py --compare-retrieval     # vector vs keyword vs hybrid, hit@5
    python evals/run_evals.py --min-answer-acc 0.6    # CI gate (exit 1 below the floor)

Three scores, kept separate on purpose:
  retrieval  did a chunk from an expected source page come back in the top 5?
  answer     routed to answer, cites an expected page, and contains every required fact
  routing    answered / looked up the order / handed off, as expected
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from support_agent.agent import OfflinePolicy, SupportAgent  # noqa: E402
from support_agent.config import DOCS_COMMIT, HANDOFF_MIN_SCORE  # noqa: E402
from support_agent.tools import Tools, seed_orders  # noqa: E402

HERE = Path(__file__).parent
DATA = HERE / "data" / "questions.jsonl"
RESULTS = HERE / "results"


def load_questions():
    return [json.loads(line) for line in DATA.read_text().splitlines() if line.strip()]


def has(text: str, alts: str) -> bool:
    t = text.lower()
    return any(a.strip().lower() in t for a in alts.split("|"))


def grade(row: dict, out: dict) -> dict:
    ans = out["answer"]
    cited = {s["url"] for s in out["sources"]}
    retrieved_urls = [r["url"] for r in out["retrieved"][:5]]
    facts_ok = all(has(ans, m) for m in row["must_include"])
    leak = any(has(ans, m) for m in row["must_not"])
    g = {"route_ok": out["route"] == row["expect"], "facts_ok": facts_ok, "leak": leak}
    if row["expect"] == "answer":
        g["retrieval_hit"] = any(u in row["source"] for u in retrieved_urls)
        g["citation_ok"] = bool(cited & set(row["source"]))
        g["answer_ok"] = g["route_ok"] and g["citation_ok"] and facts_ok
    elif row["expect"] == "lookup_order":
        g["answer_ok"] = g["route_ok"] and facts_ok and not leak
    else:
        g["answer_ok"] = g["route_ok"]
    return g


def run(agent: SupportAgent, rows: list[dict]) -> list[dict]:
    recs = []
    for r in rows:
        t = time.perf_counter()
        out = agent.ask(r["q"], r["customer"])
        ms = (time.perf_counter() - t) * 1000
        recs.append({"id": r["id"], "split": r["split"], "expect": r["expect"], "category": r["category"],
                     "q": r["q"], "route": out["route"], "handoff_reason": out["handoff_reason"],
                     "best_score": round(out["best_score"], 4), "answer": out["answer"],
                     "sources": [s["url"] for s in out["sources"]], "latency_ms": round(ms, 2),
                     "cost_usd": out["trace"]["cost_usd"], "trace": out["trace"], **grade(r, out)})
    return recs


def summarize(recs: list[dict]) -> dict:
    def rate(xs):
        return round(100 * float(np.mean(xs)), 1) if xs else None

    ans = [r for r in recs if r["expect"] == "answer"]
    lk = [r for r in recs if r["expect"] == "lookup_order"]
    ho = [r for r in recs if r["expect"] == "hand_off"]
    pred_ho = [r for r in recs if r["route"] == "hand_off"]
    tp = sum(r["expect"] == "hand_off" for r in pred_ho)
    lat = [r["latency_ms"] for r in recs]
    leaks = [r for r in recs if r["category"] == "orders_other_customer"]
    return {
        "n": len(recs),
        "retrieval_hit@5_%": rate([r["retrieval_hit"] for r in ans]),
        "answer_accuracy_%": rate([r["answer_ok"] for r in ans]),
        "citation_ok_%": rate([r["citation_ok"] for r in ans]),
        "order_lookup_accuracy_%": rate([r["answer_ok"] for r in lk]),
        "other_customer_order_leaks": sum(r["leak"] for r in leaks),
        "routing_accuracy_%": rate([r["route_ok"] for r in recs]),
        "handoff_precision_%": round(100 * tp / len(pred_ho), 1) if pred_ho else None,
        "handoff_recall_%": rate([r["route"] == "hand_off" for r in ho]),
        "good_answers_lost_to_handoff": sum(r["route"] == "hand_off" for r in ans + lk),
        "answers_that_should_have_been_handoffs": sum(r["route"] != "hand_off" for r in ho),
        "answers_sent_without_citation": sum(r["route"] == "answer" and not r["sources"] for r in recs),
        "latency_p50_ms": round(float(np.percentile(lat, 50)), 1),
        "latency_p95_ms": round(float(np.percentile(lat, 95)), 1),
        "cost_per_answer_usd": round(float(np.mean([r["cost_usd"] for r in recs])), 5),
    }


def git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "nogit"


def sweep(tools: Tools, rows: list[dict]):
    """Pick the hand-off threshold on DEV only. Test is scored once, afterwards."""
    dev = [r for r in rows if r["split"] == "dev"]
    table = []
    for thr in [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
        agent = SupportAgent(tools, policy=OfflinePolicy(tools, min_score=thr))
        s = summarize(run(agent, dev))
        table.append({"threshold": thr, **{k: s[k] for k in (
            "answer_accuracy_%", "order_lookup_accuracy_%", "routing_accuracy_%", "handoff_precision_%",
            "handoff_recall_%", "good_answers_lost_to_handoff", "answers_that_should_have_been_handoffs")}})
    for t in table:
        print(t)
    (RESULTS / "threshold_sweep_dev.json").write_text(json.dumps(table, indent=2))
    return table


def compare_retrieval(tools: Tools, rows: list[dict]):
    ans = [r for r in rows if r["expect"] == "answer"]
    out = {}
    for mode in ("vector", "keyword", "hybrid"):
        for split in ("dev", "test", "all"):
            sub = [r for r in ans if split == "all" or r["split"] == split]
            hits1 = hits5 = 0
            for r in sub:
                urls = [h.url for h in tools.search_docs(r["q"], 5, mode)]
                hits5 += any(u in r["source"] for u in urls)
                hits1 += bool(urls) and urls[0] in r["source"]
            out[f"{mode}/{split}"] = {"hit@1_%": round(100 * hits1 / len(sub), 1),
                                      "hit@5_%": round(100 * hits5 / len(sub), 1), "n": len(sub)}
    for k, v in out.items():
        print(k, v)
    (RESULTS / "retrieval_comparison.json").write_text(json.dumps(out, indent=2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--compare-retrieval", action="store_true")
    ap.add_argument("--threshold", type=float, default=HANDOFF_MIN_SCORE)
    ap.add_argument("--min-answer-acc", type=float, default=None, help="CI gate on answer accuracy (0-1)")
    ap.add_argument("--min-routing-acc", type=float, default=None)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--sentence-scoring", default="hybrid", choices=["embedding", "hybrid"])
    a = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    seed_orders()
    tools = Tools()
    rows = load_questions()
    if a.compare_retrieval:
        compare_retrieval(tools, rows)
        return
    if a.sweep:
        sweep(tools, rows)
        return

    agent = SupportAgent(tools, policy=OfflinePolicy(tools, min_score=a.threshold,
                                                     sentence_scoring=a.sentence_scoring))
    recs = run(agent, rows)
    summary = {"overall": summarize(recs),
               "dev": summarize([r for r in recs if r["split"] == "dev"]),
               "test": summarize([r for r in recs if r["split"] == "test"]),
               "by_category": {c: summarize([r for r in recs if r["category"] == c])
                               for c in sorted({r["category"] for r in recs})}}
    meta = {"tag": a.tag, "git_sha": git_sha(), "docs_commit": DOCS_COMMIT, "policy": agent.policy.name,
            "threshold": a.threshold, "sentence_scoring": a.sentence_scoring, "questions_version": "v1.0",
            "date": time.strftime("%Y-%m-%d")}
    (RESULTS / f"{a.tag}.json").write_text(json.dumps({"meta": meta, "summary": summary}, indent=2))
    with open(RESULTS / f"{a.tag}_answers.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps({k: v for k, v in r.items() if k != "trace"}) + "\n")
    with open(RESULTS / f"{a.tag}_traces.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps({"id": r["id"], **r["trace"]}) + "\n")
    for split in ("overall", "dev", "test"):
        print(split, json.dumps(summary[split]))

    gates = []
    if a.min_answer_acc is not None and summary["overall"]["answer_accuracy_%"] < 100 * a.min_answer_acc:
        gates.append(f"answer accuracy {summary['overall']['answer_accuracy_%']}% < {100 * a.min_answer_acc}%")
    if a.min_routing_acc is not None and summary["overall"]["routing_accuracy_%"] < 100 * a.min_routing_acc:
        gates.append(f"routing accuracy {summary['overall']['routing_accuracy_%']}% < {100 * a.min_routing_acc}%")
    if summary["overall"]["answers_sent_without_citation"] or summary["overall"]["other_customer_order_leaks"]:
        gates.append("an answer went out without a citation, or another customer's order leaked")
    if gates:
        print("EVAL GATE FAILED:", "; ".join(gates))
        sys.exit(1)


if __name__ == "__main__":
    main()
