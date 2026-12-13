"""The support agent as a LangGraph state machine.

    guard ──► agent ⇄ tools ──► validate ──► END
      │         │                  │
      └─────────┴──► hand_off ◄────┘

guard     deterministic rules that run BEFORE any model: the user asks for a person, or the
          request is a sensitive action (refund demand, account deletion, account takeover,
          legal, chargeback). These always go to a human, whatever the model would say.
agent     the policy picks the next tool or writes the final answer. Two policies share the
          same graph: `OfflinePolicy` (deterministic, extractive, no API key; all numbers in
          the README) and `ClaudePolicy` (Claude tool use).
validate  every cited chunk id must be one that search_docs actually returned. An answer with
          no valid citation never goes out: it becomes a hand-off.
"""
from __future__ import annotations

import json
import re
from typing import Any, TypedDict

import numpy as np
from langgraph.graph import END, StateGraph

from .config import CLAUDE_MODEL, HANDOFF_MIN_SCORE, LLM_BACKEND, MAX_STEPS, RETRIEVAL_MODE, TOP_K
from .tools import TOOL_SPECS, Tools
from .tracing import Trace

HUMAN_RE = re.compile(
    r"\b(human|real person|actual person|live agent|speak (to|with) (someone|a person|an? agent)|"
    r"talk (to|with) (someone|a person|an? agent)|someone on your (support )?team|support team member)\b", re.I)
SENSITIVE_RE = {
    "refund_demand": re.compile(r"\b(refund (me|my|it|this)|want (a|my) refund|money back|issue a refund)\b", re.I),
    "account_deletion": re.compile(r"\bdelete (my|our) (account|data)\b.*\b(now|immediately|right away|asap)\b|"
                                   r"\b(erase|wipe) all my data\b", re.I),
    "account_security": re.compile(r"\b(hacked|compromised|breach|someone (else )?(logged in|changed|accessed))\b", re.I),
    "legal": re.compile(r"\b(lawyer|attorney|legal (action|team)|liability|subpoena|lawsuit|dpa amendment)\b", re.I),
    "payment_dispute": re.compile(r"\b(chargeback|dispute (this|the|a) charge|fraudulent charge|it'?s fraud)\b", re.I),
    "ownership_dispute": re.compile(r"\b(ex-employee|former employee|won'?t respond)\b.*\b(account|sites?)\b", re.I),
}
ORDER_RE = re.compile(r"\b(?:order|ordr|oder|invoice)\s*(?:no\.?|number|#)?\s*:?\s*#?(\d{3,6})\b", re.I)


class AgentState(TypedDict, total=False):
    question: str
    customer_id: str
    steps: int
    hits: list            # every chunk returned by search_docs in this run
    order: dict | None
    pending: list         # tool calls chosen by the policy, not yet executed
    observations: list    # (tool, args, result) in order
    messages: list        # Claude conversation (ClaudePolicy only)
    final: dict | None    # {"answer": str, "citations": [chunk_id]}
    handoff: dict | None  # {"reason": str}
    trace: Any


# ---------------------------------------------------------------------------- policies
def split_sentences(text: str) -> list[str]:
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    out = []
    for p in parts:
        p = p.strip(" *-\t")
        if 6 <= len(p.split()) <= 60 and not p.startswith(("|", "<", "{", "`")):
            out.append(p)
    return out


STOP = set("a an the and or of to in on for with is are be do does did i my we our you your it this that "
           "how what when where which who why can could should would will if at by from as about any there "
           "get go have has me so up out not no yes please pls".split())


def content_terms(text: str) -> set[str]:
    """Lower-cased word stems (crude: first 6 letters) minus stop words."""
    return {w[:6] for w in re.findall(r"[a-z0-9%$]+", text.lower()) if w not in STOP and len(w) > 1}


class OfflinePolicy:
    """Deterministic policy, no LLM. Extractive answers built from the best-matching sentences."""
    name = "offline-extractive"

    def __init__(self, tools: Tools, max_sentences: int = 3, min_score: float = HANDOFF_MIN_SCORE,
                 mode: str = RETRIEVAL_MODE, sentence_scoring: str = "hybrid"):
        self.tools, self.max_sentences, self.min_score, self.mode = tools, max_sentences, min_score, mode
        self.sentence_scoring = sentence_scoring  # "embedding" (v1 baseline) or "hybrid" (v2)

    def step(self, s: AgentState) -> dict:
        done = {o[0] for o in s["observations"]}
        q = s["question"]
        m = ORDER_RE.search(q)
        if m and "lookup_order" not in done:
            return {"tool": "lookup_order", "args": {"order_id": int(m.group(1))}}
        if "search_docs" not in done:
            # The order number and the word "order" say nothing about which doc helps.
            return {"tool": "search_docs", "args": {"query": ORDER_RE.sub(" ", q).strip() or q}}
        best = max((h.score for h in s["hits"]), default=0.0)
        if s.get("order") is None and best < self.min_score:
            return {"tool": "hand_off", "args": {"reason": "low_retrieval_confidence",
                                                 "summary": f"best match {best:.2f} < {self.min_score:.2f}"}}
        return {"final": self.compose(s, best)}

    def compose(self, s: AgentState, best: float) -> dict:
        parts, cites = [], []
        o = s.get("order")
        if o is not None:
            parts.append(self.order_text(o))
        if s["hits"] and best >= self.min_score:
            qv = self.tools.embedder.embed([ORDER_RE.sub(" ", s["question"])])[0]
            cands = [(i, sent) for i, h in enumerate(s["hits"][:3]) for sent in split_sentences(h.content)]
            seen, uniq = set(), []
            for c in cands:                      # the same sentence often sits in two chunks
                key = c[1].lower()
                if key not in seen:
                    seen.add(key)
                    uniq.append(c)
            cands = uniq
            if cands:
                sv = self.tools.embedder.embed([c[1] for c in cands])
                score = sv @ qv
                if self.sentence_scoring == "hybrid":
                    qt = content_terms(s["question"])
                    overlap = np.array([len(qt & content_terms(c[1])) / (len(qt) or 1) for c in cands])
                    score = 0.5 * score + 0.5 * overlap
                n = 1 if o is not None else self.max_sentences
                pick = sorted(np.argsort(-score)[:n], key=lambda j: (cands[j][0], j))
                for j in pick:
                    i, sent = cands[j]
                    cid = s["hits"][i].chunk_id
                    if cid not in cites:
                        cites.append(cid)
                    parts.append(f"{sent} [{cites.index(cid) + 1}]")
        return {"answer": " ".join(parts), "citations": cites, "order_cited": o is not None}

    @staticmethod
    def order_text(o: dict) -> str:
        if not o["found"]:
            return f"I couldn't find order {o['order_id']} on your account."
        t = (f"Order {o['order_id']}: {o['plan']} plan, billed {o['billing']}, status {o['status']}, "
             f"pageview limit {o['pageview_limit']:,}"
             + (f", renews on {o['renewal_date']}." if o["renewal_date"] else ", no upcoming renewal."))
        if o["duplicate_charge"]:
            c = o["charges"][0]
            t += (f" I can see two charges of ${c['amount_usd']} on {c['date']}, which looks like a duplicate. "
                  "I've opened a ticket so our billing team can refund the extra charge.")
        elif o["status"] == "past_due":
            t += " The last renewal payment didn't go through."
        return t


SYSTEM = """You are the support agent for Plausible Analytics. Answer ONLY from search_docs results
and lookup_order results. Every factual sentence from the docs must cite the chunk id it came from.
If the docs don't answer it, if you are unsure, or for refunds, account deletion, security or legal
requests, call hand_off. Never guess billing policy. Finish with JSON only:
{"answer": "...", "citations": ["chunk_id", ...]}"""


class ClaudePolicy:
    """Claude tool use. The graph runs the tools; the model only chooses them."""
    name = "claude"

    def __init__(self, tools: Tools, model: str = CLAUDE_MODEL, client=None):
        import anthropic
        self.tools, self.model = tools, model
        self.client = client or anthropic.Anthropic()

    def step(self, s: AgentState) -> dict:
        if not s.get("messages"):
            s["messages"] = [{"role": "user", "content": s["question"]}]
        else:  # feed back the results of the tool calls made last step
            results = [{"type": "tool_result", "tool_use_id": o[3], "content": self._render(o[0], o[2])}
                       for o in s["observations"] if len(o) > 3 and o[3] and not o[4]]
            for o in s["observations"]:
                if len(o) > 3:
                    o[4] = True
            if results:
                s["messages"].append({"role": "user", "content": results})
        with s["trace"].span("claude.messages", kind="generation", model=self.model) as sp:
            r = self.client.messages.create(
                model=self.model, max_tokens=800, temperature=0, tools=TOOL_SPECS,
                system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
                messages=s["messages"])
            sp["cost_usd"] = s["trace"].add_usage(self.model, r.usage.input_tokens, r.usage.output_tokens)
            sp["tokens"] = {"in": r.usage.input_tokens, "out": r.usage.output_tokens}
        s["messages"].append({"role": "assistant", "content": [b.model_dump() for b in r.content]})
        calls = [b for b in r.content if b.type == "tool_use"]
        if calls:
            return {"calls": [{"tool": b.name, "args": dict(b.input), "id": b.id} for b in calls]}
        text = "".join(b.text for b in r.content if b.type == "text")
        try:
            out = json.loads(text[text.index("{"): text.rindex("}") + 1])
            return {"final": {"answer": out["answer"], "citations": list(out.get("citations", [])),
                              "order_cited": s.get("order") is not None}}
        except (ValueError, KeyError):
            return {"final": {"answer": text, "citations": [], "order_cited": s.get("order") is not None}}

    @staticmethod
    def _render(tool: str, result) -> str:
        if tool == "search_docs":
            return "\n\n".join(f"[{h.chunk_id}] {h.section}\n{h.content}" for h in result)
        return json.dumps(result, default=str)


# ------------------------------------------------------------------------------- graph
class SupportAgent:
    def __init__(self, tools: Tools | None = None, policy=None, backend: str = LLM_BACKEND):
        self.tools = tools or Tools()
        self.policy = policy or (ClaudePolicy(self.tools) if backend == "claude" else OfflinePolicy(self.tools))
        self.graph = self._build()

    def _build(self):
        g = StateGraph(AgentState)
        g.add_node("guard", self.guard)
        g.add_node("agent", self.agent)
        g.add_node("tools", self.run_tools)
        g.add_node("validate", self.validate)
        g.add_node("hand_off", self.do_handoff)
        g.set_entry_point("guard")
        g.add_conditional_edges("guard", lambda s: "hand_off" if s.get("handoff") else "agent")
        g.add_conditional_edges("agent", self._after_agent)
        g.add_conditional_edges("tools", lambda s: "hand_off" if s.get("handoff") else "agent")
        g.add_conditional_edges("validate", lambda s: "hand_off" if s.get("handoff") else END)
        g.add_edge("hand_off", END)
        return g.compile()

    @staticmethod
    def _after_agent(s):
        if s.get("handoff"):
            return "hand_off"
        if s.get("final") is not None:
            return "validate"
        return "tools"

    # nodes -------------------------------------------------------------------------
    def guard(self, s: AgentState) -> AgentState:
        q = s["question"]
        with s["trace"].span("guard", kind="guardrail") as sp:
            reason = "user_asked_for_human" if HUMAN_RE.search(q) else next(
                (k for k, rx in SENSITIVE_RE.items() if rx.search(q)), None)
            sp["output"] = reason
        if reason:
            s["handoff"] = {"reason": reason, "summary": "matched guard rule before any model call"}
        return s

    def agent(self, s: AgentState) -> AgentState:
        s["steps"] = s.get("steps", 0) + 1
        if s["steps"] > MAX_STEPS:
            s["handoff"] = {"reason": "step_limit", "summary": f"no answer after {MAX_STEPS} steps"}
            return s
        d = self.policy.step(s)
        if "final" in d:
            s["final"] = d["final"]
        else:
            s["pending"] = d.get("calls") or [d]
        return s

    def run_tools(self, s: AgentState) -> AgentState:
        for call in s.pop("pending", []):
            name, args = call["tool"], call.get("args", {})
            with s["trace"].span(f"tool.{name}", kind="tool", input=args) as sp:
                if name == "search_docs":
                    mode = getattr(self.policy, "mode", RETRIEVAL_MODE)
                    res = self.tools.search_docs(args["query"], TOP_K, mode)
                    known = {h.chunk_id for h in s["hits"]}
                    s["hits"].extend(h for h in res if h.chunk_id not in known)
                    sp["output"] = [(h.chunk_id, round(h.score, 3)) for h in res]
                elif name == "lookup_order":
                    res = self.tools.lookup_order(args["order_id"], s["customer_id"])  # id from auth, not model
                    s["order"] = res
                    sp["output"] = {"found": res["found"]}
                elif name == "hand_off":
                    s["handoff"] = {"reason": args.get("reason", "model_requested"), "summary": args.get("summary", "")}
                    res = "handed off"
                else:
                    res = {"error": f"unknown tool {name}"}
            s["observations"].append([name, args, res, call.get("id"), False])
        return s

    def validate(self, s: AgentState) -> AgentState:
        f = s["final"]
        retrieved = {h.chunk_id: h for h in s["hits"]}
        valid = [c for c in f["citations"] if c in retrieved]
        with s["trace"].span("validate_citations", kind="guardrail") as sp:
            sp["output"] = {"cited": f["citations"], "valid": valid}
        if not valid and not f.get("order_cited"):
            s["handoff"] = {"reason": "no_valid_citation", "summary": "answer had no citation to a retrieved chunk"}
            return s
        f["citations"] = valid
        f["sources"] = [{"n": i + 1, "chunk_id": c, "url": retrieved[c].url, "section": retrieved[c].section}
                        for i, c in enumerate(valid)]
        if s.get("order") and s["order"].get("duplicate_charge"):
            self.tools.hand_off(s["customer_id"], s["question"], "duplicate_charge_refund",
                                f"order {s['order']['order_id']} shows a duplicate charge",
                                {"order": s["order"]})
        return s

    def do_handoff(self, s: AgentState) -> AgentState:
        h = s["handoff"]
        ctx = {"retrieved": [(x.chunk_id, round(x.score, 3)) for x in s.get("hits", [])][:5],
               "order": s.get("order"), "draft": s.get("final")}
        with s["trace"].span("tool.hand_off", kind="tool", input=h):
            tid = self.tools.hand_off(s["customer_id"], s["question"], h["reason"], h.get("summary", ""), ctx)
        s["final"] = {"answer": "I'm passing this to our support team so a person can help. "
                                f"They'll see your question and what I found (ticket #{tid}).",
                      "citations": [], "sources": [], "ticket_id": tid}
        return s

    # entry point ---------------------------------------------------------------------
    def ask(self, question: str, customer_id: str) -> dict:
        trace = Trace("support_answer", {"question": question, "customer_id": customer_id})
        s = self.graph.invoke({"question": question, "customer_id": customer_id, "steps": 0, "hits": [],
                               "order": None, "observations": [], "final": None, "handoff": None,
                               "trace": trace}, {"recursion_limit": 4 * MAX_STEPS + 6})
        f = s["final"]
        tools_called = [o[0] for o in s["observations"]]
        route = ("hand_off" if s.get("handoff") else "lookup_order" if "lookup_order" in tools_called else "answer")
        out = {"answer": f["answer"], "sources": f.get("sources", []), "route": route,
               "handoff_reason": (s.get("handoff") or {}).get("reason"), "ticket_id": f.get("ticket_id"),
               "tools_called": tools_called,
               "retrieved": [{"chunk_id": h.chunk_id, "url": h.url, "score": round(h.score, 4)} for h in s["hits"]],
               "best_score": max((h.score for h in s["hits"]), default=0.0), "policy": self.policy.name}
        out["trace"] = trace.finish({k: out[k] for k in ("answer", "route", "handoff_reason")})
        return out
