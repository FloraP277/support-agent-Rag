"""Tracing: every answer becomes one trace with nested spans (guard, retrieval, tool calls,
model calls), each with timing, tokens and cost.

Always written locally (in memory, returned with the answer and saved by the eval runner).
Also sent to Langfuse when LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY / LANGFUSE_HOST are set.
"""
from __future__ import annotations

import os
import time
import uuid
from contextlib import ExitStack, contextmanager

# USD per million tokens. Check the provider's pricing page and update the date when you change these.
PRICES_CHECKED = "set before running the claude backend"
PRICES = {"claude-sonnet-4-5": {"in": 3.00, "out": 15.00}, "claude-haiku-4-5": {"in": 1.00, "out": 5.00}}


def _langfuse():
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return None
    try:
        from langfuse import get_client
        return get_client()
    except Exception:
        return None


class Trace:
    def __init__(self, name: str, input: dict):
        self.id = uuid.uuid4().hex[:16]
        self.name = name
        self.input = input
        self.spans: list[dict] = []
        self.t0 = time.perf_counter()
        self.cost_usd = 0.0
        self.tokens = {"in": 0, "out": 0}
        self._lf = _langfuse()
        self._stack = ExitStack()
        if self._lf:
            self._root = self._stack.enter_context(
                self._lf.start_as_current_observation(name=name, as_type="agent", input=input))

    @contextmanager
    def span(self, name: str, kind: str = "span", **attrs):
        rec = {"name": name, "kind": kind, **attrs}
        t = time.perf_counter()
        lf_ctx = (self._lf.start_as_current_observation(name=name, as_type=kind, input=attrs.get("input"))
                  if self._lf else None)
        obs = lf_ctx.__enter__() if lf_ctx else None
        try:
            yield rec
        finally:
            rec["ms"] = round((time.perf_counter() - t) * 1000, 2)
            self.spans.append(rec)
            if obs is not None:
                obs.update(output=rec.get("output"), metadata={k: v for k, v in rec.items() if k != "output"})
                lf_ctx.__exit__(None, None, None)

    def add_usage(self, model: str, tokens_in: int, tokens_out: int) -> float:
        p = PRICES.get(model, {"in": 0.0, "out": 0.0})
        cost = (tokens_in * p["in"] + tokens_out * p["out"]) / 1_000_000
        self.tokens["in"] += tokens_in
        self.tokens["out"] += tokens_out
        self.cost_usd += cost
        return cost

    def finish(self, output: dict) -> dict:
        ms = round((time.perf_counter() - self.t0) * 1000, 2)
        if self._lf:
            self._root.update(output=output, metadata={"cost_usd": self.cost_usd, "tokens": self.tokens})
            self._stack.close()
            self._lf.flush()
        return {"trace_id": self.id, "name": self.name, "total_ms": ms, "cost_usd": round(self.cost_usd, 6),
                "tokens": self.tokens, "spans": self.spans}
