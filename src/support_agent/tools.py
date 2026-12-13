"""The three tools the agent can call, plus the fake orders DB they read.

lookup_order is scoped to the authenticated customer: the customer id comes from the
request's auth context, never from the model or the user's message, so the agent cannot be
talked into showing another customer's order.
"""
from __future__ import annotations

import json

from .config import TOP_K
from .embed import get_embedder
from .store import Hit, Store

ORDERS_SCHEMA = """
CREATE TABLE IF NOT EXISTS orders (
  order_id INT PRIMARY KEY,
  customer_id TEXT NOT NULL,
  plan TEXT NOT NULL,
  billing TEXT NOT NULL,            -- monthly | yearly
  status TEXT NOT NULL,             -- active | past_due | canceled
  pageview_limit INT NOT NULL,
  renewal_date DATE,
  charges JSONB NOT NULL            -- [{"date": ..., "amount_usd": ...}]
);
CREATE TABLE IF NOT EXISTS tickets (
  id BIGSERIAL PRIMARY KEY,
  created_at TIMESTAMPTZ DEFAULT now(),
  customer_id TEXT,
  question TEXT NOT NULL,
  reason TEXT NOT NULL,
  summary TEXT NOT NULL,
  context JSONB NOT NULL
);
"""

# Made-up records. Never real customer data.
SEED_ORDERS = [
    (1001, "c-01", "Growth", "monthly", "active", 10_000, "2027-01-15", [{"date": "2026-12-15", "amount_usd": 14}]),
    (1003, "c-02", "Business", "monthly", "active", 100_000, "2027-01-02", [{"date": "2026-12-02", "amount_usd": 39}]),
    (1005, "c-04", "Starter", "monthly", "past_due", 10_000, "2026-12-20", []),
    (1007, "c-05", "Business", "yearly", "active", 1_000_000, "2027-06-30", [{"date": "2026-06-30", "amount_usd": 990}]),
    (1008, "c-06", "Growth", "monthly", "canceled", 10_000, None, [{"date": "2026-10-11", "amount_usd": 14}]),
    (1009, "c-06", "Growth", "yearly", "active", 100_000, "2027-09-01", [{"date": "2026-09-01", "amount_usd": 290}]),
    (1010, "c-01", "Starter", "yearly", "active", 10_000, "2027-03-01", [{"date": "2026-03-01", "amount_usd": 90}]),
    (1042, "c-03", "Growth", "monthly", "active", 100_000, "2027-01-08",
     [{"date": "2026-12-08", "amount_usd": 29}, {"date": "2026-12-08", "amount_usd": 29}]),
]


class Tools:
    def __init__(self, store: Store | None = None):
        self.store = store or Store()
        self.embedder = get_embedder()

    # -- search_docs -----------------------------------------------------------------
    def search_docs(self, query: str, k: int = TOP_K, mode: str = "hybrid") -> list[Hit]:
        qvec = self.embedder.embed([query])[0]
        if mode == "vector":
            return self.store.vector(qvec, k)
        if mode == "keyword":
            hits = self.store.keyword(query, k)
            sims = self.store.cosine_for(qvec, [h.chunk_id for h in hits])
            for h in hits:
                h.score = sims.get(h.chunk_id, 0.0)
            return hits
        return self.store.hybrid(query, qvec, k)

    # -- lookup_order ------------------------------------------------------------------
    def lookup_order(self, order_id: int, customer_id: str) -> dict:
        row = self.store.conn.execute(
            "SELECT order_id, plan, billing, status, pageview_limit, renewal_date, charges FROM orders "
            "WHERE order_id = %s AND customer_id = %s", (int(order_id), customer_id)).fetchone()
        if not row:
            # Same message whether the order doesn't exist or belongs to someone else.
            return {"found": False, "order_id": int(order_id)}
        oid, plan, billing, status, limit, renew, charges = row
        dup = len({(c["date"], c["amount_usd"]) for c in charges}) < len(charges)
        return {"found": True, "order_id": oid, "plan": plan, "billing": billing, "status": status,
                "pageview_limit": limit, "renewal_date": renew.isoformat() if renew else None,
                "charges": charges, "duplicate_charge": dup}

    # -- hand_off ----------------------------------------------------------------------
    def hand_off(self, customer_id: str, question: str, reason: str, summary: str, context: dict) -> int:
        return self.store.conn.execute(
            "INSERT INTO tickets (customer_id, question, reason, summary, context) VALUES (%s,%s,%s,%s,%s) RETURNING id",
            (customer_id, question, reason, summary, json.dumps(context, default=str))).fetchone()[0]


def seed_orders(store: Store | None = None):
    store = store or Store()
    store.conn.execute(ORDERS_SCHEMA)
    store.conn.execute("TRUNCATE orders")
    with store.conn.cursor() as cur:
        cur.executemany("INSERT INTO orders VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
                        [(*o[:7], json.dumps(o[7])) for o in SEED_ORDERS])


# JSON schemas for Claude tool use (customer_id is injected server-side, not exposed).
TOOL_SPECS = [
    {"name": "search_docs", "description": "Search the Plausible help center. Returns chunks with ids, URLs and text.",
     "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
    {"name": "lookup_order", "description": "Look up one of the signed-in customer's orders by its numeric id.",
     "input_schema": {"type": "object", "properties": {"order_id": {"type": "integer"}}, "required": ["order_id"]}},
    {"name": "hand_off", "description": "Pass the conversation to a human. Use when unsure, when the docs don't cover "
     "it, for refunds/account deletion/security/legal requests, or when the user asks for a person.",
     "input_schema": {"type": "object", "properties": {"reason": {"type": "string"}, "summary": {"type": "string"}},
                      "required": ["reason", "summary"]}},
]
