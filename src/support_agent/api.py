"""FastAPI service: POST /chat, plus a plain chat page at /.

Auth is stubbed: the customer id comes from the X-Customer-Id header, which in production
would be set by your auth layer from the session, never from the request body or the model.
"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Header
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .agent import SupportAgent

app = FastAPI(title="Plausible support agent (demo)", version="1.0")
_agent: SupportAgent | None = None
PAGE = Path(__file__).resolve().parents[2] / "web" / "index.html"


def agent() -> SupportAgent:
    global _agent
    if _agent is None:
        _agent = SupportAgent()
    return _agent


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=2000)


@app.post("/chat")
def chat(body: ChatIn, x_customer_id: str = Header(default="c-01")):
    out = agent().ask(body.message, x_customer_id)
    return {k: out[k] for k in ("answer", "sources", "route", "handoff_reason", "ticket_id", "tools_called")} | {
        "trace_id": out["trace"]["trace_id"], "latency_ms": out["trace"]["total_ms"],
        "cost_usd": out["trace"]["cost_usd"]}


@app.get("/health")
def health():
    return {"status": "ok", "chunks": agent().tools.store.count(), "policy": agent().policy.name}


@app.get("/", response_class=HTMLResponse)
def page():
    return PAGE.read_text()
