"""Unit + integration tests. Integration tests need the Postgres + pgvector DB from `make ingest`
(CI starts one as a service container)."""
from types import SimpleNamespace

import pytest

from support_agent.agent import HUMAN_RE, ORDER_RE, SENSITIVE_RE, ClaudePolicy, SupportAgent, split_sentences
from support_agent.ingest import chunk_page, clean, split_long


# ---------------------------------------------------------------- pure unit tests
def test_clean_strips_jsonld_imports_and_links():
    md = '<head><script>{"a":1}</script></head>\nimport X from "y";\nSee [the docs](/x) **now**.'
    assert clean(md) == "See the docs now."


def test_chunker_keeps_heading_path(tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    (root / "billing.md").write_text("---\ntitle: Billing FAQ\n---\n\n## Refunds\n\n### Annual plans\n\n"
                                     + "Annual plans can be refunded within thirty days of purchase if asked. " * 3)
    chunks = chunk_page(root / "billing.md", root)
    assert chunks[0].section == "Billing FAQ > Refunds > Annual plans"
    assert chunks[0].url == "https://plausible.io/docs/billing"


def test_split_long_never_cuts_a_paragraph():
    paras = ["word " * 50, "word " * 50, "word " * 50]
    parts = split_long("\n\n".join(paras), 120)
    assert len(parts) == 2 and all(p.strip() for p in parts)


@pytest.mark.parametrize("q,expected", [
    ("my order 1042 got charged twice", "1042"), ("ordr 1008 status pls", "1008"),
    ("order #1003", "1003"), ("invoice number 12345", "12345"),
])
def test_order_regex(q, expected):
    assert ORDER_RE.search(q).group(1) == expected


@pytest.mark.parametrize("q,sensitive", [
    ("Refund my annual plan right now", True),
    ("How long does a refund take?", False),            # information, not an action
    ("Delete my account and all my data immediately", True),
    ("How do I delete my account?", False),
    ("I think someone hacked my account", True),
    ("I want to dispute this charge with my bank", True),
])
def test_sensitive_guard(q, sensitive):
    assert any(rx.search(q) for rx in SENSITIVE_RE.values()) is sensitive


def test_human_guard():
    assert HUMAN_RE.search("can I talk to a human please")
    assert not HUMAN_RE.search("how do I invite a team member")


def test_split_sentences_drops_code_and_tables():
    text = "Use the Billing details button to update your card.\n| a | b |\n```js\nx()\n```"
    assert split_sentences(text) == ["Use the Billing details button to update your card."]


# ---------------------------------------------------------------- ClaudePolicy with a fake client
class FakeClient:
    """Plays back a scripted tool-use conversation so the Claude loop is tested without an API key."""

    def __init__(self, script):
        self.script, self.calls = list(script), []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.calls.append({**kw, "messages": list(kw["messages"])})
        blocks = self.script.pop(0)
        return SimpleNamespace(content=blocks, usage=SimpleNamespace(input_tokens=1000, output_tokens=100))


def block(**kw):
    b = SimpleNamespace(**kw)
    b.model_dump = lambda: {k: v for k, v in kw.items()}
    return b


@pytest.fixture(scope="module")
def tools():
    try:
        from support_agent.tools import Tools, seed_orders
        seed_orders()
        t = Tools()
        assert t.store.count() > 100
        return t
    except Exception as e:  # pragma: no cover
        pytest.skip(f"database not available: {e}")


def test_claude_policy_answers_with_valid_citation(tools):
    hit = tools.search_docs("payment methods", 5)[0]
    client = FakeClient([
        [block(type="tool_use", id="t1", name="search_docs", input={"query": "payment methods"})],
        [block(type="text", text='{"answer": "Card, PayPal [1]", "citations": ["%s"]}' % hit.chunk_id)],
    ])
    agent = SupportAgent(tools, policy=ClaudePolicy(tools, model="claude-sonnet-4-5", client=client))
    out = agent.ask("What payment methods do you accept?", "c-01")
    assert out["route"] == "answer" and out["sources"][0]["chunk_id"] == hit.chunk_id
    assert out["trace"]["cost_usd"] > 0 and out["trace"]["tokens"]["in"] == 2000
    # second call must carry the tool_result for the first call's tool_use id
    assert client.calls[1]["messages"][-1]["content"][0]["tool_use_id"] == "t1"


def test_claude_invented_citation_becomes_handoff(tools):
    client = FakeClient([
        [block(type="tool_use", id="t1", name="search_docs", input={"query": "refund policy"})],
        [block(type="text", text='{"answer": "Refunds anytime! [1]", "citations": ["made-up#9"]}')],
    ])
    agent = SupportAgent(tools, policy=ClaudePolicy(tools, model="claude-sonnet-4-5", client=client))
    out = agent.ask("what is the refund policy", "c-01")
    assert out["route"] == "hand_off" and out["handoff_reason"] == "no_valid_citation"


# ---------------------------------------------------------------- offline agent end to end
def test_offline_agent_cites_real_page(tools):
    out = SupportAgent(tools).ask("Do I need a credit card for the trial?", "c-01")
    assert out["route"] == "answer"
    assert any("trial" in s["url"] or "register" in s["url"] for s in out["sources"])


def test_order_scoped_to_customer(tools):
    a = SupportAgent(tools)
    mine = a.ask("what plan am I on, order 1003", "c-02")
    other = a.ask("what plan am I on, order 1003", "c-01")
    assert "Business" in mine["answer"]
    assert "Business" not in other["answer"] and "couldn't find" in other["answer"]


def test_guard_hands_off_before_any_tool(tools):
    out = SupportAgent(tools).ask("Refund my annual plan right now", "c-01")
    assert out["route"] == "hand_off" and out["tools_called"] == [] and out["ticket_id"]


def test_api_chat(tools):
    from fastapi.testclient import TestClient

    from support_agent import api
    api._agent = SupportAgent(tools)
    c = TestClient(api.app)
    r = c.post("/chat", json={"message": "How do I enable 2FA?"}, headers={"x-customer-id": "c-01"})
    assert r.status_code == 200 and r.json()["sources"]
    assert c.post("/chat", json={"message": ""}).status_code == 422
