"""Phase 4.2 tests — watch registry, TTL expiry, briefing/prep/diagnosis composers."""

import asyncio
import time

import pytest

import ambient


# ---------------------------------------------------------------------------
# Watch registry

def test_watch_register_match_unwatch():
    ambient._watches.clear()
    try:
        ambient.watch("portfolio", "portfolio")
        assert ambient.watched() == ["portfolio"]
        # fuzzy both directions
        assert ambient.match_watch("Portfolio") is not None
        assert ambient.match_watch("my-portfolio-build") is not None
        assert ambient.match_watch("unrelated-thing") is None
        assert ambient.unwatch("PORTFOLIO") is True
        assert ambient.watched() == []
        assert ambient.unwatch("portfolio") is False
    finally:
        ambient._watches.clear()


# ---------------------------------------------------------------------------
# TTL expiry

def test_ttl_expired_items_never_deliver():
    q = ambient.ProactiveQueue(min_gap_s=0, max_pending=5)
    q.push("old", "stale news", ttl_s=-1)  # already expired
    q.push("fresh", "fresh news", ttl_s=3600)
    assert q.pop_due(time.time()).key == "fresh"
    assert q.pop_due(time.time()) is None
    assert "old" not in q.pending()


def test_ttl_none_lives_forever():
    q = ambient.ProactiveQueue(min_gap_s=0, max_pending=5)
    q.push("keep", "no expiry")
    assert q.pop_due(time.time()).key == "keep"


# ---------------------------------------------------------------------------
# Composers (module-level since the Phase 4.2 move)

def _fake_brain(text: str):
    class _Msg:
        def __init__(self, content):
            self.content = content

    class _Choice:
        def __init__(self, content):
            self.message = _Msg(content)

    return type("R", (), {"choices": [_Choice(text)]})()


def test_diagnose_failure_no_detail_falls_back():
    import server
    out = asyncio.run(server._diagnose_failure({}))
    assert out["line"].startswith("I'm standing by") and out["card"] is None


def test_diagnose_failure_llm_error_falls_back(monkeypatch):
    import server

    async def boom(**kw):
        raise RuntimeError("brain down")

    monkeypatch.setattr(server.brain, "generate", boom)
    out = asyncio.run(server._diagnose_failure({"dispatch_id": 999999}))
    assert out["card"] is None and "post-mortem" in out["line"]


def test_diagnose_failure_happy_path(monkeypatch):
    import server

    class FakeReg:
        def get(self, _id):
            return {"response": "x" * 100 + "ModuleNotFoundError: No module named 'requests'"}

    monkeypatch.setattr(server, "dispatch_registry", FakeReg())

    async def fake_gen(**kw):
        return _fake_brain("Cause: missing requests package\nFix: pip install requests")

    monkeypatch.setattr(server.brain, "generate", fake_gen)
    out = asyncio.run(server._diagnose_failure({"dispatch_id": 1}))
    assert out["card"] is not None and "Cause:" in out["card"]["text"]
    assert "Say the word" in out["line"]


def test_compose_briefing_template_fallback(monkeypatch):
    import server

    async def boom(**kw):
        raise RuntimeError("brain down")

    monkeypatch.setattr(server.brain, "generate", boom)
    monkeypatch.setattr(server, "get_todays_events", _async_list([]))
    monkeypatch.setattr(server, "get_open_tasks", lambda: [])
    monkeypatch.setattr(server.dispatch_registry, "get_recent",
                         lambda limit=5: [{"project_name": "Jarvis", "status": "completed"}])
    out = asyncio.run(server._compose_briefing())
    assert "Good morning, sir" in out["line"]
    assert "Jarvis" in out["card"]["text"]


def _async_list(items):
    async def _f():
        return items
    return _f


def test_compose_meeting_prep_with_context(monkeypatch):
    import server

    def fake_graph(q):
        return "Discussed Q3 roadmap with Anna twice."

    monkeypatch.setattr("memory_graph.query_graph_context", fake_graph)
    monkeypatch.setattr(server, "search_tasks",
                         lambda q: [{"title": "Send Anna the roadmap draft"}])
    out = asyncio.run(server._compose_meeting_prep("Anna sync"))
    assert "coming up" in out["line"] and out["card"] is not None
    assert "Anna" in out["card"]["text"]


def test_compose_meeting_prep_empty(monkeypatch):
    import server

    def empty_graph(q):
        return ""

    monkeypatch.setattr("memory_graph.query_graph_context", empty_graph)
    monkeypatch.setattr(server, "search_tasks", lambda q: [])
    out = asyncio.run(server._compose_meeting_prep("Focus block"))
    assert out["card"] is None and "coming up" in out["line"]
