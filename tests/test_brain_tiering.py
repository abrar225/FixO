"""
The cloud-first / local-last brain tiering, and the guardrails the local tier
needs because llama3.1:8b was measured producing `[SIR, ACTION:OPEN_TERMINAL]`
and invented calendar contents.

Nothing here touches the network or loads a model: `litellm.acompletion` and the
Ollama HTTP probes are the seams, and both are replaced.
"""

import asyncio
import json
import time

import pytest

import app.core.hybrid_brain as hb
from app.core.hybrid_brain import (
    CLOUD,
    LOCAL,
    OFFLINE,
    CloudUnavailable,
    HybridBrain,
    LocalUnavailable,
)
from fixo_actions import asks_for_capability, extract_tags, repair_tags, strip_tags


class Boom(Exception):
    pass


@pytest.fixture
def brain(monkeypatch):
    """A brain with no live providers and no Ollama probe."""
    b = HybridBrain()
    monkeypatch.setattr(hb.settings, "use_local_brain", False, raising=False)
    return b


async def _local_only(self, model, messages, **kwargs):
    if model == self.local_model:
        return "Understood, sir."
    raise Boom(f"{model} is down")


async def _usable(value, why):
    return value, why


# ── the breaker that actually holds ─────────────────────────────────────────

def test_rate_limited_model_is_not_retried_on_the_next_turn(brain):
    """
    The old fallback loop walked `available + cooled`, so a model on a 3600 s
    cooldown was retried one turn later. That is why the same 429 appeared six
    times in a ten-minute log.
    """
    brain._record_failure("gemini/gemini-2.5-flash-lite",
                          RuntimeError("429 RESOURCE_EXHAUSTED: PerDay quota"))
    assert brain._is_available("gemini/gemini-2.5-flash-lite") is False
    attempted = brain._cloud_candidates(brain.select_model(), has_images=False)
    assert "gemini/gemini-2.5-flash-lite" not in attempted


def test_text_only_model_never_answers_for_vision(brain):
    brain._record_failure("groq/llama-3.3-70b-versatile", RuntimeError("429 PerDay"))
    assert "groq/llama-3.3" not in str(brain.select_model(has_images=True))


@pytest.mark.asyncio
async def test_cloud_exhaustion_steps_down_to_local(brain, monkeypatch):
    monkeypatch.setattr(HybridBrain, "_stream_attempt", _local_only)
    monkeypatch.setattr(HybridBrain, "local_usable", lambda self: _usable(True, "load"))

    out = await brain.stream_chat(messages=[{"role": "user", "content": "hello"}])

    assert out == "Understood, sir."
    assert brain.mode == LOCAL
    assert brain.cloud_up() is False, "the whole tier must cool, not just each model"


@pytest.mark.asyncio
async def test_local_answers_directly_while_the_cloud_is_cooling(brain, monkeypatch):
    """No re-probing four dead providers on every turn after the first failure."""
    attempts = []

    async def spy(self, model, messages, **kwargs):
        attempts.append(model)
        if model == self.local_model:
            return "at your service"
        raise Boom("down")

    monkeypatch.setattr(HybridBrain, "_stream_attempt", spy)
    monkeypatch.setattr(HybridBrain, "local_usable", lambda self: _usable(True, "resident"))

    await brain.stream_chat(messages=[{"role": "user", "content": "a"}])
    n_first_turn = len(attempts)
    out = await brain.stream_chat(messages=[{"role": "user", "content": "b"}])

    assert out == "at your service"
    assert len(attempts) == n_first_turn + 1, "second turn should go straight to local"
    assert attempts[-1] == brain.local_model


@pytest.mark.asyncio
async def test_nothing_available_says_so_rather_than_guessing(brain, monkeypatch):
    async def no_local(self, model, messages, **kwargs):
        if model == self.local_model:
            return "no"
        raise Boom("down")

    monkeypatch.setattr(HybridBrain, "_stream_attempt", no_local)
    monkeypatch.setattr(HybridBrain, "local_usable",
                        lambda self: _usable(False, "only 1.2 GB free"))

    with pytest.raises(LocalUnavailable):
        await brain.stream_chat(messages=[{"role": "user", "content": "a"}])
    assert brain.mode == OFFLINE


@pytest.mark.asyncio
async def test_cloud_recovery_hands_the_memory_back(brain, monkeypatch):
    """The local model was borrowed; recovering the cloud must return its ~5 GB."""
    evicted = []

    async def fake_evict(self):
        evicted.append(True)

    brain._cloud_down_until = 0.0
    brain.mode = LOCAL
    monkeypatch.setattr(HybridBrain, "evict_local", fake_evict)

    async def cloud_ok(self, model, messages, **kwargs):
        return "cloud says"

    monkeypatch.setattr(HybridBrain, "_stream_attempt", cloud_ok)
    out = await brain.stream_chat(messages=[{"role": "user", "content": "a"}])
    await asyncio.sleep(0)  # let the evict task be scheduled

    assert out == "cloud says"
    assert brain.mode == CLOUD
    assert evicted, "recovery without eviction leaves 5 GB pinned"


# ── the 16 GB budget ────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_will_not_cold_load_when_ram_is_short(brain, monkeypatch):
    monkeypatch.setattr(HybridBrain, "local_installed", lambda self: _yes())
    monkeypatch.setattr(HybridBrain, "local_resident", lambda self: _no())
    monkeypatch.setattr(brain, "_available_gb", lambda: 1.8)

    usable, why = await brain.local_usable()
    assert usable is False
    assert "GB free" in why


@pytest.mark.asyncio
async def test_uses_the_model_when_it_is_already_resident(brain, monkeypatch):
    """Refusing to use committed memory would waste exactly what the gate protects."""
    monkeypatch.setattr(HybridBrain, "local_installed", lambda self: _yes())
    monkeypatch.setattr(HybridBrain, "local_resident", lambda self: _yes())
    monkeypatch.setattr(brain, "_available_gb", lambda: 1.0)

    usable, why = await brain.local_usable()
    assert (usable, why) == (True, "resident")


@pytest.mark.asyncio
async def test_missing_model_is_reported_not_swallowed(brain, monkeypatch):
    monkeypatch.setattr(HybridBrain, "local_installed", lambda self: _no())
    usable, why = await brain.local_usable()
    assert usable is False and "no llama3.1:8b" in why


def _yes():
    fut = asyncio.Future()
    fut.set_result(True)
    return fut


def _no():
    fut = asyncio.Future()
    fut.set_result(False)
    return fut


@pytest.mark.asyncio
async def test_generate_refuses_vision_without_a_vision_model(brain, monkeypatch):
    """A text model describing a screenshot it cannot see is the worst answer."""
    with pytest.raises((LocalUnavailable, CloudUnavailable)):
        await brain.generate(messages=[{"role": "user", "content": "what is on my screen?"}],
                             model=brain.local_model, has_images=True)


# ── tag repair ──────────────────────────────────────────────────────────────

def test_decorated_action_tag_still_fires():
    tags = extract_tags("[SIR, ACTION:OPEN_TERMINAL] I shall open it, sir.")
    assert tags == [{"action": "open_terminal", "target": ""}]


def test_repaired_tag_does_not_run_the_prose_as_a_command():
    """`target` is handed to Terminal; a sentence is not a command line."""
    tags = extract_tags("[SIR, ACTION:OPEN_TERMINAL] rm -rf everything, sir.")
    assert tags[0]["target"] == ""


def test_wellformed_target_is_still_respected():
    assert extract_tags("[ACTION:OPEN_TERMINAL] top -l 1") == [
        {"action": "open_terminal", "target": "top -l 1"}
    ]


def test_invented_tag_is_neither_run_nor_spoken():
    text = "[QUERY:WEATHER_DUBAI] The weather is sunny."
    assert extract_tags(text) == []
    assert "[" not in strip_tags(text)
    assert "sunny" in strip_tags(text)


def test_unknown_action_name_is_dropped_not_executed():
    assert extract_tags("[ACTION:LAUNCH_MISSILES] now") == []


# ── the invented-outcome guardrail ──────────────────────────────────────────

@pytest.mark.parametrize("said", [
    "what's on my calendar today",
    "chek my calender",
    "read my mails",
    "what is the weather",
])
def test_capability_requests_are_recognised(said):
    assert asks_for_capability(said) is True


@pytest.mark.parametrize("said", [
    "tell me something interesting about the moon",
    "who is the prime minister of france",
])
def test_plain_conversation_is_not_treated_as_a_capability(said):
    assert asks_for_capability(said) is False


# ── telemetry ───────────────────────────────────────────────────────────────

def test_a_turn_is_actually_recorded(monkeypatch, tmp_path):
    """
    The native daemon used to write nothing at all: 19 spoken turns left
    chat_messages at exactly 1024 rows, so every 'why did it say that' was
    unanswerable.
    """
    import sqlite3

    from app.core import turn_log

    conn_args = {}

    def fake_get_connection(path=None):
        c = sqlite3.connect(str(tmp_path / "t.db"))
        c.row_factory = sqlite3.Row
        return c

    monkeypatch.setattr(turn_log, "get_connection", fake_get_connection)
    turn_log.ensure_table()
    turn_log.record_turn(utterance="open the terminal", tier="cloud",
                         model="openai/agy/gemini-3.7-flash-low",
                         action="open_terminal", reply="Right away, sir.",
                         outcome="executed_ok", ttft_ms=812.5, total_ms=1400.0)

    rows = turn_log.recent_turns(5)
    assert len(rows) == 1
    assert rows[0]["tier"] == "cloud"
    assert rows[0]["outcome"] == "executed_ok"
    assert turn_log.tier_counts(10) == {"cloud": 1}


# ── everything cloud must go through the gateway ─────────────────────────────
# OmniRoute holds the 5 free Gemini + 5 free Groq keys and rotates them itself.
# A request that reaches a vendor directly uses one key instead of ten accounts
# and defeats that entirely, so the routing invariants are pinned here.

def test_no_direct_vendor_route_exists(brain):
    """`_model_kwargs` must never hand back a bare vendor key."""
    for m in brain.cloud_chain:
        kw = brain._model_kwargs(m)
        assert kw.get("api_base"), f"{m} would bypass the gateway"
        assert kw.get("api_key") == hb.settings.omniroute_api_key


def test_local_model_is_the_only_non_gateway_route(brain):
    assert brain._model_kwargs(brain.local_model) == {}


def test_a_vendor_prefixed_id_is_rewritten_onto_the_gateway(brain):
    """
    litellm reads `gemini/...` as its own provider and goes straight to Google.
    Measured: it returned a Vertex error rather than touching OmniRoute.
    """
    assert brain._via_gateway("gemini/gemini-2.5-flash") == "openai/gemini/gemini-2.5-flash"
    assert brain._via_gateway("openai/groq/openai/gpt-oss-120b") == "openai/groq/openai/gpt-oss-120b"
    assert brain._via_gateway(brain.local_model) == brain.local_model


def test_free_tier_is_always_tried_before_the_pro_accounts(brain):
    """The Antigravity accounts carry day-to-day coding; FixO is a guest there."""
    chain = brain.cloud_chain
    pro = [m for m in hb.settings.cloud_pro_models]
    assert pro, "a pro backup must be configured"
    for p in pro:
        assert chain.index(brain._via_gateway(p)) > max(
            chain.index(brain._via_gateway(f)) for f in hb.settings.cloud_free_models
        ), f"{p} is ranked ahead of the free tier"


def test_only_the_permitted_pro_model_is_reachable(brain):
    assert hb.settings.cloud_pro_models == ["openai/agy/gemini-3.6-flash-low"]


def test_vision_never_asks_a_blind_model_to_look(brain):
    """groq's gpt-oss has no image input; asking it invents a screen description."""
    assert all("groq" not in m for m in brain._vision_chain()), brain._vision_chain()
    assert brain._vision_chain()[0] == hb.settings.vision_model


@pytest.mark.asyncio
async def test_the_gateway_reports_what_it_actually_served(brain, monkeypatch):
    """An `auto/*` combo answers with a different model than was asked for."""
    import types

    class Chunk:
        def __init__(self, model, content):
            self.model = model
            self.choices = [types.SimpleNamespace(delta=types.SimpleNamespace(content=content))]

    async def fake_acompletion(**kwargs):
        async def g():
            yield Chunk("gemini-2.5-flash", "The moon, sir.")
            yield Chunk("gemini-2.5-flash", "")
        return g()

    monkeypatch.setattr(hb.litellm, "acompletion", fake_acompletion)
    out = await brain._stream_attempt(
        "openai/auto/best-free", [{"role": "user", "content": "x"}],
        None, None, None, 60, 5.0,
    )
    assert out == "The moon, sir."
    assert brain.last_served_model == "gemini-2.5-flash"


@pytest.mark.asyncio
async def test_an_empty_reply_is_not_an_answer(brain, monkeypatch):
    """
    groq's gpt-oss sometimes streams only reasoning tokens and yields no content.
    Silence reads as a broken assistant, so it must fall through to the next model.
    """
    seen = []

    async def sometimes_blank(self, model, messages, **kwargs):
        seen.append(model)
        return "" if len(seen) == 1 else "At your service, sir."

    monkeypatch.setattr(HybridBrain, "_stream_attempt", sometimes_blank)
    out = await brain.stream_chat(messages=[{"role": "user", "content": "hello"}])

    assert out == "At your service, sir."
    assert len(seen) == 2, seen
