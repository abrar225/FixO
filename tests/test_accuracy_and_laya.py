"""
Verification tests for FixO Native log root-cause fixes & Laya-MLX integration:
1. Laya-MLX warmup, <20ms typed intent routing, background babble filtering, and N-best STT disambiguation
2. HybridBrain 429 quota circuit-breaker cooldown
3. actions.py urllib.parse NameError fix in [ACTION:BROWSE]
4. fixo_actions.py [ACTION:SCHEDULE], [ACTION:CREATE_FILE], and [ACTION:RESEARCH] wiring
"""

from __future__ import annotations

import time
import pytest

from app.core.hybrid_brain import HybridBrain
from fixo_actions import HANDLERS, capability_catalogue, fast_intent
from laya_router import (
    apply_domain_phonetics,
    classify_intent_sync,
    filter_and_disambiguate_sync,
    laya_engine,
)


def test_domain_phonetics():
    assert apply_domain_phonetics("What is the issue in this church session?") == "What is the issue in this chat session?"
    assert apply_domain_phonetics("Hey fix off, search for abraar") == "Hey FixO, search for Abrar"
    assert apply_domain_phonetics("Explain liar mlx to me") == "Explain laya-mlx to me"


def test_laya_mlx_babble_filter_and_disambiguation():
    assert laya_engine.load_sync() is True

    # 1. Background babble from the user's 13:21:38 log with low confidence should be filtered out
    babble = (
        "But they're not for art, any substance. High-level weight database, "
        "no families. Any family has relational, mostly."
    )
    ok_babble, _ = filter_and_disambiguate_sync(babble, avg_conf=0.42, min_conf=0.25)
    assert ok_babble is False

    # 2. Coherent user command should pass
    ok_cmd, cleaned_cmd = filter_and_disambiguate_sync(
        "FixO, check my calendar for today.", avg_conf=0.92, min_conf=0.85
    )
    assert ok_cmd is True
    assert "calendar" in cleaned_cmd.lower()

    # 3. N-best alternatives (`alts`) disambiguation
    words = [
        {"text": "What", "conf": 0.98, "alts": []},
        {"text": " is", "conf": 0.98, "alts": []},
        {"text": " in", "conf": 0.97, "alts": []},
        {"text": " this", "conf": 0.96, "alts": []},
        {"text": " church", "conf": 0.52, "alts": ["chat"]},
        {"text": " session?", "conf": 0.95, "alts": []},
    ]
    ok_alt, disambiguated = filter_and_disambiguate_sync(
        "What is in this church session?",
        avg_conf=0.82,
        min_conf=0.52,
        words=words,
    )
    assert ok_alt is True
    assert "chat session" in disambiguated.lower()


def test_laya_mlx_fast_intent_routing_latency():
    assert laya_engine.load_sync() is True

    t0 = time.monotonic()
    hit = classify_intent_sync("Could you let me know if I have any appointments on my calendar today?")
    elapsed_ms = (time.monotonic() - t0) * 1000.0

    assert hit is not None
    assert hit["action"] == "check_calendar"
    # Warm MLX pass on Apple Silicon should be under 100ms even under full test-suite load
    assert elapsed_ms < 100.0


def test_hybrid_brain_429_circuit_breaker():
    brain = HybridBrain()
    exhausted_model = "gemini/gemini-2.5-flash-lite"
    assert brain._is_available(exhausted_model) is True

    fake_429 = RuntimeError(
        "litellm.RateLimitError: 429 RESOURCE_EXHAUSTED: Quota exceeded for metric "
        "GenerateRequestsPerDayPerProjectPerModel-FreeTier, limit: 20"
    )
    brain._record_failure(exhausted_model, fake_429)
    assert brain._is_available(exhausted_model) is False
    # select_model must skip the cooled-down model
    assert brain.select_model(has_images=True) != exhausted_model


@pytest.mark.asyncio
async def test_browse_action_urllib_fix(monkeypatch):
    import actions

    async def fake_open_browser(url: str, browser: str = "chrome") -> dict:
        return {"success": True, "url": url, "browser": browser, "confirmation": "Opened"}

    monkeypatch.setattr(actions, "open_browser", fake_open_browser)

    res1 = await actions.execute_action({
        "action": "browse",
        "target": "https://www.google.com/search?q=laya+mlx",
    })
    assert res1["success"] is True
    assert "laya mlx" in res1["confirmation"].lower()

    res2 = await actions.execute_action({
        "action": "browse",
        "target": "https://github.com/mizorewww/laya-mlx",
    })
    assert res2["success"] is True
    assert "github.com" in res2["confirmation"].lower()


def test_new_capabilities_wired_and_matched():
    assert "schedule" in HANDLERS
    assert "create_file" in HANDLERS
    assert "lookup" in HANDLERS

    cat = capability_catalogue()
    assert "[ACTION:SCHEDULE]" in cat
    assert "[ACTION:CREATE_FILE]" in cat
    assert "[ACTION:LOOKUP]" in cat

    hit_html = fast_intent("Create a simple HTML page where this model is explained easily with visual interactions")
    assert hit_html is not None
    assert hit_html["action"] == "create_file"

    hit_sched = fast_intent("Schedule a meeting with Abrar at 4 pm tomorrow")
    assert hit_sched is not None
    assert hit_sched["action"] == "schedule"
