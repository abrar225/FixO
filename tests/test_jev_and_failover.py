"""
Tests for Jev System One (jev-latest) Integration, Wire Normalization,
Circuit Breaker, and Laya-MLX Local Failover.
"""

from __future__ import annotations

import asyncio
import time
from unittest.mock import AsyncMock, patch

import pytest
import httpx

from decision_router import decision_router, classify_intent_sync, predict_decision_sync
from jev_client import (
    CircuitState,
    JevCircuitBreaker,
    JevClient,
    jev_client,
    normalize_answers,
    normalize_questions,
)


def test_jev_wire_normalization():
    """Verify criteria normalization, 64-item cap, score conversion, and strict wire schema."""
    raw_questions = {
        "candidate": {
            "type": "choice",
            "instructions": "Pick best candidate",
            "criteria": [f"candidate_{i}" for i in range(100)],
        },
        "urgency": {
            "type": "score",
            "instructions": "Rate urgency",
        },
        "is_cmd": {
            "type": "noul",
            "instructions": "Is this a command?",
        },
    }

    wire_q, meta = normalize_questions(raw_questions)

    # 1. Choice criteria converted from list to dict with max 64 items
    assert wire_q["candidate"]["type"] == "choice"
    assert isinstance(wire_q["candidate"]["criteria"], dict)
    assert len(wire_q["candidate"]["criteria"]) == 64
    assert wire_q["candidate"]["criteria"]["candidate_0"] == "candidate_0"

    # 2. Score converted to noul wire question without leaking private keys
    assert wire_q["urgency"]["type"] == "noul"
    assert "_orig_type" not in wire_q["urgency"]
    assert meta["urgency"]["original_type"] == "score"

    # 3. Noul preserved cleanly
    assert wire_q["is_cmd"]["type"] == "noul"

    # 4. Answers normalization
    wire_answers = {
        "candidate": {
            "type": "choice",
            "choice": "candidate_0",
            "confidence": 0.95,
            "probabilities": {"candidate_0": 0.95},
        },
        "urgency": {
            "type": "noul",
            "noul": 0.85,
        },
        "is_cmd": {
            "type": "noul",
            "noul": 0.92,
        },
    }
    norm_answers = normalize_answers(wire_answers, meta)

    assert norm_answers["urgency"]["type"] == "score"
    assert norm_answers["urgency"]["score"] == 8.5
    assert norm_answers["is_cmd"]["confidence"] == 0.92


def test_circuit_breaker_transitions():
    """Test CLOSED -> OPEN -> HALF_OPEN -> CLOSED state machine and immediate trip codes."""
    cb = JevCircuitBreaker(cooldown_s=0.2, consecutive_failure_threshold=2)
    assert cb.state == CircuitState.CLOSED
    assert cb.can_attempt() is True

    # 1. Immediate trip on HTTP 401 (bad/revoked key)
    cb.record_failure(status_code=401)
    assert cb.state == CircuitState.OPEN
    assert cb.is_open is True
    assert cb.can_attempt() is False

    # 2. Reset and verify consecutive failure trip on 5xx/timeout
    cb.reset()
    assert cb.state == CircuitState.CLOSED

    # Failure 1: remains CLOSED
    cb.record_failure(status_code=500)
    assert cb.state == CircuitState.CLOSED
    assert cb.failure_count == 1
    assert cb.can_attempt() is True

    # Failure 2: reaches threshold (2) -> trips to OPEN
    cb.record_failure(status_code=504)
    assert cb.state == CircuitState.OPEN
    assert cb.is_open is True
    assert cb.can_attempt() is False

    # 3. Cooldown transition to HALF_OPEN
    time.sleep(0.25)
    assert cb.state == CircuitState.HALF_OPEN
    # First probe allowed
    assert cb.can_attempt() is True
    # Second concurrent probe blocked
    assert cb.can_attempt() is False

    # Probe succeeds -> transitions to CLOSED
    cb.record_success()
    assert cb.state == CircuitState.CLOSED
    assert cb.failure_count == 0


def test_circuit_breaker_probe_failure_trips_immediately():
    """If the probe in HALF_OPEN fails, it immediately re-trips to OPEN."""
    cb = JevCircuitBreaker(cooldown_s=0.1, consecutive_failure_threshold=2)
    cb.record_failure(status_code=403)
    assert cb.state == CircuitState.OPEN

    time.sleep(0.15)
    assert cb.state == CircuitState.HALF_OPEN
    assert cb.can_attempt() is True

    # Probe fails
    cb.record_failure(status_code=500)
    assert cb.state == CircuitState.OPEN


def test_jev_live_contract():
    """Validate live communication with Experiential Labs jev-latest."""
    res = jev_client.predict_sync(
        {"utterance": "Could you check my calendar for upcoming appointments?"},
        {
            "intent": {
                "type": "choice",
                "instructions": "What is the user's intent?",
                "criteria": ["calendar", "chat"],
            },
            "is_action": {
                "type": "noul",
                "instructions": "Is the user asking to check calendar schedule or appointments?",
            },
            "urgency": {
                "type": "score",
                "instructions": "How urgent is this request?",
            },
        },
        timeout=10.0,
    )
    assert res is not None
    assert "answers" in res
    answers = res["answers"]

    assert answers["intent"]["choice"] == "calendar"
    assert answers["intent"]["confidence"] >= 0.70
    assert float(answers["is_action"]["noul"]) >= 0.70
    assert "score" in answers["urgency"]
    assert 0.0 <= answers["urgency"]["score"] <= 10.0


def test_decision_router_live_intent_classification():
    """Test full natural language intent classification on desktop and GEV actions."""
    # Desktop System Intent
    hit_cal = classify_intent_sync("Could you list the appointments on my calendar today?")
    assert hit_cal is not None
    assert hit_cal["action"] == "check_calendar"

    hit_del = classify_intent_sync("Cancel my 3pm sync with Alex on the calendar")
    assert hit_del is not None
    assert hit_del["action"] == "delete_event"

    hit_screen = classify_intent_sync("What is currently on my display monitor?")
    assert hit_screen is not None
    assert hit_screen["action"] == "describe_screen"

    # GEV 3D Globe Intent
    hit_globe = classify_intent_sync("Show me the live flights overhead on the map")
    assert hit_globe is not None
    assert hit_globe["action"] in ("frame_overhead", "set_layer_visibility", "gev_view")

    # Casual Chat -> returns None (let conversational LLM respond)
    hit_chat = classify_intent_sync("What do you think about the weather in general?")
    # Casual philosophical/conversational questions do not execute destructive actions
    if hit_chat:
        assert hit_chat["action"] != "delete_event"


def test_decision_router_instant_failover_to_laya(monkeypatch):
    """When Jev is OPEN, decision_router fails over to local Laya-MLX instantly without exception."""
    from laya_router import laya_engine
    assert laya_engine.load_sync() is True

    # Force Jev circuit breaker to OPEN
    decision_router.jev.circuit_breaker.record_failure(status_code=403)
    assert decision_router.jev.circuit_breaker.is_open is True

    t0 = time.monotonic()
    res, engine = predict_decision_sync(
        {"utterance": "What is on my calendar today?"},
        {
            "intent": {
                "type": "choice",
                "instructions": "What does user want?",
                "criteria": {"check_calendar": "calendar", "chat": "chat"},
            }
        },
    )
    elapsed_ms = (time.monotonic() - t0) * 1000.0

    assert engine == "laya"
    assert res is not None
    assert "answers" in res
    assert res["answers"]["intent"]["choice"] == "check_calendar"
    # Local Laya-MLX should execute in under 100ms when warm
    assert elapsed_ms < 100.0

    # Clean up circuit breaker
    decision_router.jev.circuit_breaker.reset()
    assert decision_router.jev.circuit_breaker.state == CircuitState.CLOSED


@pytest.mark.asyncio
async def test_turn_runner_integration_with_decision_router():
    """Verify TurnRunner routes a natural language command via decision_router when brain is HybridBrain."""
    from app.core.hybrid_brain import HybridBrain
    from app.core.turn_runner import TurnIO, TurnRunner

    spoken: list[str] = []

    async def fake_speak(text: str) -> None:
        spoken.append(text)

    async def fake_status(state: str) -> None:
        pass

    async def fake_glow(active: bool) -> None:
        pass

    async def fake_chat(text: str) -> None:
        pass

    async def fake_card(text: str) -> None:
        pass

    def fake_schedule(s: str):
        return s

    async def fake_play(tasks: list) -> None:
        pass

    async def fake_cancel(tasks: list) -> None:
        pass

    async def fake_gev(action: str, target: str) -> tuple[bool, str]:
        return True, f"Dispatched {action}"

    async def fake_gev_tags(text: str) -> list:
        return []

    io = TurnIO(
        speak=fake_speak,
        send_chat=fake_chat,
        send_card=fake_card,
        set_status=fake_status,
        set_glow=fake_glow,
        schedule_sentence=fake_schedule,
        play_sentences=fake_play,
        cancel_sentences=fake_cancel,
        dispatch_gev=fake_gev,
        run_gev_tags=fake_gev_tags,
    )

    brain = HybridBrain()

    # Mock decision_router.classify_intent to return check_calendar
    with patch("app.core.turn_runner.decision_router.classify_intent", new_callable=AsyncMock) as mock_route:
        mock_route.return_value = {"action": "check_calendar", "target": ""}

        runner = TurnRunner()
        res = await runner.run(
            raw_utterance="Tell me about my agenda for today",
            user_text="Tell me about my agenda for today",
            history=[],
            brain=brain,
            io=io,
            t0=time.monotonic(),
        )

        assert res.tier == "fast_intent"
        assert "check_calendar" in res.actions
        assert mock_route.await_count == 1


def test_circuit_breaker_probe_recovery_through_predict_decision():
    """Verify probe dispatch in HALF_OPEN recovers circuit to CLOSED through predict_decision without deadlock."""
    cb = decision_router.jev.circuit_breaker
    cb.cooldown_s = 0.1
    cb.record_failure(status_code=403)
    assert cb.state == CircuitState.OPEN

    time.sleep(0.15)
    assert cb.state == CircuitState.HALF_OPEN

    # Calling predict_decision dispatches the probe to Jev, which succeeds and recovers circuit to CLOSED
    res, engine = predict_decision_sync(
        {"utterance": "What is on my calendar today?"},
        {
            "intent": {
                "type": "choice",
                "instructions": "What does user want?",
                "criteria": {"check_calendar": "calendar", "chat": "chat"},
            }
        },
    )
    assert engine == "jev"
    assert res is not None
    assert cb.state == CircuitState.CLOSED
    assert cb._probe_in_flight is False


def test_laya_fallback_handles_score_and_list_criteria():
    """When Jev is OPEN, Laya fallback handles score questions and list criteria symmetrically."""
    from laya_router import laya_engine
    assert laya_engine.load_sync() is True

    # Force Jev circuit breaker to OPEN
    decision_router.jev.circuit_breaker.record_failure(status_code=403)
    assert decision_router.jev.circuit_breaker.is_open is True

    res, engine = predict_decision_sync(
        {"utterance": "Emergency system shutdown required immediately"},
        {
            "priority": {
                "type": "choice",
                "instructions": "Pick priority",
                "criteria": ["critical", "low"],
            },
            "urgency": {
                "type": "score",
                "instructions": "Rate urgency between 0 and 10",
            },
        },
    )
    assert engine == "laya"
    assert res is not None
    assert "answers" in res
    answers = res["answers"]

    assert answers["priority"]["type"] == "choice"
    assert answers["urgency"]["type"] == "score"
    assert "score" in answers["urgency"]
    assert 0.0 <= answers["urgency"]["score"] <= 10.0

    # Reset circuit breaker
    decision_router.jev.circuit_breaker.reset()
    assert decision_router.jev.circuit_breaker.state == CircuitState.CLOSED


def test_decision_router_natural_language_coverage():
    """Verify broad natural language expressions route accurately across desktop and GEV."""
    hit_agenda = classify_intent_sync("Tell me about my agenda for today")
    assert hit_agenda is not None
    assert hit_agenda["action"] == "check_calendar"

    hit_weather = classify_intent_sync("Is it freezing in Boston?")
    assert hit_weather is not None
    assert hit_weather["action"] == "weather"
    assert "Boston" in hit_weather["target"]

    hit_mail = classify_intent_sync("Do I have any new messages?")
    assert hit_mail is not None
    assert hit_mail["action"] == "check_mail"

    hit_fly = classify_intent_sync("Fly to Paris")
    assert hit_fly is not None
    assert hit_fly["action"] in ("fly_to_location", "gev_view")

    hit_term = classify_intent_sync("Run bash command on terminal")
    assert hit_term is not None
    assert hit_term["action"] == "open_terminal"


@pytest.mark.asyncio
async def test_turn_runner_unmocked_agenda_routing():
    """Verify TurnRunner routes 'Tell me about my agenda for today' unmocked via Jev System One."""
    from app.core.hybrid_brain import HybridBrain
    from app.core.turn_runner import TurnIO, TurnRunner

    spoken: list[str] = []

    async def fake_speak(text: str) -> None:
        spoken.append(text)

    async def fake_status(state: str) -> None:
        pass

    async def fake_glow(active: bool) -> None:
        pass

    async def fake_chat(text: str) -> None:
        pass

    async def fake_card(text: str) -> None:
        pass

    def fake_schedule(s: str):
        return s

    async def fake_play(tasks: list) -> None:
        pass

    async def fake_cancel(tasks: list) -> None:
        pass

    async def fake_gev(action: str, target: str) -> tuple[bool, str]:
        return True, f"Dispatched {action}"

    async def fake_gev_tags(text: str) -> list:
        return []

    io = TurnIO(
        speak=fake_speak,
        send_chat=fake_chat,
        send_card=fake_card,
        set_status=fake_status,
        set_glow=fake_glow,
        schedule_sentence=fake_schedule,
        play_sentences=fake_play,
        cancel_sentences=fake_cancel,
        dispatch_gev=fake_gev,
        run_gev_tags=fake_gev_tags,
    )

    brain = HybridBrain()
    runner = TurnRunner()

    res = await runner.run(
        raw_utterance="Tell me about my agenda for today",
        user_text="Tell me about my agenda for today",
        history=[],
        brain=brain,
        io=io,
        t0=time.monotonic(),
    )

    assert res.tier == "fast_intent"
    assert "check_calendar" in res.actions
