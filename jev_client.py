"""
Jev System One (TypeSafe AI via Experiential Labs) Async Client & Circuit Breaker.

Cloud-accelerated System 1 decision engine executing bounded typed operations
(choice, noul, score) in ~500-1500 ms. Dramatically cuts expensive conversational
LLM token usage and round-trip latency.

Resilience architecture:
- Auto-recovering circuit breaker:
  * Trips immediately to OPEN on HTTP 401 (invalid/revoked key), 402 (payment required),
    or 403 (model ungranted/deprecated).
  * Trips to OPEN on 2 consecutive timeouts or 5xx gateway errors.
  * In OPEN state, immediately fails over with 0ms latency penalty.
  * After 60s cooldown, allows 1 trial probe in HALF_OPEN state to recover automatically.
- Strict Wire Contract Normalization:
  * Jev strictly requires choice criteria to be dict[str, str] (max 64 items), rejecting lists with HTTP 400.
  * Converts list criteria to dict automatically.
  * Normalizes continuous score requests to noul probabilities.
  * Normalizes noul responses (both 'noul' and 'confidence' exposed).
"""

from __future__ import annotations

import asyncio
import enum
import logging
import os
import threading
import time
from typing import Any, Optional

import httpx

from app.core.config import settings

log = logging.getLogger("fixo.jev")

DEFAULT_JEV_API_KEY = "xpl_7f9eed40d4a4bfd0870e625fbd873a96f231119b"
DEFAULT_JEV_BASE_URL = "https://api.experientiallabs.ai/v1/systemone"
DEFAULT_JEV_MODEL = "jev-latest"
DEFAULT_JEV_TIMEOUT_S = 2.0
DEFAULT_JEV_COOLDOWN_S = 60.0


class CircuitState(str, enum.Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


class JevCircuitBreaker:
    """
    Thread-safe circuit breaker protecting the voice pipeline from cloud latency spikes,
    payment/credit cutoffs (402), key revocations (401), and model deprecation (403).
    """

    def __init__(
        self,
        cooldown_s: float = DEFAULT_JEV_COOLDOWN_S,
        consecutive_failure_threshold: int = 2,
    ) -> None:
        self.cooldown_s = cooldown_s
        self.consecutive_failure_threshold = consecutive_failure_threshold
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._opened_at = 0.0
        self._last_failure_reason = ""
        self._probe_in_flight = False
        self._lock = threading.Lock()

    @property
    def state(self) -> CircuitState:
        with self._lock:
            if self._state == CircuitState.OPEN:
                if time.monotonic() - self._opened_at >= self.cooldown_s:
                    self._state = CircuitState.HALF_OPEN
                    self._probe_in_flight = False
            return self._state

    @property
    def failure_count(self) -> int:
        with self._lock:
            return self._failure_count

    @property
    def last_failure_reason(self) -> str:
        with self._lock:
            return self._last_failure_reason

    @property
    def opened_at(self) -> float:
        with self._lock:
            return self._opened_at

    @property
    def is_open(self) -> bool:
        return self.state == CircuitState.OPEN

    def can_attempt(self) -> bool:
        """
        Check if a request is permitted. Returns False immediately when circuit is OPEN
        to guarantee 0ms overhead during cloud outages.
        """
        with self._lock:
            now = time.monotonic()
            if self._state == CircuitState.OPEN:
                if now - self._opened_at >= self.cooldown_s:
                    self._state = CircuitState.HALF_OPEN
                    self._probe_in_flight = True
                    log.info("🔄 Jev circuit breaker entered HALF_OPEN (probing 1 request)")
                    return True
                return False

            if self._state == CircuitState.HALF_OPEN:
                if not self._probe_in_flight:
                    self._probe_in_flight = True
                    log.info("🔄 Jev circuit breaker probe dispatched in HALF_OPEN")
                    return True
                return False

            return True

    def record_success(self) -> None:
        """Record successful round-trip, resetting circuit to CLOSED."""
        with self._lock:
            if self._state != CircuitState.CLOSED:
                log.info("✅ Jev circuit breaker recovered -> CLOSED")
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            self._probe_in_flight = False
            self._last_failure_reason = ""

    def record_failure(
        self,
        status_code: Optional[int] = None,
        exc: Optional[Exception] = None,
    ) -> None:
        """
        Record failure. Immediate trip on 401/402/403 or during HALF_OPEN probe.
        Consecutive trip after threshold (default 2) for timeouts or 5xx errors.
        """
        with self._lock:
            now = time.monotonic()
            if status_code is not None:
                reason = f"HTTP {status_code}"
            elif exc is not None:
                reason = f"{type(exc).__name__}: {exc}"
            else:
                reason = "Unknown error"

            self._last_failure_reason = reason

            immediate_trip = status_code in (401, 402, 403)
            was_half_open = self._state == CircuitState.HALF_OPEN

            if immediate_trip or was_half_open:
                self._state = CircuitState.OPEN
                self._opened_at = now
                self._probe_in_flight = False
                self._failure_count = max(self._failure_count + 1, self.consecutive_failure_threshold)
                log.warning("🚨 Jev circuit breaker TRIPPED to OPEN: %s", reason)
                return

            self._failure_count += 1
            if self._failure_count >= self.consecutive_failure_threshold:
                self._state = CircuitState.OPEN
                self._opened_at = now
                self._probe_in_flight = False
                log.warning(
                    "🚨 Jev circuit breaker TRIPPED to OPEN after %d consecutive failures: %s",
                    self._failure_count,
                    reason,
                )

    def reset(self) -> None:
        """Force reset circuit breaker to initial CLOSED state."""
        with self._lock:
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            self._probe_in_flight = False
            self._opened_at = 0.0
            self._last_failure_reason = ""


def normalize_questions(questions: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Normalize decision questions for Jev System One wire protocol:
    1. If `choice` criteria is a list[str], convert to dict[str, str].
    2. Enforce 2 <= len(criteria) <= 64 (Jev strictly rejects < 2 or > 64 items with HTTP 400).
    3. If `score` question, normalize to `noul` probability question.
    4. Strip any non-wire keys to satisfy Jev's strict schema validator.
    """
    wire_questions: dict[str, Any] = {}
    metadata: dict[str, Any] = {}

    for q_name, q_spec in questions.items():
        if not isinstance(q_spec, dict):
            continue
        q_type = q_spec.get("type")
        metadata[q_name] = {"original_type": q_type}

        if q_type == "choice":
            criteria = q_spec.get("criteria")
            if isinstance(criteria, list):
                # Jev strictly rejects list criteria with HTTP 400
                norm_crit = {str(item): str(item) for item in criteria[:64]}
            elif isinstance(criteria, dict):
                norm_crit = {str(k): str(v) for k, v in list(criteria.items())[:64]}
            else:
                norm_crit = {}

            # Jev strictly rejects choice criteria with fewer than 2 items with HTTP 400
            if len(norm_crit) == 0:
                norm_crit = {"yes": "yes", "no": "no"}
            elif len(norm_crit) == 1:
                norm_crit["other"] = "none of the above"

            wire_questions[q_name] = {
                "type": "choice",
                "instructions": str(q_spec.get("instructions", "")),
                "criteria": norm_crit,
            }
        elif q_type == "score":
            # Jev doesn't support raw 'score' type; map to 'noul'
            orig_inst = str(q_spec.get("instructions", ""))
            wire_questions[q_name] = {
                "type": "noul",
                "instructions": f"Evaluate certainty between 0.0 and 1.0: {orig_inst}".strip(),
            }
        elif q_type == "noul":
            wire_questions[q_name] = {
                "type": "noul",
                "instructions": str(q_spec.get("instructions", "")),
            }
        else:
            wire_questions[q_name] = dict(q_spec)

    return wire_questions, metadata


def normalize_answers(answers: dict[str, Any], metadata: dict[str, Any]) -> dict[str, Any]:
    """
    Normalize Jev and Laya responses so caller can consume them seamlessly:
    - Provides both `noul` and `confidence` on noul responses.
    - Restores `score` answers when caller requested `type: score`.
    - Ensures `confidence` and `probabilities` exist on choice responses.
    """
    normalized: dict[str, Any] = {}
    for q_name, ans in answers.items():
        if not isinstance(ans, dict):
            normalized[q_name] = ans
            continue
        a = dict(ans)
        orig_meta = metadata.get(q_name, {})
        orig_type = orig_meta.get("original_type")

        if orig_type == "score":
            a["type"] = "score"
            noul_val = a.get("noul")
            if noul_val is not None:
                a["score"] = round(float(noul_val) * 10.0, 2)
            elif "confidence" in a:
                a["score"] = round(float(a["confidence"]) * 10.0, 2)
            else:
                a["score"] = 0.0
        elif orig_type == "noul":
            if "noul" in a and "confidence" not in a:
                a["confidence"] = a["noul"]
            elif "confidence" in a and "noul" not in a:
                a["noul"] = a["confidence"]
        elif orig_type == "choice":
            choice_val = a.get("choice")
            probs = a.get("probabilities")
            if probs and choice_val in probs and "confidence" not in a:
                a["confidence"] = probs[choice_val]
            elif "confidence" in a and not probs:
                a["probabilities"] = {choice_val: a["confidence"]}

        normalized[q_name] = a
    return normalized


class JevClient:
    """
    Async client for TypeSafe AI Jev System One with connection pooling and circuit breaking.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout_s: Optional[float] = None,
        cooldown_s: Optional[float] = None,
        enabled: Optional[bool] = None,
    ) -> None:
        self.api_key = api_key or getattr(settings, "experiential_api_key", "") or os.getenv("EXPERIENTIAL_API_KEY", DEFAULT_JEV_API_KEY)
        base = base_url or getattr(settings, "experiential_base_url", "") or os.getenv("EXPERIENTIAL_BASE_URL", DEFAULT_JEV_BASE_URL)
        self.base_url = base.rstrip("/")
        self.model = model or getattr(settings, "jev_model", "") or os.getenv("FIXO_JEV_MODEL", DEFAULT_JEV_MODEL)
        self.timeout_s = timeout_s if timeout_s is not None else getattr(settings, "jev_timeout_s", DEFAULT_JEV_TIMEOUT_S)
        cooldown = cooldown_s if cooldown_s is not None else getattr(settings, "jev_cooldown_s", DEFAULT_JEV_COOLDOWN_S)
        self.enabled = enabled if enabled is not None else getattr(settings, "jev_enabled", True)

        self.circuit_breaker = JevCircuitBreaker(cooldown_s=cooldown)
        self._http_client: Optional[httpx.AsyncClient] = None
        self._client_loop: Optional[asyncio.AbstractEventLoop] = None
        self._client_lock = threading.Lock()

    async def _get_client(self) -> httpx.AsyncClient:
        current_loop = asyncio.get_running_loop()
        if (
            self._http_client is None
            or self._http_client.is_closed
            or self._client_loop is not current_loop
        ):
            with self._client_lock:
                if (
                    self._http_client is None
                    or self._http_client.is_closed
                    or self._client_loop is not current_loop
                ):
                    self._http_client = httpx.AsyncClient(
                        timeout=httpx.Timeout(self.timeout_s, connect=min(1.0, self.timeout_s)),
                        limits=httpx.Limits(max_keepalive_connections=10, max_connections=20),
                        headers={
                            "Authorization": f"Bearer {self.api_key}",
                            "Content-Type": "application/json",
                        },
                    )
                    self._client_loop = current_loop
        return self._http_client

    async def aclose(self) -> None:
        """Close connection pool."""
        with self._client_lock:
            client = self._http_client
            self._http_client = None
            self._client_loop = None
        if client and not client.is_closed:
            await client.aclose()

    async def predict(
        self,
        state: dict[str, Any] | str,
        questions: dict[str, Any],
        timeout: Optional[float] = None,
    ) -> Optional[dict[str, Any]]:
        """
        Execute bounded typed decision on Jev System One.
        Returns normalized response dict on success, or None on failure/circuit trip.
        """
        if not self.enabled or not self.api_key:
            return None

        state_dict = {"utterance": ""} if state is None else ({"utterance": state} if isinstance(state, str) else state)
        norm_questions, q_metadata = normalize_questions(questions)
        if not norm_questions:
            return None

        if not self.circuit_breaker.can_attempt():
            log.debug("Jev circuit breaker is %s; skipping cloud call", self.circuit_breaker.state.value)
            return None

        payload = {
            "model": self.model,
            "state": state_dict,
            "questions": norm_questions,
        }

        call_timeout = timeout if timeout is not None else self.timeout_s
        client = await self._get_client()

        t0 = time.monotonic()
        try:
            resp = await client.post(self.base_url, json=payload, timeout=call_timeout)
            elapsed_ms = (time.monotonic() - t0) * 1000.0

            if resp.status_code == 200:
                self.circuit_breaker.record_success()
                data = resp.json()
                answers = data.get("answers", {})
                norm_answers = normalize_answers(answers, q_metadata)
                log.info("⚡ Jev System One decision returned in %.1fms (id=%s)", elapsed_ms, data.get("id"))
                return {
                    "id": data.get("id"),
                    "model": data.get("model", self.model),
                    "answers": norm_answers,
                    "usage": data.get("usage", {}),
                    "provider": data.get("provider", "typesafe"),
                }

            # HTTP failure status codes
            log.warning("Jev request failed with HTTP %d in %.1fms: %s", resp.status_code, elapsed_ms, resp.text[:200])
            self.circuit_breaker.record_failure(status_code=resp.status_code)
            return None

        except httpx.TimeoutException as exc:
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            log.warning("Jev call timed out after %.1fms (>%.1fs): %s", elapsed_ms, call_timeout, exc)
            self.circuit_breaker.record_failure(exc=exc)
            return None
        except Exception as exc:
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            log.warning("Jev call error in %.1fms: %s", elapsed_ms, exc)
            self.circuit_breaker.record_failure(exc=exc)
            return None

    def predict_sync(
        self,
        state: dict[str, Any] | str,
        questions: dict[str, Any],
        timeout: Optional[float] = None,
    ) -> Optional[dict[str, Any]]:
        """Synchronous wrapper for tests or non-async callers."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            # If already running an event loop in thread, run in a separate worker thread
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(lambda: asyncio.run(self.predict(state, questions, timeout))).result()
        return asyncio.run(self.predict(state, questions, timeout))


# Singleton instance
jev_client = JevClient()
