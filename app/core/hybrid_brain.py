"""
Hybrid Brain for FixO Native.

Three responsibilities, in priority order:

1. Cloud first. Every turn is answered by OmniRoute / Groq / Gemini while the
   cloud tier is healthy.
2. Local last, and only when it is needed. llama3.1:8b is the sole model this
   install carries; it is never loaded at boot, only when the cloud tier has
   actually failed, and it is evicted again once the cloud recovers. A 16 GB
   machine cannot afford an idle 5 GB GPU allocation.
3. Tell the truth about which of the two happened. `mode` is the single source
   of that answer and is surfaced by /api/status.

Provider routing, speculative intent parsing, and first-chunk TTS synthesis.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from typing import AsyncIterator, Callable, Optional, Tuple

import httpx
import litellm

from app.core.config import settings

litellm.suppress_debug_info = True

log = logging.getLogger("fixo.brain")

# Punctuation regex for sentence chunking
_EARLY_PUNCT_RE = re.compile(r"([.!?,\n])")
_ACTION_TAG_RE = re.compile(r"\[\s*ACTION\s*:\s*([A-Z_]+)(?:[\s:]+([^\]]*?))?\s*\]", re.IGNORECASE)
_RETRY_IN_RE = re.compile(r"retry in (\d+(?:\.\d+)?)s", re.IGNORECASE)
_REFUSAL_RE = re.compile(
    r"^\s*i(?:'m|’m|\s+am)?\s+sorry(?:,\s*sir)?,?\s+but\s+i\s+(?:can(?:'t|’t|not)|am\s+unable\s+to)\s+(?:help|assist|comply)\s+with\s+that\b",
    re.IGNORECASE,
)

# ── budgets ──────────────────────────────────────────────────────────────────
# One budget per turn, not per provider. Before, every turn re-probed four dead
# providers serially and each got its own 7 s timeout, so a turn could quietly
# burn tens of seconds before admitting the cloud was gone.
CLOUD_TURN_BUDGET_S = float(os.getenv("FIXO_CLOUD_TURN_BUDGET_S", "7.0"))
CLOUD_MIN_ATTEMPT_S = float(os.getenv("FIXO_CLOUD_MIN_ATTEMPT_S", "1.5"))
CLOUD_COOLDOWN_S = float(os.getenv("FIXO_CLOUD_COOLDOWN_S", "120"))

# A cold llama3.1:8b load measures ~4.6 s from the internal SSD, so the local
# tier needs room for load + first sentence.
LOCAL_TIMEOUT_S = float(os.getenv("FIXO_LOCAL_TIMEOUT_S", "30"))
LOCAL_KEEP_ALIVE_S = int(os.getenv("FIXO_LOCAL_KEEP_ALIVE_S", "600"))
# 450 tokens is ~10 sentences FixO was never supposed to say, and at the local
# tier's ~22 tok/s it costs 20 s of a spoken turn. A butler answer fits in 120.
LOCAL_MAX_TOKENS = int(os.getenv("FIXO_LOCAL_MAX_TOKENS", "120"))
# Measured resident cost of llama3.1:8b @ 2048 ctx is ~4.7 GB. macOS purges
# file cache dynamically when Ollama loads. Set realistic threshold for 16GB Mac.
LOCAL_MIN_AVAILABLE_GB = float(os.getenv("FIXO_LOCAL_MIN_AVAILABLE_GB", "2.2"))

CLOUD = "cloud"
LOCAL = "local"
OFFLINE = "offline"


class CloudUnavailable(RuntimeError):
    """The whole cloud tier failed this turn; the local tier takes over."""


class LocalUnavailable(RuntimeError):
    """Nothing can answer. Reported honestly instead of guessed around."""


class HybridBrain:
    """Cloud-first, local-on-degradation router with a tier circuit breaker."""

    def __init__(self):
        self.primary_provider = "omniroute" if settings.use_omniroute else "none"
        self.vision_model = settings.vision_model
        self.local_model = f"ollama/{settings.ollama_model}"
        # Free tier, then the single permitted pro model. OmniRoute rotates the
        # accounts behind each of these itself, so this list is a *tier order*,
        # not a retry matrix.
        self.cloud_chain = []
        for m in ([settings.omniroute_model] + settings.cloud_free_models
                  + settings.cloud_pro_models):
            g = self._via_gateway(m) if m else ""
            if g and g not in self.cloud_chain:
                self.cloud_chain.append(g)
        # Kept as a name for the tests that assert a cooled model is skipped.
        self.omniroute_fallbacks = [m for m in self.cloud_chain[1:]]
        # Per-model breaker: monotonic timestamp until which a model is skipped.
        self._cooldown_until: dict[str, float] = {}
        # Tier breaker: the thing the per-model list could not express. A cooled
        # model used to be retried on the very next turn, because the fallback
        # loop walked `available + cooled` — the breaker could never hold.
        self._cloud_down_until: float = 0.0
        self.mode: str = CLOUD
        self.last_reason: str = ""
        self.last_model_used: str = ""
        # What the gateway *actually* served, which for an `auto/*` combo is not
        # the id we asked for.
        self.last_served_model: str = ""
        # Wall time to open the stream. For the local tier this is where a cold
        # 4.9 GB load shows up, so it is the number that proves Phase 0 worked.
        self.last_connect_ms: float = 0.0

    # ── per-model breaker ────────────────────────────────────────────────────
    def _is_available(self, model: str) -> bool:
        return time.monotonic() >= self._cooldown_until.get(model, 0.0)

    def _record_failure(self, model: str, exc: Exception) -> None:
        msg = str(exc)
        first_line = msg.splitlines()[0][:180] if msg else type(exc).__name__
        if any(k in msg for k in ("429", "RateLimitError", "RESOURCE_EXHAUSTED", "Quota exceeded")):
            if "PerDay" in msg or "GenerateRequestsPerDay" in msg:
                cooldown = 3600.0  # Daily quota exhausted -> skip for 1 hour
            else:
                m = _RETRY_IN_RE.search(msg)
                cooldown = max(15.0, min(600.0, float(m.group(1)) + 2.0)) if m else 120.0
            self._cooldown_until[model] = time.monotonic() + cooldown
            log.warning("⚡ Model %s rate-limited (429); circuit-breaker cooldown %.0fs", model, cooldown)
        else:
            log.warning("Model %s failed (%s)", model, first_line)

    # ── tier breaker ─────────────────────────────────────────────────────────
    def cloud_up(self) -> bool:
        return time.monotonic() >= self._cloud_down_until

    def _trip_cloud(self, reason: str) -> None:
        self._cloud_down_until = time.monotonic() + CLOUD_COOLDOWN_S
        self.last_reason = reason
        log.warning("☁️  Cloud tier exhausted; stepping down to local for %.0fs (%s)",
                    CLOUD_COOLDOWN_S, reason[:140])

    def _restore_cloud(self) -> None:
        if self.mode != CLOUD:
            log.info("☁️  Cloud tier recovered; promoting back from %s.", self.mode)
        self._cloud_down_until = 0.0
        self.mode = CLOUD
        self.last_reason = ""

    # ── local tier: budget, residency, eviction ──────────────────────────────
    def _ollama_base(self) -> str:
        return settings.ollama_host.rstrip("/")

    def _available_gb(self) -> float:
        """Free RAM the local model can be loaded into, in GB. 0.0 if unknown."""
        try:
            import psutil

            return psutil.virtual_memory().available / 1e9
        except Exception:
            return 0.0

    async def local_resident(self) -> bool:
        """Is the model already in memory? Cheaper than any headroom check."""
        try:
            async with httpx.AsyncClient(timeout=2.0) as c:
                r = await c.get(f"{self._ollama_base()}/api/ps")
                names = {m.get("name", "") for m in r.json().get("models", [])}
            return settings.ollama_model in names
        except Exception:
            return False

    async def local_installed(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=2.0) as c:
                r = await c.get(f"{self._ollama_base()}/api/tags")
                names = {m.get("name", "") for m in r.json().get("models", [])}
            return settings.ollama_model in names
        except Exception:
            return False

    async def local_usable(self) -> Tuple[bool, str]:
        """
        Can the local tier be used right now?

        Already-resident is always a yes: the memory is committed either way, so
        refusing to use it would waste the very allocation the gate was guarding.
        Loading from cold is refused when headroom is short — that is the case
        that would push a 16 GB machine into swapping.
        """
        if settings.use_local_brain:
            return True, "forced"
        if not await self.local_installed():
            return False, f"ollama has no {settings.ollama_model} (is the server up, and the model store present?)"
        if await self.local_resident():
            return True, "resident"
        free = self._available_gb()
        if free < LOCAL_MIN_AVAILABLE_GB:
            return False, f"only {free:.1f} GB free; needs {LOCAL_MIN_AVAILABLE_GB:.1f} GB"
        return True, "load"

    async def evict_local(self) -> None:
        """Hand the GPU memory back. Called when the cloud recovers, not on a timer."""
        try:
            async with httpx.AsyncClient(timeout=10.0) as c:
                await c.post(f"{self._ollama_base()}/api/chat",
                             json={"model": settings.ollama_model, "messages": [], "keep_alive": 0})
            log.info("🧹 Local brain unloaded; its ~5 GB is returned to the system.")
        except Exception as exc:
            log.debug("Evict skipped: %s", exc)

    # ── selection ───────────────────────────────────────────────────────────
    @staticmethod
    def _via_gateway(model: str) -> str:
        """
        Force a gateway-addressed model id onto litellm's OpenAI-compatible route.

        Without the `openai/` prefix litellm parses `gemini/...` or `groq/...` as
        its own provider and sends the request straight to that vendor with the
        project's single API key — bypassing the ten pooled accounts. It did.
        """
        m = (model or "").strip()
        if not m or m == "ollama" or m.startswith("ollama/"):
            return m
        if not settings.use_omniroute:
            return m
        return m if m.startswith("openai/") else f"openai/{m}"

    def _vision_chain(self) -> list[str]:
        """Vision-capable models only, free first. Groq's gpt-oss cannot see."""
        free = [m for m in settings.cloud_free_models if "gemini" in m]
        return [self.vision_model] + [m for m in free if m != self.vision_model] + settings.cloud_pro_models

    def select_model(self, has_images: bool = False, complex_reasoning: bool = False) -> str:
        """First model in the tier order that is not currently cooling."""
        if settings.use_local_brain:
            return self.local_model
        if not settings.use_omniroute or not self.cloud_up():
            return ""

        chain = [self._via_gateway(m) for m in self._vision_chain()] if has_images else self.cloud_chain
        for cand in chain:
            if cand and self._is_available(cand):
                return cand
        return chain[0] if chain else ""

    def _model_kwargs(self, model: str) -> dict:
        """
        Everything that is not the local model goes to the gateway, always.

        There is deliberately no direct-Groq or direct-Gemini branch: those keys
        are single, and the pooled accounts behind OmniRoute are what makes the
        free tier last. `GROQ_API_KEY` in .env is rejected outright anyway.
        """
        if model == self.local_model or model.startswith("ollama/"):
            return {}
        if settings.use_omniroute:
            return {"api_base": settings.omniroute_base_url, "api_key": settings.omniroute_api_key}
        return {}

    def _cloud_candidates(self, chosen: str, has_images: bool) -> list[str]:
        """Ordered, de-duplicated cloud attempts — available models only."""
        chain = [self._via_gateway(m) for m in self._vision_chain()] if has_images else self.cloud_chain
        ordered = ([chosen] if chosen else []) + [m for m in chain if m != chosen]
        seen: list[str] = []
        for m in ordered:
            if m and m not in seen:
                seen.append(m)
        return [m for m in seen if self._is_available(m)]

    async def generate(
        self,
        messages: list[dict],
        system: str = "",
        max_tokens: int = 256,
        model: Optional[str] = None,
        has_images: bool = False,
        timeout: float = 8.0,
    ):
        """One-shot completion for screen.py, fixo_actions.py and memory.py."""
        full_msgs = ([{"role": "system", "content": system}] if system else []) + list(messages)
        chosen = self._via_gateway(model) if model else self.select_model(has_images=has_images)

        if has_images:
            # A text-only model will describe a screenshot it cannot see,
            # fluently. Refusing is the only correct answer here.
            if not chosen or chosen == self.local_model or "ollama" in chosen:
                raise LocalUnavailable("no vision-capable model is available, sir")
            if not self.cloud_up():
                raise CloudUnavailable("cloud tier is stepping down; vision is unavailable")

        attempts = [chosen] if model else self._cloud_candidates(chosen, has_images)
        if not attempts:
            # Every candidate is cooling. `raise None` is a TypeError, which is a
            # confusing thing to discover while someone is waiting for an answer.
            raise CloudUnavailable("every cloud model is in cooldown")
        last_err: Optional[Exception] = None
        for cand in attempts:
            kwargs = {
                "model": cand,
                "messages": full_msgs,
                "max_tokens": max_tokens,
                "temperature": 0.4,
                "timeout": timeout,
                "num_retries": 0,
                **self._model_kwargs(cand),
            }
            try:
                resp = await litellm.acompletion(**kwargs)
                # The gateway answers with the model it actually used, which is
                # how a `auto/*` combo or a rotated account becomes visible.
                self.last_served_model = getattr(resp, "model", "") or ""
                return resp
            except Exception as exc:
                last_err = exc
                self._record_failure(cand, exc)
        raise last_err

    async def _stream_attempt(
        self,
        model: str,
        messages: list[dict],
        on_token: Optional[Callable[[str], None]],
        on_speculative_action: Optional[Callable[[str, str], None]],
        on_sentence_chunk: Optional[Callable[[str], None]],
        max_tokens: int,
        timeout: float,
    ) -> str:
        """One streamed completion against one model. Raises; the caller decides what that means."""
        self.last_model_used = model
        kwargs = {
            "model": model,
            "messages": messages,
            "stream": True,
            "temperature": 0.4,
            "max_tokens": max_tokens,
            "timeout": timeout,
            "num_retries": 0,
            **self._model_kwargs(model),
        }
        if model == self.local_model:
            # Local residency is the point of Phase 2: keep it a defined time
            # instead of letting Ollama evict it mid-conversation or pin it forever.
            kwargs["keep_alive"] = LOCAL_KEEP_ALIVE_S
            kwargs["num_ctx"] = 2048

        full_response: list[str] = []
        token_count = 0
        speculative_buffer = ""
        action_detected = False
        sentence_buffer = ""
        first_chunk_sent = False

        _t0 = time.monotonic()
        response = await asyncio.wait_for(litellm.acompletion(**kwargs), timeout=timeout)
        self.last_connect_ms = (time.monotonic() - _t0) * 1000.0
        async for chunk in response:
            # Captured before the empty-content skip: the first chunk is often
            # role-only, and it is the one that names the model the gateway chose.
            if getattr(chunk, "model", ""):
                self.last_served_model = chunk.model
            delta = chunk.choices[0].delta.content or ""
            if not delta:
                if not full_response and (time.monotonic() - _t0) > timeout:
                    raise TimeoutError(f"{model} streamed no visible content within {timeout:.1f}s")
                continue

            full_response.append(delta)
            token_count += 1
            if on_token:
                on_token(delta)

            # 1. Speculative Action Detection within the first 25 tokens
            if not action_detected and token_count <= 25:
                speculative_buffer += delta
                match = _ACTION_TAG_RE.search(speculative_buffer)
                if match:
                    action_detected = True
                    action_type = match.group(1)
                    action_arg = match.group(2) or ""
                    log.info(f"⚡ Speculative intent detected: {action_type}({action_arg})")
                    if on_speculative_action:
                        on_speculative_action(action_type, action_arg)

            # 2. First-Chunk Fast Synthesis (sub-300ms budget)
            sentence_buffer += delta
            if not first_chunk_sent:
                buf_low = sentence_buffer.lstrip().lower()
                # Hold early TTS flush if the opening words look like a canned refusal
                # so we can reject and step to the next model without speaking it.
                maybe_refusal = buf_low.startswith(
                    ("i'm sorry", "i’m sorry", "i am sorry", "i cannot", "i can't", "i can’t")
                )
                if maybe_refusal and _REFUSAL_RE.search(sentence_buffer):
                    raise RuntimeError(f"{model} returned canned safety refusal")
                words = sentence_buffer.split()
                if not maybe_refusal and len(words) >= 3 and _EARLY_PUNCT_RE.search(sentence_buffer):
                    parts = _EARLY_PUNCT_RE.split(sentence_buffer, maxsplit=1)
                    first_chunk = parts[0] + parts[1]
                    sentence_buffer = parts[2] if len(parts) > 2 else ""
                    first_chunk_sent = True
                    if on_sentence_chunk:
                        on_sentence_chunk(first_chunk.strip())
            else:
                if re.search(r"[.!?\n]", sentence_buffer):
                    parts = re.split(r"([.!?\n])", sentence_buffer, maxsplit=1)
                    chunk_text = parts[0] + parts[1]
                    sentence_buffer = parts[2] if len(parts) > 2 else ""
                    if on_sentence_chunk and chunk_text.strip():
                        on_sentence_chunk(chunk_text.strip())

        joined = "".join(full_response)
        if _REFUSAL_RE.match(joined):
            raise RuntimeError(f"{model} returned canned safety refusal")

        if sentence_buffer.strip() and on_sentence_chunk:
            on_sentence_chunk(sentence_buffer.strip())

        return re.sub(r"([.!?])([A-Z])", r"\1 \2", joined)

    async def stream_chat(
        self,
        messages: list[dict],
        on_token: Optional[Callable[[str], None]] = None,
        on_speculative_action: Optional[Callable[[str, str], None]] = None,
        on_sentence_chunk: Optional[Callable[[str], None]] = None,
        model_override: Optional[str] = None,
        max_tokens: int = 450,
        _tried: Optional[set[str]] = None,
    ) -> str:
        """
        Answer this turn. Cloud if it can, local if it must, nothing if it cannot.

        `on_speculative_action` and the other callbacks fire for whichever tier answers.
        """
        kwargs = dict(
            on_token=on_token,
            on_speculative_action=on_speculative_action,
            on_sentence_chunk=on_sentence_chunk,
            max_tokens=max_tokens,
        )

        # USE_LOCAL_BRAIN is an explicit operator override, not a degradation.
        if settings.use_local_brain:
            self.mode = LOCAL
            return await self._stream_attempt(
                self.local_model, messages, timeout=LOCAL_TIMEOUT_S,
                max_tokens=min(max_tokens, LOCAL_MAX_TOKENS), **kwargs
            )

        if model_override:
            return await self._stream_attempt(
                model_override, messages, timeout=CLOUD_TURN_BUDGET_S, **kwargs
            )

        # ── cloud, on one shared budget ──────────────────────────────────────
        cloud_error: Optional[Exception] = None
        if self.cloud_up():
            deadline = asyncio.get_running_loop().time() + CLOUD_TURN_BUDGET_S
            for cand in self._cloud_candidates(self.select_model(), has_images=False):
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining < CLOUD_MIN_ATTEMPT_S:
                    log.info("⏳ Cloud budget of %.1fs spent after %s; not starting another attempt.",
                             CLOUD_TURN_BUDGET_S, cand)
                    break
                try:
                    out = await self._stream_attempt(
                        cand, messages, timeout=min(remaining + 1.0, CLOUD_TURN_BUDGET_S), **kwargs
                    )
                    if not out.strip() or _REFUSAL_RE.match(out):
                        # groq's gpt-oss sometimes spends its whole budget on
                        # reasoning tokens and streams no content at all, or
                        # emits a bare safety refusal. Step to the next model.
                        cloud_error = RuntimeError(f"{cand} streamed no usable content")
                        log.warning("⚠️  %s returned empty/refusal content; trying the next model.", cand)
                        continue
                    if self.mode != CLOUD:
                        self._restore_cloud()
                        # The local model was borrowed, not kept. Its ~5 GB goes
                        # back the moment the cloud can carry the load again.
                        asyncio.create_task(self.evict_local())
                    return out
                except Exception as exc:
                    exc_str = str(exc).lower()
                    # OmniRoute validates that every response contains either text
                    # or tool calls. When the upstream model (e.g. gpt-oss-120b on
                    # Groq) returns a blank body — usually a silent content-filter
                    # refusal — OmniRoute raises this specific message. Treat it
                    # exactly like an empty stream: log, step to the next model,
                    # do NOT propagate the raw gateway error to the user.
                    if ("model output" in exc_str and "empty" in exc_str) or "canned safety refusal" in exc_str:
                        cloud_error = RuntimeError(f"{cand} returned empty/refusal output")
                        log.warning("⚠️  %s empty/refusal output; stepping to next model.", cand)
                        self._record_failure(cand, cloud_error)
                        continue
                    cloud_error = exc
                    self._record_failure(cand, exc)


        # ── local, loaded because it was needed, not because it was booted ───
        self._trip_cloud(str(cloud_error) if cloud_error else "no cloud candidate available")
        usable, why = await self.local_usable()
        if not usable:
            self.mode = OFFLINE
            raise LocalUnavailable(why)

        self.mode = LOCAL
        if why == "load":
            log.info("🧠 Falling back to local brain %s (%.1f GB; loading now).",
                     self.local_model, 5.0)
        try:
            return await self._stream_attempt(
                self.local_model, messages, timeout=LOCAL_TIMEOUT_S,
                max_tokens=min(max_tokens, LOCAL_MAX_TOKENS),
                on_token=on_token,
                on_speculative_action=on_speculative_action,
                on_sentence_chunk=on_sentence_chunk,
            )
        except Exception as exc:
            self.mode = OFFLINE
            raise LocalUnavailable(f"local brain failed: {exc}") from exc

    def snapshot(self) -> dict:
        """What /api/status should be able to say without probing anything."""
        free = self._available_gb()
        return {
            "mode": self.mode,
            "primary_model": self.select_model(),
            "local_model": self.local_model,
            "cloud_up": self.cloud_up(),
            "cloud_cooldown_s": max(0.0, self._cloud_down_until - time.monotonic()),
            "cooled_models": sorted(m for m in self._cooldown_until if not self._is_available(m)),
            "available_gb": round(free, 2),
            "model_used": self.last_model_used,
            "model_served": self.last_served_model,
            "cloud_chain": self.cloud_chain,
            "connect_ms": round(self.last_connect_ms, 1),
            "reason": self.last_reason,
        }
