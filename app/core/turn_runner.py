"""
One spoken turn: fast command, model reply, then a short action loop.

`handle_text` keeps the socket, the glow, and the microphone queue. This module
decides what the sentence asked for and what actually ran. Follow-up rounds
exist so a second action can see the first result. The local model does not
get those rounds — it has been measured inventing results it never fetched.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Optional

from app.core.hybrid_brain import CloudUnavailable, HybridBrain, LocalUnavailable
from decision_router import decision_router
from laya_router import apply_domain_phonetics
from fixo_actions import (
    Context as ActionContext,
    asks_for_capability,
    asks_for_purchase,
    capability_catalogue,
    extract_tags,
    fast_intent as system_fast_intent,
    run as run_action,
    sentence_has_two_jobs,
    strip_tags as strip_system_tags,
    wants_work_followup,
)
from gev_bridge import (
    fast_intent as globe_fast_intent,
    is_gev_action,
    state_context as globe_state_context,
    full_prompt_block as globe_prompt_block,
    strip_gev_tags,
    strip_tags as strip_globe_tags,
)

log = logging.getLogger("fixo.turn")


def _step_status(text: str, ask: str) -> str:
    """A slot question is unfinished. A handler that reports failure stays failed."""
    if ask in {"slot", "confirm"}:
        return "pending"
    low = (text or "").lower()
    if any(phrase in low for phrase in ("did not work", "not wired", "failed", "could not")):
        return "failed"
    return "done"

MAX_FOLLOWUPS = 3
TURN_WALL_S = 20.0

FOLLOWUP_SYSTEM = (
    "You are continuing one FixO turn. Either reply with exactly DONE "
    "or with one or more [ACTION:NAME] arguments lines for a step the user still asked for. "
    "Do not repeat an action that already succeeded. Do not invent results. "
    "Max 1 sentence of speech, and only if you are done."
)

SpeakFn = Callable[[str], Awaitable[None]]
StatusFn = Callable[[str], Awaitable[None]]
GlowFn = Callable[[bool], Awaitable[None]]
ChatFn = Callable[[str], Awaitable[None]]
CardFn = Callable[[str], Awaitable[None]]
SynthFn = Callable[[str], Awaitable[tuple[str, bytes]]]
PlayFn = Callable[[list], Awaitable[None]]
CancelFn = Callable[[list], Awaitable[None]]
ScheduleFn = Callable[[str], object]
GevFastFn = Callable[[str, str], Awaitable[tuple[bool, str]]]
GevTagsFn = Callable[[str], Awaitable[list]]


@dataclass
class TurnIO:
    """Transport the runner needs. The socket stays in the daemon."""

    speak: SpeakFn
    send_chat: ChatFn
    send_card: CardFn
    set_status: StatusFn
    set_glow: GlowFn
    schedule_sentence: ScheduleFn
    play_sentences: PlayFn
    cancel_sentences: CancelFn
    dispatch_gev: GevFastFn
    run_gev_tags: GevTagsFn


@dataclass
class TurnResult:
    spoken: list[str] = field(default_factory=list)
    tier: str = "cloud"
    actions: list[str] = field(default_factory=list)
    outcome: str = "answered"
    reply: str = ""
    goal_id: Optional[int] = None
    ttft_ms: float = 0.0
    rounds: int = 0
    detail: str = ""
    model: str = ""
    steps: list[dict] = field(default_factory=list)


class TurnRunner:
    """Decide and execute one utterance."""

    async def run(
        self,
        *,
        raw_utterance: str,
        user_text: str,
        history: list[dict],
        brain,
        io: TurnIO,
        t0: float,
    ) -> TurnResult:
        # The ear repairs "Rain, the traffic overhead" before it arrives. A typed
        # transcript takes the same repair, so the globe phrase is not weather.
        try:
            repaired = apply_domain_phonetics(user_text)
            if repaired:
                user_text = repaired
        except Exception as exc:
            log.warning("Phonetic repair skipped: %s", exc)

        # A bare "yes" with nothing waiting falls through and is ordinary chat.
        resumed = await self._resume(user_text, brain, io, t0)
        if resumed is not None:
            return self._remember(user_text, resumed)

        compound = sentence_has_two_jobs(user_text) or asks_for_purchase(user_text)
        if not compound:
            globe = globe_fast_intent(user_text)
            if globe:
                return self._remember(user_text, await self._globe_fast(raw_utterance, globe, io, t0))
            if isinstance(brain, HybridBrain):
                try:
                    hit = system_fast_intent(user_text, regex_only=True)
                except TypeError:
                    hit = system_fast_intent(user_text)
                if hit:
                    return self._remember(
                        user_text,
                        await self._system_fast(raw_utterance, user_text, hit, brain, io, t0),
                    )
            if self._should_continue_work(user_text):
                return self._remember(
                    user_text,
                    await self._system_fast(
                        raw_utterance,
                        user_text,
                        {"action": "prompt_project", "target": user_text},
                        brain,
                        io,
                        t0,
                    ),
                )
            if isinstance(brain, HybridBrain):
                routed_hit = await decision_router.classify_intent(user_text)
                if routed_hit:
                    if is_gev_action(routed_hit["action"]):
                        return self._remember(
                            user_text,
                            await self._globe_fast(raw_utterance, routed_hit, io, t0),
                        )
                    return self._remember(
                        user_text,
                        await self._system_fast(
                            raw_utterance, user_text, routed_hit, brain, io, t0,
                        ),
                    )

        return self._remember(
            user_text,
            await self._model_turn(raw_utterance, user_text, history, brain, io, t0),
        )

    def _should_continue_work(self, user_text: str) -> bool:
        """An active coding session hears the next build request. Casual chat does not go there."""
        if not wants_work_followup(user_text):
            return False
        try:
            from work_mode import get_voice_session, is_casual_question
            if is_casual_question(user_text):
                return False
            return bool(get_voice_session().active)
        except Exception as exc:
            log.warning("Work follow-up skipped: %s", exc)
            return False

    def _remember(self, user_text: str, result: TurnResult) -> TurnResult:
        """Rule memory only. The model extractor stays uncalled."""
        try:
            import memory as _mem
            if hasattr(_mem, "record_turn_outcome"):
                _mem.record_turn_outcome(
                    user_text,
                    result.steps,
                    outcome=result.outcome,
                )
        except Exception as exc:
            log.warning("Turn memory skipped: %s", exc)
        return result

    async def _resume(self, user_text: str, brain, io: TurnIO, t0: float) -> Optional[TurnResult]:
        """Run one saved step when the utterance is a short answer to an open goal."""
        try:
            from app.core import goals
            decision = goals.resume_utterance(user_text)
        except Exception as exc:
            log.warning("Goal resume skipped: %s", exc)
            return None
        if not decision:
            return None

        if decision.get("kind") == "abandon":
            line = decision.get("speak") or "Leaving that, sir."
            await io.speak(line)
            return TurnResult(
                spoken=[line],
                tier="goal",
                actions=[],
                outcome="answered",
                reply=line,
                goal_id=decision.get("goal_id"),
                detail="rounds=0",
            )

        await io.set_glow(True)
        await io.set_status("thinking")
        steps: list[dict] = []
        spoken, actions = await self._execute_system(
            [{"action": decision.get("action") or "", "target": decision.get("target") or ""}],
            user_text, brain, io, seen=set(), steps=steps,
        )
        try:
            from app.core import goals
            goals.note_resume(decision, steps[0] if steps else None)
        except Exception as exc:
            log.warning("Goal resume note skipped: %s", exc)
        reply = " ".join(s for s in spoken if s).strip()
        return TurnResult(
            spoken=spoken,
            tier="goal",
            actions=actions,
            outcome="executed_ok" if reply else "failed",
            reply=reply,
            goal_id=decision.get("goal_id"),
            detail="rounds=0",
            steps=steps,
        )

    async def _globe_fast(self, raw: str, hit: dict, io: TurnIO, t0: float) -> TurnResult:
        ok, line = await io.dispatch_gev(hit["action"], hit.get("target", ""))
        if not ok:
            log.warning("GEV command rejected: %s", line)
        if line:
            await io.speak(line)
        return TurnResult(
            spoken=[line] if line else [],
            tier="gev",
            actions=[hit["action"]],
            outcome="executed_ok" if ok else "refused",
            reply=line or "",
            detail=f"rounds=0 elapsed_ms={(time.monotonic() - t0) * 1000.0:.0f}",
            steps=[{
                "action": hit["action"],
                "target": hit.get("target") or "",
                "status": "done" if ok else "failed",
                "result": line or "",
                "ask": "",
            }],
        )

    async def _system_fast(
        self, raw: str, user_text: str, hit: dict, brain, io: TurnIO, t0: float,
    ) -> TurnResult:
        log.info("Tier-0 system intent: %s(%s)", hit["action"], hit.get("target", ""))
        await io.set_glow(True)
        await io.set_status("thinking")
        steps: list[dict] = []
        spoken, actions = await self._execute_system([hit], user_text, brain, io, seen=set(), steps=steps)
        reply = " ".join(spoken)
        return TurnResult(
            spoken=spoken,
            tier="fast_intent",
            actions=actions,
            outcome="executed_ok" if reply else "no_action",
            reply=reply,
            goal_id=self._settle(user_text, steps),
            detail="rounds=0",
            steps=steps,
        )

    async def _model_turn(
        self,
        raw: str,
        user_text: str,
        history: list[dict],
        brain,
        io: TurnIO,
        t0: float,
    ) -> TurnResult:
        await io.set_glow(True)
        await io.set_status("thinking")

        mem_ctx = ""
        try:
            import memory as _mem
            if hasattr(_mem, "build_memory_context"):
                mem_ctx = _mem.build_memory_context(user_text) or ""
        except Exception as exc:
            log.warning("Memory context unavailable: %s", exc)

        goal_line = ""
        try:
            from app.core.goals import prompt_line
            goal_line = prompt_line()
        except Exception as exc:
            log.warning("Goal prompt skipped: %s", exc)

        is_greeting = bool(re.search(
            r"\b(?:yo|hi|hello|hey|good\s+(?:morning|afternoon|evening)|bye|goodbye|shut\s*up|thanks|thank\s*you)\b",
            user_text,
            re.IGNORECASE,
        ))
        is_help_inquiry = bool(re.search(
            r"\b(?:what\s+can\s+you\s+(?:do|help(?:\s+me)?(?:\s+(?:with|now))?)|how\s+can\s+you\s+help|what\s+are\s+your\s+capabilities|"
            r"who\s+are\s+you|what\s+are\s+you|how\s+are\s+you|help\s+me|can\s+you\s+help\s+me|what\s+do\s+you\s+do)\b",
            user_text,
            re.IGNORECASE,
        ))
        is_pure_chat = bool(re.match(
            r"^\s*(?:yo|hi|hello|hey|good\s+(?:morning|afternoon|evening)|bye|goodbye|shut\s*up|thanks|thank\s*you|ok|okay|yes|no)[\s,.:;!?-]*$",
            user_text,
            re.IGNORECASE,
        ))
        is_chitchat = is_pure_chat or (is_greeting and len(user_text.split()) <= 4) or is_help_inquiry

        is_local_mode = getattr(brain, "mode", "") == "local"
        if is_local_mode and (is_chitchat or not asks_for_capability(user_text)):
            system_content = (
                "You are FixO, a British butler and macOS developer assistant. "
                "Always respond in English, addressing the user as sir. "
                "Economy of language, max 1-2 sentences. "
                "Do NOT emit any action tags for casual greetings, help inquiries, or conversation."
            )
        else:
            system_content = (
                "You are FixO, a British butler and macOS developer assistant. "
                "Always respond in English, addressing the user as sir. "
                "Economy of language, max 1-2 sentences.\n\n"
                "CRITICAL: Do NOT emit any action tags ([ACTION:...]) for greetings, acknowledgments, "
                "or casual conversation. Only emit action tags when the user explicitly requests an operation or task.\n\n"
                + (f"{mem_ctx}\n\n" if mem_ctx else "")
                + capability_catalogue()
                + "\n\n"
                + globe_prompt_block()
                + ("\n\n" + globe_state_context() if globe_state_context() else "")
                + (f"\n\n{goal_line}" if goal_line else "")
            )
        # Measured on llama3.1:8b: decorated tags and invented calendar contents.
        if getattr(brain, "mode", "") == "local":
            system_content += (
                "\n\nSTRICT: write each action exactly as [ACTION:NAME] on its own "
                "line. Never state what you found or what you did — you do not know; "
                "the system reports results after your action runs."
            )
        messages = (
            [{"role": "system", "content": system_content}]
            + list(history[-8:])
            + [{"role": "user", "content": user_text}]
        )

        sentence_tasks: list = []
        ttft_ms = 0.0

        def _note_first_token(_delta: str) -> None:
            nonlocal ttft_ms
            if not ttft_ms:
                ttft_ms = (time.monotonic() - t0) * 1000.0

        try:
            response_text = await brain.stream_chat(
                messages=messages,
                on_token=_note_first_token,
                on_speculative_action=None,
                on_sentence_chunk=lambda s: sentence_tasks.append(io.schedule_sentence(s)),
            )
        except (LocalUnavailable, CloudUnavailable) as exc:
            tier_name = "local" if isinstance(exc, LocalUnavailable) else "cloud"
            log.warning("Brain unavailable (%s): %s", tier_name, exc)
            line = "My brain is not reachable at the moment, sir."
            await io.speak(line)
            return TurnResult(
                spoken=[line], tier="none", outcome="failed", reply=line,
                model=tier_name, ttft_ms=ttft_ms, detail=str(exc)[:400],
            )
        except Exception as exc:
            log.warning("Brain errored: %s", exc, exc_info=True)
            line = "My brain is not reachable at the moment, sir."
            await io.speak(line)
            return TurnResult(
                spoken=[line], tier="none", outcome="failed", reply=line,
                detail=f"{type(exc).__name__}: {exc}"[:400],
            )

        tier = getattr(brain, "mode", "") or "cloud"
        response_text = response_text or ""

        # On local tier turns, aggressively strip hallucinated GEV action tags unless user explicitly mentioned globe or panel
        user_mentions_globe = bool(re.search(
            r"\b(?:globe|earth|world|orbit|panel|hud|map|satellite|fly\s+to|zoom\s+to|space)\b",
            user_text,
            re.IGNORECASE,
        ))
        if tier == "local" and not user_mentions_globe:
            response_text = strip_gev_tags(response_text)

        stray = [t for t in extract_tags(response_text) if not is_gev_action(t["action"])]
        if stray and not asks_for_capability(user_text):
            log.warning(
                "Model requested %s for a request that asked for nothing; ignored.",
                ",".join(t["action"] for t in stray),
            )
            response_text = strip_system_tags(response_text)

        has_sys = any(
            not is_gev_action(t["action"]) and t["action"] not in ("sleep", "wake")
            for t in extract_tags(response_text)
        )
        clean_reply = "" if has_sys else strip_globe_tags(strip_system_tags(response_text))
        invented = tier == "local" and not has_sys and asks_for_capability(user_text)
        if invented:
            log.warning("Local answer reported a result without an action; refusing it.")
            clean_reply = (
                "The cloud is out, sir, and I cannot read that locally without inventing it."
            )

        spoken: list[str] = []
        if not has_sys and not invented:
            await io.play_sentences(sentence_tasks)
            if clean_reply:
                log.info("FixO: %s", clean_reply)
                await io.send_chat(clean_reply)
                spoken.append(clean_reply)
        else:
            await io.cancel_sentences(sentence_tasks)

        seen: set[tuple[str, str]] = set()
        actions: list[str] = []
        steps: list[dict] = []

        gev_outcomes = await io.run_gev_tags(response_text)
        for action, ok, line in gev_outcomes or []:
            actions.append(action)
            seen.add((action, ""))
            if ok and line:
                spoken.append(line)
            steps.append({
                "action": action,
                "target": "",
                "status": "done" if ok else "failed",
                "result": line or "",
                "ask": "",
            })
        if gev_outcomes and not clean_reply and not has_sys:
            ok_lines = [line for _, ok, line in gev_outcomes if ok and line]
            if ok_lines:
                clean_reply = ok_lines[-1]
                await io.speak(clean_reply)
                spoken.append(clean_reply)

        step_context: dict[str, str] = {}
        sys_spoken, sys_actions = await self._execute_system(
            [t for t in extract_tags(response_text) if not is_gev_action(t["action"])],
            user_text, brain, io, seen, steps, step_context,
        )
        spoken.extend(sys_spoken)
        actions.extend(sys_actions)

        rounds = 0
        if (
            not invented
            and tier != "local"
            and (sys_actions or any(ok for _, ok, _ in (gev_outcomes or [])))
            and hasattr(brain, "generate")
        ):
            rounds = await self._followups(
                user_text, brain, io, t0, seen, spoken, actions, steps, step_context,
            )

        if invented:
            await io.speak(clean_reply)
            spoken = [clean_reply]

        reply = " ".join(s for s in spoken if s).strip()
        gev_ok = any(ok for _, ok, _ in (gev_outcomes or []))
        if invented:
            outcome = "refused"
        elif sys_spoken or gev_ok:
            outcome = "executed_ok"
        elif not reply:
            outcome = "no_action"
        else:
            outcome = "answered"

        detail = self._detail(brain, rounds)
        return TurnResult(
            spoken=spoken,
            tier=tier or "cloud",
            actions=actions,
            outcome=outcome,
            reply=reply or clean_reply,
            goal_id=None if invented else self._settle(user_text, steps),
            ttft_ms=ttft_ms,
            rounds=rounds,
            detail=detail,
            model=getattr(brain, "last_model_used", "") or "",
            steps=[] if invented else steps,
        )

    async def _followups(
        self,
        user_text: str,
        brain,
        io: TurnIO,
        t0: float,
        seen: set[tuple[str, str]],
        spoken: list[str],
        actions: list[str],
        steps: list[dict],
        step_context: Optional[dict] = None,
    ) -> int:
        """Cloud-only. Each round sees the results so far and may ask for one more step."""
        rounds = 0
        held = step_context if step_context is not None else {}
        while rounds < MAX_FOLLOWUPS and (time.monotonic() - t0) < TURN_WALL_S:
            lines = [line for line in spoken if line]
            seen_text = "\n".join(lines)
            for key, value in held.items():
                stamped = f"[{key}] {value}".strip()
                if value and stamped not in seen_text and value not in seen_text:
                    lines.append(stamped)
            evidence = "\n".join(lines) or "(no spoken result)"
            try:
                resp = await brain.generate(
                    [{
                        "role": "user",
                        "content": (
                            f"User asked: {user_text}\n\nResults so far:\n{evidence}"
                        ),
                    }],
                    system=FOLLOWUP_SYSTEM,
                    max_tokens=120,
                    timeout=6.0,
                )
                text = (resp.choices[0].message.content or "").strip()
            except Exception as exc:
                log.warning("Follow-up stopped: %s", exc)
                break
            rounds += 1
            bare = text.strip().strip(".!").upper()
            if not text or bare == "DONE":
                break
            tags = [
                t for t in extract_tags(text)
                if t["action"] not in ("sleep", "wake")
            ]
            globe_tags = []
            sys_tags = []
            for tag in tags:
                key = (tag["action"], (tag.get("target") or "").lower())
                if key in seen:
                    log.info("Dropping repeated action %s", key)
                    continue
                if is_gev_action(tag["action"]):
                    seen.add(key)
                    globe_tags.append(tag)
                else:
                    # _execute_system records the key. Adding it here would skip the run.
                    sys_tags.append(tag)
            if not globe_tags and not sys_tags:
                break
            if globe_tags:
                blob = " ".join(
                    f"[ACTION:{t['action'].upper()}] {t.get('target', '')}".rstrip()
                    for t in globe_tags
                )
                outcomes = await io.run_gev_tags(blob)
                for action, ok, line in outcomes or []:
                    actions.append(action)
                    if ok and line:
                        spoken.append(line)
                    steps.append({
                        "action": action,
                        "target": "",
                        "status": "done" if ok else "failed",
                        "result": line or "",
                        "ask": "",
                    })
            more_spoken, more_actions = await self._execute_system(
                sys_tags, user_text, brain, io, seen, steps, held,
            )
            spoken.extend(more_spoken)
            actions.extend(more_actions)
        return rounds

    async def _execute_system(
        self,
        tags: list[dict],
        user_text: str,
        brain,
        io: TurnIO,
        seen: set[tuple[str, str]],
        steps: Optional[list[dict]] = None,
        step_context: Optional[dict] = None,
    ) -> tuple[list[str], list[str]]:
        spoken: list[str] = []
        actions: list[str] = []
        if steps is None:
            steps = []
        held = step_context if step_context is not None else {}
        ctx = ActionContext(brain=brain, user_text=user_text, step_context=held)
        queue = list(tags)
        index = 0
        while index < len(queue):
            tag = queue[index]
            index += 1
            if tag["action"] in ("sleep", "wake"):
                continue
            key = (tag["action"], (tag.get("target") or "").lower())
            if key in seen:
                continue
            seen.add(key)
            result = await run_action(tag, ctx)
            text = await self._speak_result(result, io)
            actions.append(tag["action"])
            if text:
                spoken.append(text)
                held[tag["action"]] = text
            ask = getattr(result, "ask", "") or ""
            steps.append({
                "action": tag["action"],
                "target": tag.get("target") or "",
                "status": _step_status(text, ask),
                "result": text,
                "ask": ask,
                "confirm_action": getattr(result, "confirm_action", "") or "",
                "confirm_target": getattr(result, "confirm_target", "") or "",
            })
            plan = list(getattr(result, "plan", None) or [])
            if plan:
                injected = []
                for item in plan[:5]:
                    name = str(item.get("action") or "").strip().lower()
                    if name:
                        injected.append({
                            "action": name,
                            "target": str(item.get("target") or ""),
                        })
                queue[index:index] = injected
        return spoken, actions

    def _settle(self, utterance: str, steps: list[dict]) -> Optional[int]:
        try:
            from app.core.goals import record_turn
            return record_turn(utterance, steps)
        except Exception as exc:
            log.warning("Goal record skipped: %s", exc)
            return None

    async def _speak_result(self, result, io: TurnIO) -> str:
        parts: list[str] = []
        if getattr(result, "text", ""):
            await io.speak(result.text)
            parts.append(result.text)
        if getattr(result, "card", ""):
            await io.send_card(result.card)
        deferred = getattr(result, "deferred", None)
        if deferred is not None:
            try:
                report = await deferred()
            except Exception as exc:
                log.warning("Lookup failed: %s", exc)
                report = f"That lookup failed, sir: {exc}"
            if report:
                await io.speak(report)
                parts.append(report)
        return " ".join(parts)

    def _detail(self, brain, rounds: int) -> str:
        parts = [f"connect_ms={getattr(brain, 'last_connect_ms', 0.0):.0f}", f"rounds={rounds}"]
        served = getattr(brain, "last_served_model", "") or ""
        if served:
            parts.append(f"served={served}")
        reason = getattr(brain, "last_reason", "") or ""
        if reason:
            parts.append(f"reason={reason[:160]}")
        return " ".join(parts)
