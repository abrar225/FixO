"""
FixO Unified Decision Router: Cloud Jev System One with Local Laya-MLX Failover.

Multi-tier decision router:
1. Primary: TypeSafe AI Jev System One (`jev-latest` on Experiential Labs)
   Cloud-accelerated typed decision layer (~500-1500 ms) executing zero-token tool
   routing for both macOS system actions and GEV 3D globe actions.
2. Fallback: Local Laya-MLX (ModernBERT-large running on Apple Silicon Metal GPU at ~13 ms)
   Instantly takes over when Jev encounters HTTP 401/402/403, 2 consecutive timeouts,
   or network outages.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import Any, Optional

from app.core.config import settings
from jev_client import jev_client, normalize_answers, normalize_questions
from laya_router import apply_domain_phonetics, laya_engine

log = logging.getLogger("fixo.router")

_PURE_CHITCHAT_RE = re.compile(
    r"^\s*(?:yo|hi|hello|hey|hey\s+fixo|good\s+(?:morning|afternoon|evening)|bye|goodbye|shut\s*up|thanks|thank\s+you|ok|okay|yes|no)[\s,.:;!?-]*$",
    re.IGNORECASE,
)

_TRIGGER_WORDS = (
    "calendar", "schedule", "scheduled", "meeting", "meetings", "appointment", "appointments", "event", "events",
    "agenda", "docket", "planned", "commitments", "sync", "syncs", "call", "calls",
    "delete", "remove", "cancel", "unschedule", "clear", "dismiss", "drop",
    "screen", "display", "monitor", "looking at", "what is this on", "guide me", "point to", "cursor", "window", "desktop", "ui", "click",
    "weather", "temperature", "forecast", "outside", "rain", "raining", "snow", "snowing", "sunny", "cloudy", "cold", "freezing", "hot", "warm", "humid", "degrees", "chilly",
    "mail", "email", "emails", "inbox", "message", "messages", "letter", "letters", "unread",
    "task", "tasks", "todo", "to-do", "to do", "reminder", "reminders", "checklist",
    "html", "webpage", "web page", "interactive page", "create file", "make file", "document", "file", "files", "dashboard",
    "terminal", "bash", "shell", "command line", "script", "run command",
    "globe", "map", "satellite", "satellites", "flight", "flights", "aircraft", "plane", "planes",
    "vessel", "vessels", "ship", "ships", "overhead", "airspace", "cctv", "cameras", "iss", "space station",
    "orbit", "orbiting", "fly to", "navigate to", "zoom in", "earth", "tactical display", "core view", "arc reactor",
    "submarine cables", "datacenters",
)

_DELETE_WORDS = {"delete", "remove", "cancel", "unschedule", "clear", "drop", "dismiss"}


class DecisionRouter:
    """
    Unified decision facade routing requests to cloud Jev System One with zero-latency
    failover to on-device Laya-MLX.
    """

    def __init__(self) -> None:
        self.jev = jev_client
        self.laya = laya_engine

    async def predict_decision(
        self,
        state: dict[str, Any] | str,
        questions: dict[str, Any],
        timeout: Optional[float] = None,
    ) -> tuple[Optional[dict[str, Any]], str]:
        """
        Execute typed decision: Jev System One first, failing over to local Laya-MLX.
        Returns `(decision_dict, engine_name)` where engine_name is "jev", "laya", or "none".
        Normalizes questions and answers symmetrically so Laya handles score and bounded types.
        """
        norm_questions, q_meta = normalize_questions(questions)
        if not norm_questions:
            return None, "none"
        state_dict = {"utterance": ""} if state is None else ({"utterance": state} if isinstance(state, str) else state)

        # Tier 0.5A: Jev System One (Cloud)
        # Note: Do not call circuit_breaker.can_attempt() here — jev.predict() calls it once
        # to correctly advance HALF_OPEN probe trials without duplicate consumption.
        if self.jev.enabled and self.jev.api_key and not self.jev.circuit_breaker.is_open:
            t0 = time.monotonic()
            jev_res = await self.jev.predict(
                state_dict, norm_questions, timeout=timeout or settings.jev_timeout_s,
            )
            if jev_res and "answers" in jev_res:
                elapsed_ms = (time.monotonic() - t0) * 1000.0
                log.info("⚡ Decision routed by Jev System One in %.1fms", elapsed_ms)
                return jev_res, "jev"

        # Tier 0.5B: Local Laya-MLX Fallback (~13 ms on Metal GPU)
        t0 = time.monotonic()
        try:
            laya_raw = await asyncio.to_thread(self.laya.predict_sync, state_dict, norm_questions)
            if laya_raw and "answers" in laya_raw:
                elapsed_ms = (time.monotonic() - t0) * 1000.0
                norm_answers = normalize_answers(laya_raw["answers"], q_meta)
                laya_res = {**laya_raw, "answers": norm_answers}
                log.info("🛡️ Decision routed by local Laya-MLX fallback in %.1fms", elapsed_ms)
                return laya_res, "laya"
        except Exception as exc:
            log.debug("Laya-MLX fallback error: %s", exc)

        return None, "none"

    def predict_decision_sync(
        self,
        state: dict[str, Any] | str,
        questions: dict[str, Any],
        timeout: Optional[float] = None,
    ) -> tuple[Optional[dict[str, Any]], str]:
        """Synchronous wrapper for predict_decision."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(
                    lambda: asyncio.run(self.predict_decision(state, questions, timeout)),
                ).result()
        return asyncio.run(self.predict_decision(state, questions, timeout))

    def _resolve_gev_action(self, text: str) -> dict[str, str]:
        """
        Map a natural-language globe utterance to a valid GEV action contract call.
        """
        try:
            from gev_bridge import fast_intent as globe_fast_intent
            hit = globe_fast_intent(text)
            if hit:
                return hit
        except Exception as exc:
            log.debug("GEV fast_intent check: %s", exc)

        t_low = text.lower()
        # Viewport presentation
        if any(w in t_low for w in ("close globe", "hide globe", "exit globe", "core view", "back to core")):
            return {"action": "gev_view", "target": "core"}
        if any(w in t_low for w in ("open globe", "show globe", "view globe", "god's eye", "gods eye", "enter globe")):
            return {"action": "gev_view", "target": "globe"}

        # Overlays & Tracking
        if any(w in t_low for w in ("flight", "flights", "aircraft", "plane", "planes", "airspace", "traffic")):
            return {"action": "frame_overhead", "target": "target=flights"}
        if any(w in t_low for w in ("satellite", "satellites", "orbit", "space station", "iss")):
            if "iss" in t_low or "space station" in t_low:
                return {"action": "gev_track", "target": "ISS ||| satellite"}
            return {"action": "frame_overhead", "target": "target=satellites"}
        if any(w in t_low for w in ("ship", "ships", "vessel", "vessels", "maritime")):
            return {"action": "frame_overhead", "target": "target=vessels"}

        # Fly to location
        m_loc = re.search(
            r"\b(?:fly\s+to|navigate\s+to|go\s+to|zoom\s+in\s+on|show)\s+([a-zA-Z\s]{2,30})(?:\s+on\s+the\s+globe|\s+on\s+the\s+map|$)",
            text,
            re.IGNORECASE,
        )
        if m_loc:
            place = m_loc.group(1).strip()
            if place.lower() not in ("globe", "map", "core"):
                return {"action": "fly_to_location", "target": f"query={place}"}

        return {"action": "gev_view", "target": "globe"}

    def _build_action_from_choice(self, choice: str, text: str) -> Optional[dict[str, str]]:
        """Formulate the concrete action dictionary from classified intent."""
        if choice == "check_calendar":
            return {"action": "check_calendar", "target": ""}
        if choice == "check_mail":
            return {"action": "check_mail", "target": ""}
        if choice == "check_tasks":
            return {"action": "check_tasks", "target": ""}
        if choice == "describe_screen":
            return {"action": "describe_screen", "target": text}
        if choice == "screen_guide":
            return {"action": "screen_guide", "target": text}
        if choice == "screen_point":
            return {"action": "screen_point", "target": text}
        if choice == "create_file":
            return {"action": "create_file", "target": text}
        if choice == "terminal":
            return {"action": "open_terminal", "target": text}
        if choice == "schedule":
            return {"action": "schedule", "target": text}
        if choice == "delete_event":
            return {"action": "delete_event", "target": text}
        if choice == "delete_file":
            return {"action": "delete_file", "target": text}
        if choice == "weather":
            m = re.search(r"\b(?:in|for|at)\s+([a-zA-Z\s]{2,30})$", text.rstrip(".!?"))
            loc = m.group(1).strip() if m else ""
            return {"action": "weather", "target": loc}
        if choice == "gev_globe":
            return self._resolve_gev_action(text)

        return None

    async def classify_intent(self, user_text: str) -> Optional[dict[str, str]]:
        """
        Asynchronously classify natural-language intent using Jev System One
        with Laya-MLX local fallback.
        """
        text = (user_text or "").strip()
        if not text or len(text.split()) < 2:
            return None

        # Apply phonetic normalization rules before intent classification
        try:
            repaired = apply_domain_phonetics(text)
            if repaired:
                text = repaired
        except Exception:
            pass

        # Short greetings and basic politeness fall through to conversational brain immediately
        if _PURE_CHITCHAT_RE.match(text):
            return None

        t_low = text.lower()
        if not any(w in t_low for w in _TRIGGER_WORDS):
            return None

        questions = {
            "intent": {
                "type": "choice",
                "instructions": "What is the user asking the assistant to do in `utterance`?",
                "criteria": {
                    "check_calendar": "view, list, or check calendar schedule, agenda, docket, upcoming appointments, or events",
                    "schedule": "create, book, schedule, or add a new meeting or event onto the calendar",
                    "delete_event": "delete, remove, cancel, clear, or unschedule an existing or scheduled meeting or calendar event",
                    "delete_file": "delete, remove, trash, or unlink a file, document, or HTML page on Desktop or project directory",
                    "describe_screen": "look at, read, or describe what is currently visible on the computer screen, monitor, window, or desktop",
                    "screen_guide": "guide user step-by-step on how to do something on their screen",
                    "screen_point": "find or point to a button or element on the screen",
                    "weather": "check the current weather, temperature, rain, snow, or forecast",
                    "check_mail": "check or read unread emails or messages in the inbox",
                    "check_tasks": "list or check open to-do tasks or reminders",
                    "create_file": "create or generate an HTML page, interactive visualization, or file on Desktop",
                    "terminal": "run a shell command, script, bash, or terminal operation",
                    "gev_globe": "fly to or view a city or country, interact with 3D globe, map, satellite tracking, flight radar, or geospatial overlays",
                    "chat": "casual conversation, general knowledge question, greeting, or none of the above",
                },
            },
        }

        res, engine_name = await self.predict_decision({"utterance": text}, questions)
        if not res or "answers" not in res:
            return None

        intent_ans = res["answers"].get("intent", {})
        choice = intent_ans.get("choice", "chat")
        probs = intent_ans.get("probabilities", {})
        p_choice = float(probs.get(choice, intent_ans.get("confidence", 0.0)))

        # Polarity safeguards: file deletion vs calendar deletion vs schedule
        is_file_request = any(w in t_low for w in ("file", "html", "doc", "document", "dashboard", ".py", ".txt", ".json", ".md"))
        if is_file_request and any(w in t_low.split() for w in _DELETE_WORDS):
            choice = "delete_file"
            p_choice = max(p_choice, 0.95)
        else:
            try:
                from calendar_access import is_delete_calendar_intent
                if is_delete_calendar_intent(text):
                    choice = "delete_event"
                    p_choice = max(p_choice, 0.95)
            except Exception:
                pass

            if choice == "schedule" and any(w in t_low.split() for w in _DELETE_WORDS):
                choice = "delete_event"
                p_choice = max(p_choice, 0.95)

            if choice == "check_tasks" and any(w in t_low for w in ("calendar", "appointment", "appointments", "meeting", "meetings")):
                choice = "check_calendar"
                p_choice = max(p_choice, 0.95)

        if choice == "chat" or p_choice < 0.78:
            return None

        action_dict = self._build_action_from_choice(choice, text)
        if action_dict:
            log.info(
                "⚡ Intent classified via %s: %s (action=%s, p=%.3f)",
                engine_name, choice, action_dict.get("action"), p_choice,
            )
            return action_dict

        return None

    def classify_intent_sync(self, user_text: str) -> Optional[dict[str, str]]:
        """Synchronous wrapper for classify_intent."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(lambda: asyncio.run(self.classify_intent(user_text))).result()
        return asyncio.run(self.classify_intent(user_text))

    async def resolve_ui_target(
        self,
        goal: str,
        candidates: list[dict],
        context: str = "",
    ) -> tuple[Optional[dict], float, str]:
        """
        Format candidates into a choice question over top <=64 candidates.
        Returns (matched_candidate, probability, engine_used).
        Supports Jev System One with seamless fallback to local Laya-MLX.
        """
        if not candidates:
            return None, 0.0, "none"

        capped = candidates[:64]
        criteria: dict[str, str] = {}
        for idx, cand in enumerate(capped):
            text = cand.get("text") or cand.get("label") or cand.get("selector") or cand.get("href_or_action") or f"candidate_{idx}"
            text_str = " ".join(str(text).split())[:100]
            detail = cand.get("selector") or (f"at ({cand['x']}, {cand['y']})" if "x" in cand and "y" in cand else "")
            if detail and str(detail) not in text_str:
                desc = f"{text_str} ({detail})"
            else:
                desc = text_str
            criteria[f"c_{idx}"] = desc or f"candidate_{idx}"

        if len(criteria) == 1:
            criteria["none"] = "none of the above"

        questions = {
            "target": {
                "type": "choice",
                "instructions": f"Which UI element or option best matches the user's intended target or goal: '{goal}'?",
                "criteria": criteria,
            }
        }
        state = {"goal": goal}
        if context:
            state["context"] = str(context)[:400]

        res, engine_name = await self.predict_decision(state, questions)
        if not res or "answers" not in res:
            return None, 0.0, engine_name

        ans = res["answers"].get("target", {})
        chosen_key = ans.get("choice", "")
        probs = ans.get("probabilities", {})
        prob = float(probs.get(chosen_key, ans.get("confidence", 0.0)))

        cand_matched: Optional[dict] = None
        if chosen_key.startswith("c_"):
            try:
                cand_idx = int(chosen_key[2:])
                if 0 <= cand_idx < len(capped):
                    cand_matched = capped[cand_idx]
            except ValueError:
                pass

        # If model returned low confidence or ambiguous match, verify against exact lexical matches
        goal_lower = goal.lower()
        if prob < 0.60 or cand_matched is None:
            for cand in capped:
                c_text = str(cand.get("text") or cand.get("label") or "").strip().lower()
                if c_text and len(c_text) >= 3 and (c_text == goal_lower or c_text in goal_lower):
                    return cand, max(prob, 0.85), engine_name

        if cand_matched is not None:
            return cand_matched, prob, engine_name

        return None, prob, engine_name

    def resolve_ui_target_sync(
        self,
        goal: str,
        candidates: list[dict],
        context: str = "",
    ) -> tuple[Optional[dict], float, str]:
        """Synchronous wrapper for resolve_ui_target."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(lambda: asyncio.run(self.resolve_ui_target(goal, candidates, context))).result()
        return asyncio.run(self.resolve_ui_target(goal, candidates, context))

    async def evaluate_action_safety(
        self,
        action_description: str,
        target: str,
    ) -> tuple[bool, float]:
        """
        Use calibrated Jev/Laya noul proposition to determine whether an action
        involves financial checkout, credit card submission, or destructive operations (p >= 0.85).
        Returns (is_sensitive, probability).
        """
        questions = {
            "is_sensitive": {
                "type": "noul",
                "instructions": (
                    "Is this action a financial payment, purchase checkout, credit card submission, "
                    "or irreversible destructive operation that requires explicit user confirmation?"
                ),
            }
        }
        state = {"action": action_description, "target": target}
        res, _ = await self.predict_decision(state, questions)

        prob = 0.0
        if res and "answers" in res:
            ans = res["answers"].get("is_sensitive", {})
            prob = float(ans.get("noul", ans.get("confidence", 0.0)))

        is_sensitive = prob >= 0.85

        # Deterministic safety rule safeguard
        sensitive_pattern = re.compile(
            r"\b(?:place\s+order|confirm\s+purchase|confirm\s+order|pay\s+now|"
            r"complete\s+purchase|complete\s+order|buy\s+now\s+[\$£€\d]|buy\s+now\s+for|"
            r"credit\s+card|cvv|card\s+number|"
            r"delete\s+account|terminate\s+instance|erase\s+disk|format\s+drive|drop\s+database)\b",
            re.IGNORECASE,
        )
        if sensitive_pattern.search(f"{action_description} {target}"):
            prob = max(prob, 0.95)
            is_sensitive = True

        return is_sensitive, prob

    def evaluate_action_safety_sync(
        self,
        action_description: str,
        target: str,
    ) -> tuple[bool, float]:
        """Synchronous wrapper for evaluate_action_safety."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(lambda: asyncio.run(self.evaluate_action_safety(action_description, target))).result()
        return asyncio.run(self.evaluate_action_safety(action_description, target))

    async def decide_browser_next_step(
        self,
        goal: str,
        page_title: str,
        available_elements: list[dict],
    ) -> tuple[str, Optional[dict]]:
        """
        Decide the next action in a browser task ('click', 'fill', 'scroll', 'confirm', 'done').
        Returns (action_type, matched_element).
        """
        questions = {
            "next_step": {
                "type": "choice",
                "instructions": "What is the immediate next browser action to perform?",
                "criteria": {
                    "click": "click interactive button, tab, or link",
                    "fill": "type query or search terms into input field",
                    "scroll": "scroll down or up to view content",
                    "confirm": "ask user for verbal confirmation before financial payment or checkout",
                    "done": "finished task on confirmation or receipt screen",
                },
            }
        }
        state = {"goal": goal, "page_title": page_title}
        if available_elements:
            elem_summary = ", ".join(
                (el.get("text") or el.get("selector") or "")[:40]
                for el in available_elements[:8]
                if (el.get("text") or el.get("selector"))
            )
            if elem_summary:
                state["available_elements"] = elem_summary[:300]

        res, _ = await self.predict_decision(state, questions)

        step = "click"
        if res and "answers" in res:
            ans = res["answers"].get("next_step", {})
            step = ans.get("choice", "click")
        if step not in {"click", "fill", "scroll", "confirm", "done"}:
            step = "click"

        # Safeguard: Do not mark 'done' unless the page or goal indicates completed confirmation
        done_pattern = re.compile(
            r"\b(?:receipt|confirmed|confirmation|order\s+placed|booking\s+reference|success|thank\s+you)\b",
            re.IGNORECASE,
        )
        if step == "done" and not done_pattern.search(f"{page_title} {goal}"):
            if available_elements:
                step = "click"

        target_el: Optional[dict] = None
        if step in {"click", "fill", "confirm"} and available_elements:
            target_el, _, _ = await self.resolve_ui_target(
                goal=goal,
                candidates=available_elements,
                context=page_title,
            )

        if target_el:
            el_text = f"{target_el.get('text', '')} {target_el.get('selector', '')}"
            is_sens, _ = await self.evaluate_action_safety(step, f"{el_text} {goal}")
            if is_sens:
                step = "confirm"
        elif step == "click":
            is_sens, _ = await self.evaluate_action_safety("browser_click", goal)
            if is_sens:
                step = "confirm"

        return step, target_el

    def decide_browser_next_step_sync(
        self,
        goal: str,
        page_title: str,
        available_elements: list[dict],
    ) -> tuple[str, Optional[dict]]:
        """Synchronous wrapper for decide_browser_next_step."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(lambda: asyncio.run(self.decide_browser_next_step(goal, page_title, available_elements))).result()
        return asyncio.run(self.decide_browser_next_step(goal, page_title, available_elements))


# Singleton instance
decision_router = DecisionRouter()
predict_decision = decision_router.predict_decision
predict_decision_sync = decision_router.predict_decision_sync
classify_intent = decision_router.classify_intent
classify_intent_sync = decision_router.classify_intent_sync
resolve_ui_target = decision_router.resolve_ui_target
resolve_ui_target_sync = decision_router.resolve_ui_target_sync
evaluate_action_safety = decision_router.evaluate_action_safety
evaluate_action_safety_sync = decision_router.evaluate_action_safety_sync
decide_browser_next_step = decision_router.decide_browser_next_step
decide_browser_next_step_sync = decision_router.decide_browser_next_step_sync
