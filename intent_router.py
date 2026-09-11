"""
FixO Intent Router (Phase 3.2–3.4).

Three-tier structured intent resolution, one decision per turn:
  Tier 0: regex/keyword fast path (detect_action_fast) — instant, free
  Tier 1: local Ollama JSON-mode classification — sub-second, offline
  Tier 2: defer to the cloud LLM chat path (existing [ACTION:] tag machinery)

Every decision is logged to `intent_log`; user corrections become few-shot
examples in `intent_examples` — the router gets measurably better with use
(self-improving loop, Phase 3.4).

The router only fires when Tier 0 misses, and only emits actions the voice
handler's executor branch already understands. Anything ambiguous falls
through to the proven LLM chat path — the router accelerates, never breaks.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Callable, Optional

from pydantic import BaseModel, Field, ValidationError

from db import get_connection

log = logging.getLogger("fixo.intent_router")

# ---------------------------------------------------------------------------
# Config

ALLOW_LOCAL_FALLBACK = os.getenv("ALLOW_LOCAL_FALLBACK", "false").lower() in ("1", "true", "yes")
_default_intent_cloud = "openai/auto" if os.getenv("USE_OMNIROUTE", "true").lower() in ("1", "true", "yes") else "groq/llama-3.1-8b-instant"
INTENT_MODEL = os.getenv("FIXO_INTENT_MODEL", "ollama/llama3.1:8b" if ALLOW_LOCAL_FALLBACK else _default_intent_cloud)
# Ollama binds IPv4-only; litellm's async connector hangs on localhost->::1.
_OLLAMA_API_BASE = os.getenv("OLLAMA_HOST", "http://localhost:11434").replace(
    "localhost", "127.0.0.1")
INTENT_TIER1_TIMEOUT = float(os.getenv("FIXO_INTENT_TIMEOUT", "20"))
EXEC_CONFIDENCE = float(os.getenv("FIXO_INTENT_EXEC", "0.85"))
CLARIFY_BELOW = float(os.getenv("FIXO_INTENT_CLARIFY", "0.5"))
TIER2_CLOUD = os.getenv("FIXO_INTENT_TIER2", "true").lower() in ("1", "true", "yes")
FEW_SHOT_LIMIT = int(os.getenv("FIXO_INTENT_SHOTS", "40"))  # examples are ~25 tokens; 4K ctx fits all

# Intents the voice handler's executor branch can run directly.
# "build"/"prompt_project" deliberately excluded — they need the planner/chat
# path ([ACTION:BUILD] tags), so the router defers them.
EXECUTABLE_INTENTS = {
    "open_app", "close_app", "spotify", "open_terminal", "open_folder",
    "maps", "flights", "browse", "research", "check_calendar", "check_mail",
    "describe_screen", "check_dispatch", "check_tasks", "schedule",
    "inspect_tab", "sleep", "wake", "weather", "watch", "conversation",
}

# Destructive intents always confirm (Phase 3.2 policy)
DESTRUCTIVE_INTENTS = {"close_app", "sleep"}

_PRONOUN_RE = re.compile(
    r"\b(it|that|this|there|again|the previous one|the last one|the same one|him|her)\b",
    re.IGNORECASE,
)

# Bare-pronoun / empty targets eligible for salience substitution (Phase 4.3c)
_PRONOUN_TARGETS = {
    "", "it", "that", "this", "there", "again", "him", "her",
    "the previous one", "the last one", "the same one",
    "the thing", "the project", "the app", "the build",
}

_SEED_EXAMPLES = [
    ("open spotify and play some jazz", {"intent": "spotify", "target": "play jazz", "confidence": 0.95}),
    ("pause the music", {"intent": "spotify", "target": "pause", "confidence": 0.95}),
    ("next track", {"intent": "spotify", "target": "next", "confidence": 0.93}),
    ("open brave", {"intent": "open_app", "target": "Brave", "confidence": 0.95}),
    ("launch visual studio code", {"intent": "open_app", "target": "Visual Studio Code", "confidence": 0.93}),
    ("quit spotify", {"intent": "close_app", "target": "Spotify", "confidence": 0.94}),
    ("close all my browsers", {"intent": "close_app", "target": "browsers", "confidence": 0.9}),
    ("open terminal", {"intent": "open_terminal", "target": "", "confidence": 0.97}),
    ("fire up the terminal", {"intent": "open_terminal", "target": "", "confidence": 0.93}),
    ("what is on my calendar today", {"intent": "check_calendar", "target": "today", "confidence": 0.96}),
    ("when is my next meeting", {"intent": "check_calendar", "target": "next", "confidence": 0.95}),
    ("check my unread mail", {"intent": "check_mail", "target": "unread", "confidence": 0.95}),
    ("any important emails from Sarah", {"intent": "check_mail", "target": "from Sarah", "confidence": 0.9}),
    ("what is on my screen", {"intent": "describe_screen", "target": "", "confidence": 0.94}),
    ("how is the portfolio build going", {"intent": "check_dispatch", "target": "portfolio", "confidence": 0.9}),
    ("check the build status", {"intent": "check_dispatch", "target": "", "confidence": 0.93}),
    ("show recent builds", {"intent": "check_dispatch", "target": "", "confidence": 0.93}),
    ("is the landing page build finished", {"intent": "check_dispatch", "target": "landing page", "confidence": 0.92}),
    ("watch the portfolio build", {"intent": "watch", "target": "portfolio", "confidence": 0.93}),
    ("keep an eye on Jarvis", {"intent": "watch", "target": "Jarvis", "confidence": 0.92}),
    ("tell me when the build is green", {"intent": "watch", "target": "build", "confidence": 0.9}),
    ("let me know when the deploy finishes", {"intent": "watch", "target": "deploy", "confidence": 0.9}),
    ("what are my open tasks", {"intent": "check_tasks", "target": "", "confidence": 0.95}),
    ("remind me to call the dentist tomorrow", {"intent": "schedule", "target": "call the dentist|tomorrow", "confidence": 0.9}),
    ("schedule lunch with Anna at noon", {"intent": "schedule", "target": "lunch with Anna|12:00", "confidence": 0.9}),
    ("how do I get to the airport", {"intent": "maps", "target": "airport", "confidence": 0.9}),
    ("flights to Dubai next week", {"intent": "flights", "target": "Dubai|next week", "confidence": 0.93}),
    ("search for rust async patterns", {"intent": "browse", "target": "rust async patterns", "confidence": 0.92}),
    ("deep research into quantum error correction", {"intent": "research", "target": "quantum error correction", "confidence": 0.93}),
    ("what is the weather", {"intent": "weather", "target": "", "confidence": 0.96}),
    ("go to sleep", {"intent": "sleep", "target": "", "confidence": 0.97}),
    ("wake up", {"intent": "wake", "target": "", "confidence": 0.97}),
    ("tell me a joke about butlers", {"intent": "conversation", "target": "", "confidence": 0.9}),
    ("who are you", {"intent": "conversation", "target": "", "confidence": 0.95}),
    ("do you think remote work is here to stay", {"intent": "conversation", "target": "", "confidence": 0.9}),
    ("thanks a lot", {"intent": "conversation", "target": "", "confidence": 0.95}),
    # confusables that must NOT become commands (Phase 3.6 accuracy gate)
    ("what time is it", {"intent": "conversation", "target": "", "confidence": 0.95}),
    ("read my last note", {"intent": "conversation", "target": "", "confidence": 0.9}),
    ("create a note called shopping list", {"intent": "conversation", "target": "", "confidence": 0.9}),
    ("remind me where I parked", {"intent": "conversation", "target": "", "confidence": 0.9}),
    ("remember that I prefer TypeScript", {"intent": "conversation", "target": "", "confidence": 0.9}),
    ("what did I ask you last", {"intent": "conversation", "target": "", "confidence": 0.9}),
]


# ---------------------------------------------------------------------------
# Schema

class IntentDecision(BaseModel):
    intent: str = "conversation"
    target: str = ""
    confidence: float = 0.0
    tier: str = "none"          # regex | local | cloud | fallback
    needs_clarification: bool = False
    clarify_question: str = ""
    referents: list[str] = Field(default_factory=list)

    @property
    def action(self) -> Optional[dict]:
        """Executor-compatible action dict, or None for conversation."""
        if self.intent in ("conversation",) or self.intent not in EXECUTABLE_INTENTS:
            return None
        return {"action": self.intent, "target": self.target}

    def to_log_json(self) -> str:
        return self.model_dump_json()


# ---------------------------------------------------------------------------
# Dependency injection (configured by server at startup — avoids circular import)

_tier0_fn: Optional[Callable[[str], Optional[dict]]] = None
_cloud_fn: Optional[Callable] = None  # async (system, messages, model, max_tokens) -> str


def configure(tier0: Callable[[str], Optional[dict]], cloud: Optional[Callable] = None) -> None:
    global _tier0_fn, _cloud_fn
    _tier0_fn = tier0
    _cloud_fn = cloud


# ---------------------------------------------------------------------------
# Entity salience (Phase 3.3)

class SalienceTracker:
    """Recency-weighted entity memory for pronoun resolution.

    Tracks the last-mentioned project, app, place, contact, and action so
    'open it', 'run that again', 'the Dubai one' resolve without a cloud call.
    """

    def __init__(self):
        self.last: dict[str, tuple[str, float]] = {}

    def note(self, kind: str, value: str) -> None:
        value = (value or "").strip()
        if value:
            self.last[kind] = (value, time.time())

    def get(self, kind: str) -> Optional[str]:
        hit = self.last.get(kind)
        return hit[0] if hit else None

    def observe_turn(self, user_text: str, response_text: str = "",
                     action: Optional[dict] = None,
                     projects: Optional[list[str]] = None,
                     apps: Optional[list[str]] = None) -> None:
        blob = f"{user_text} {response_text}"
        low = blob.lower()
        for p in (projects or []):
            if p and p.lower() in low:
                self.note("project", p)
        for a in (apps or []):
            if a and a.lower() in low:
                self.note("app", a)
        if action:
            kind = action.get("action", "")
            target = action.get("target", "")
            if kind in ("open_app", "close_app") and target:
                self.note("app", target)
            elif kind in ("maps", "flights") and target:
                self.note("place", target.split("|")[0].strip())
            elif kind == "check_dispatch" and target:
                self.note("project", target)
            self.note("last_action", kind)

    def hints(self) -> dict[str, str]:
        return {k: v[0] for k, v in self.last.items()}

    def has_pronoun(self, text: str) -> bool:
        return bool(_PRONOUN_RE.search(text or ""))

    def resolve(self, text: str) -> str:
        """Annotate pronouns with salient entities for the classifier prompt."""
        if not self.has_pronoun(text):
            return text
        hints = self.hints()
        if not hints:
            return text
        parts = [f"{k}={v}" for k, v in sorted(hints.items())]
        return f"{text}\n(context: recently mentioned {', '.join(parts)})"

    # intent -> preferred salience kind for target substitution (Phase 4.3c)
    _INTENT_KIND = {
        "open_app": "app", "close_app": "app", "spotify": "app",
        "check_dispatch": "project", "watch": "project",
        "maps": "place", "flights": "place",
    }

    def referent_for(self, intent: str) -> Optional[str]:
        """Most-recent salient entity appropriate for an intent's object."""
        kind = self._INTENT_KIND.get(intent)
        if kind and kind in self.last:
            return self.last[kind][0]
        # fall back to the freshest of app/project/place
        candidates = [(ts, val) for k, (val, ts) in self.last.items()
                      if k in ("app", "project", "place")]
        if not candidates:
            return None
        return max(candidates)[1]


# ---------------------------------------------------------------------------
# Persistence (intent_log / intent_examples)

def _ensure_tables(conn) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS intent_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            utterance TEXT NOT NULL,
            decision TEXT NOT NULL,
            tier TEXT NOT NULL,
            outcome TEXT DEFAULT '',
            created_at REAL NOT NULL
        )""")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS intent_examples (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            utterance TEXT NOT NULL,
            decision TEXT NOT NULL,
            source TEXT NOT NULL DEFAULT 'seed',
            created_at REAL NOT NULL
        )""")
    conn.commit()


def log_decision(utterance: str, decision: IntentDecision, outcome: str = "") -> int:
    conn = get_connection()
    try:
        _ensure_tables(conn)
        cur = conn.execute(
            "INSERT INTO intent_log (utterance, decision, tier, outcome, created_at) VALUES (?,?,?,?,?)",
            (utterance, decision.to_log_json(), decision.tier, outcome, time.time()))
        conn.commit()
        return cur.lastrowid or 0
    finally:
        conn.close()


def update_outcome(log_id: int, outcome: str) -> None:
    if not log_id:
        return
    conn = get_connection()
    try:
        _ensure_tables(conn)
        conn.execute("UPDATE intent_log SET outcome = ? WHERE id = ?", (outcome, log_id))
        conn.commit()
    finally:
        conn.close()


def add_example(utterance: str, decision: IntentDecision, source: str = "correction") -> None:
    """Teach the router: corrections become few-shot examples for Tier 1."""
    payload = {"intent": decision.intent, "target": decision.target,
               "confidence": max(decision.confidence, 0.9)}
    conn = get_connection()
    try:
        _ensure_tables(conn)
        exists = conn.execute(
            "SELECT id FROM intent_examples WHERE utterance = ?", (utterance.lower().strip(),)).fetchone()
        if exists:
            conn.execute("UPDATE intent_examples SET decision = ?, source = ?, created_at = ? WHERE id = ?",
                         (json.dumps(payload), source, time.time(), exists["id"]))
        else:
            conn.execute(
                "INSERT INTO intent_examples (utterance, decision, source, created_at) VALUES (?,?,?,?)",
                (utterance.lower().strip(), json.dumps(payload), source, time.time()))
        conn.commit()
    finally:
        conn.close()


def seed_examples_if_empty() -> int:
    """Insert seed examples (idempotent per utterance, so new seeds propagate)."""
    conn = get_connection()
    added = 0
    try:
        _ensure_tables(conn)
        for utt, dec in _SEED_EXAMPLES:
            exists = conn.execute(
                "SELECT id FROM intent_examples WHERE utterance = ?", (utt,)).fetchone()
            if not exists:
                conn.execute(
                    "INSERT INTO intent_examples (utterance, decision, source, created_at) VALUES (?,?,?,?)",
                    (utt, json.dumps(dec), "seed", time.time()))
                added += 1
        conn.commit()
        return added
    finally:
        conn.close()


def _few_shots() -> list[tuple[str, str]]:
    conn = get_connection()
    try:
        _ensure_tables(conn)
        rows = conn.execute(
            """SELECT utterance, decision FROM intent_examples
               ORDER BY (source = 'correction') DESC, id ASC LIMIT ?""",
            (FEW_SHOT_LIMIT,)).fetchall()
        return [(r["utterance"], r["decision"]) for r in rows]
    except Exception:
        return [(u, json.dumps(d)) for u, d in _SEED_EXAMPLES[:12]]
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Classification prompt

def _system_prompt() -> str:
    intents = ", ".join(sorted(EXECUTABLE_INTENTS - {"conversation"}))
    return (
        "You classify a single voice-command utterance for FixO, a macOS voice assistant.\n"
        f"Allowed intents: {intents}, conversation.\n"
        "Rules:\n"
        "- 'build/create/fix/refactor code' or coding-work requests -> intent 'conversation' "
        "(the chat system handles those with action tags).\n"
        "- Questions about facts, opinions, greetings, thanks, chit-chat -> 'conversation'.\n"
        "- 'check_dispatch' = asking about the STATUS of an ongoing or recent background build "
        "('how is the build going', 'check the build status', 'show recent builds').\n"
        "- 'target' = the essential object (app name, search topic, place, contact). "
        "For schedule use 'title|when'. For flights 'dest|when'. For spotify 'command|query'.\n"
        "- If the utterance contains a command verb but no usable target, set "
        "needs_clarification true and give a one-line British-butler clarify_question.\n"
        "- 'confidence' is your honest probability (0..1) the intent+target are correct.\n"
        "Respond ONLY with JSON: {\"intent\": str, \"target\": str, \"confidence\": float, "
        "\"needs_clarification\": bool, \"clarify_question\": str}"
    )


def _user_block(text: str, hints: dict[str, str]) -> str:
    block = text
    if hints:
        block += f"\n(recently mentioned: {', '.join(f'{k}={v}' for k, v in sorted(hints.items()))})"
    return block


# ---------------------------------------------------------------------------
# Tier 1: local model

async def _classify_local(text: str, hints: dict[str, str]) -> Optional[IntentDecision]:
    try:
        import litellm
        shots = _few_shots()
        msgs = [{"role": "system", "content": _system_prompt()}]
        for utt, dec in shots:
            msgs.append({"role": "user", "content": utt})
            msgs.append({"role": "assistant", "content": dec})
        msgs.append({"role": "user", "content": _user_block(text, hints)})
        extra_kwargs = {}
        if INTENT_MODEL.startswith("ollama/"):
            extra_kwargs["api_base"] = _OLLAMA_API_BASE
            extra_kwargs["num_ctx"] = 4096
            extra_kwargs["keep_alive"] = "2m"
        elif INTENT_MODEL.startswith("openai/") and os.getenv("USE_OMNIROUTE", "true").lower() in ("1", "true", "yes"):
            extra_kwargs["api_base"] = os.getenv("OMNIROUTE_BASE_URL", "http://localhost:20128/v1")
            extra_kwargs["api_key"] = os.getenv("OMNIROUTE_API_KEY", "omniroute-default")
        resp = await litellm.acompletion(
            model=INTENT_MODEL,
            messages=msgs,
            max_tokens=120,
            temperature=0.0,
            timeout=INTENT_TIER1_TIMEOUT,
            response_format={"type": "json_object"},
            **extra_kwargs,
        )
        raw = (resp.choices[0].message.content or "").strip()
        return _parse_decision(raw, tier="local")
    except Exception as e:
        log.debug(f"tier1 local classify failed: {e}")
        return None


async def _classify_cloud(text: str, hints: dict[str, str]) -> Optional[IntentDecision]:
    if not _cloud_fn:
        return None
    try:
        shots = _few_shots()[:8]
        sys_p = _system_prompt()
        user = _user_block(text, hints)
        if shots:
            user = "Examples:\n" + "\n".join(f"Q: {u}\nA: {d}" for u, d in shots) + f"\n\nQ: {user}"
        raw = await _cloud_fn(system=sys_p, user=user)
        return _parse_decision(raw, tier="cloud")
    except Exception as e:
        log.debug(f"tier2 cloud classify failed: {e}")
        return None


def _parse_decision(raw: str, tier: str) -> Optional[IntentDecision]:
    if not raw:
        return None
    try:
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1].rsplit("```", 1)[0]
        data = json.loads(raw)
        intent = str(data.get("intent", "conversation")).strip().lower()
        if intent not in EXECUTABLE_INTENTS:
            intent = "conversation"
        conf = float(data.get("confidence", 0.0))
        conf = max(0.0, min(1.0, conf))
        return IntentDecision(
            intent=intent,
            target=str(data.get("target", "")).strip(),
            confidence=conf,
            tier=tier,
            needs_clarification=bool(data.get("needs_clarification", False)),
            clarify_question=str(data.get("clarify_question", "")).strip(),
        )
    except (json.JSONDecodeError, ValidationError, ValueError, TypeError):
        return None


# ---------------------------------------------------------------------------
# Command pre-filter (Phase 3.6 latency fix)
#
# Tier 1 costs 1-3 s per call. Utterances with no command signal would defer
# to chat anyway, so classifying them wastes voice latency on every
# conversational turn. The pre-filter skips Tier 1 for those — commands keep
# the fast model path, conversation pays zero router cost.

_COMMAND_HINTS = (
    "open ", "close ", "quit ", "launch ", "play ", "pause ", "resume ",
    "next ", "previous ", "skip ", "stop the music",
    "check ", "show ", "what is on my calendar", "what's on my calendar",
    "when is my next", "my next ", "appointment", "meeting",
    "flights ", "flight to", "fly to", "route ", "how do i get", "directions",
    "search ", "browse ", "research ", "google ",
    "set a reminder", "remind me to", "schedule ", "book ",
    "go to sleep", "wake up", "mute", "unmute",
    "what is the weather", "weather ", "temperature",
    "describe my screen", "what is on my screen", "screenshot",
    "how is the", "build status", "dispatch", "unread mail", "unread email",
    "watch ", "keep an eye on", "tell me when", "let me know when", "notify me",
)


def _looks_like_command(text: str) -> bool:
    t = (text or "").lower()
    return any(h in t for h in _COMMAND_HINTS)


# ---------------------------------------------------------------------------
# Router

async def route(text: str, salience: Optional[SalienceTracker] = None) -> tuple[IntentDecision, int]:
    """Resolve one utterance. Returns (decision, intent_log_row_id).

    Tier 0 (regex) is the caller's first shot; this handles Tier 1/2.
    """
    text = (text or "").strip()
    if not text:
        return IntentDecision(tier="fallback"), 0

    # Tier 0 (if configured) — belt and braces; caller may have tried already
    if _tier0_fn:
        try:
            hit = _tier0_fn(text)
            if hit and hit.get("action"):
                d = IntentDecision(intent=hit["action"], target=hit.get("target", ""),
                                   confidence=0.98, tier="regex")
                return d, log_decision(text, d)
        except Exception:
            pass

    hints = salience.hints() if salience else {}

    # Pre-filter: no command signal and no context-bearing pronoun -> the
    # model would only defer to chat, so skip the 1-3 s Tier 1 call entirely.
    if not _looks_like_command(text) and not (
        salience and salience.has_pronoun(text) and hints
    ):
        d = IntentDecision(intent="conversation", confidence=0.9, tier="prefilter")
        log.debug(f"intent prefilter skips model for: {text[:60]!r}")
        return d, log_decision(text, d)

    annotated = salience.resolve(text) if salience else text

    decision = await _classify_local(annotated, hints)
    if decision is None and TIER2_CLOUD:
        decision = await _classify_cloud(annotated, hints)
    if decision is None:
        decision = IntentDecision(intent="conversation", confidence=0.0, tier="fallback")

    # Phase 4.3c: substitute a bare-pronoun/empty target from salience so
    # "close it" with a recent app becomes close_app/Spotify (not target='it').
    if decision.action and salience and hints:
        tgt = (decision.target or "").strip().lower().strip(".,!?")
        if tgt in _PRONOUN_TARGETS:
            ref = salience.referent_for(decision.intent)
            if ref:
                decision.target = ref
                decision.referents = [ref]

    # Pronoun without context -> force clarification rather than guessing
    if salience and salience.has_pronoun(text) and not hints and decision.action:
        decision.needs_clarification = True
        decision.clarify_question = "What were you referring to, sir?"

    return decision, log_decision(text, decision)


def policy(decision: IntentDecision) -> str:
    """'execute' | 'confirm' | 'clarify' | 'defer' — what the caller should do."""
    if decision.intent == "conversation" or decision.action is None:
        return "defer"
    if decision.needs_clarification and decision.confidence < EXEC_CONFIDENCE:
        return "clarify"
    if decision.intent in DESTRUCTIVE_INTENTS:
        return "confirm"
    if decision.confidence >= EXEC_CONFIDENCE:
        return "execute"
    if decision.confidence >= CLARIFY_BELOW:
        return "confirm"
    return "defer"


# ---------------------------------------------------------------------------
# Stats (feedback loop visibility)

def stats() -> dict:
    conn = get_connection()
    try:
        _ensure_tables(conn)
        total = conn.execute("SELECT COUNT(*) n FROM intent_log").fetchone()["n"]
        by_tier = {r["tier"]: r["n"] for r in conn.execute(
            "SELECT tier, COUNT(*) n FROM intent_log GROUP BY tier")}
        by_outcome = {r["outcome"]: r["n"] for r in conn.execute(
            "SELECT outcome, COUNT(*) n FROM intent_log GROUP BY outcome")}
        examples = conn.execute("SELECT COUNT(*) n FROM intent_examples").fetchone()["n"]
        corrections = conn.execute(
            "SELECT COUNT(*) n FROM intent_examples WHERE source = 'correction'").fetchone()["n"]
        return {"total": total, "by_tier": by_tier, "by_outcome": by_outcome,
                "examples": examples, "learned_corrections": corrections}
    finally:
        conn.close()


def trend_report(window_days: float = 7.0) -> dict:
    """Correction-rate trend over the window (Phase 4.3a).

    correction_rate = (corrected + rejected) / decisions-with-action.
    A falling rate across windows means the router is learning.
    """
    conn = get_connection()
    try:
        _ensure_tables(conn)
        cutoff = time.time() - window_days * 86400
        rows = conn.execute(
            "SELECT decision, outcome FROM intent_log WHERE created_at >= ?",
            (cutoff,)).fetchall()
        by_intent: dict[str, dict] = {}
        for r in rows:
            try:
                intent = json.loads(r["decision"]).get("intent", "?")
            except (json.JSONDecodeError, TypeError):
                continue
            if intent == "conversation":
                continue
            b = by_intent.setdefault(intent, {"total": 0, "corrected": 0, "rejected": 0})
            b["total"] += 1
            if r["outcome"] == "corrected":
                b["corrected"] += 1
            elif r["outcome"] == "rejected":
                b["rejected"] += 1
        for b in by_intent.values():
            acted = b["total"]
            b["correction_rate"] = round((b["corrected"] + b["rejected"]) / acted, 3) if acted else 0.0
        totals = {"decisions": len(rows),
                  "corrected": sum(b["corrected"] for b in by_intent.values()),
                  "rejected": sum(b["rejected"] for b in by_intent.values())}
        totals["correction_rate"] = round(
            (totals["corrected"] + totals["rejected"]) / totals["decisions"], 3
        ) if totals["decisions"] else 0.0
        return {"window_days": window_days, "totals": totals, "by_intent": by_intent}
    finally:
        conn.close()


def trend_line() -> str:
    """One-line butler summary of the trend for ambient delivery."""
    t = trend_report()
    tot = t["totals"]
    if not tot["decisions"]:
        return ""
    worst = sorted(t["by_intent"].items(), key=lambda kv: -kv[1]["correction_rate"])[:1]
    extra = ""
    if worst and worst[0][1]["correction_rate"] > 0.15:
        extra = f" '{worst[0][0].replace('_', ' ')}' needs the most work."
    return (f"A weekly note, sir: {tot['decisions']} commands classified this week, "
            f"{tot['correction_rate'] * 100:.0f}% needed correction.{extra}")
