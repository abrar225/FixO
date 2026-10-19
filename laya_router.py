"""
FixO Laya-MLX Neural Ear Filter, STT Disambiguator & Typed Intent Router.

Uses `laya-mlx` (ModernBERT-large 421M running natively on Apple Silicon Metal GPU)
to execute 10-15 ms zero-token typed decisions (`choice`, `noul`, `score`) locally:

1. Background Babble / Noise Gate (`is_coherent_command`):
   Filters out low-confidence or fragmented ambient room speech before it triggers
   false screenshots or LLM hallucinations.
2. N-Best STT Disambiguation & Domain Phonetic Repair (`disambiguate_transcript`):
   Uses `fixo_ear`'s per-word confidence + `alts` (`SpeechTranscriber` alternatives)
   and Laya's `choice` head to select the most contextually coherent transcript.
3. On-Device Zero-Quota Intent Classification (`classify_intent`):
   Routes natural-language variations of system actions (calendar, screen, weather,
   HTML/file creation, mail, tasks) in ~13 ms without burning cloud LLM quota.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import threading
import time
import warnings
from typing import Any, Optional

log = logging.getLogger("fixo.laya")

DEFAULT_LAYA_MODEL = os.getenv("FIXO_LAYA_MODEL", "aac6fef/laya-mlx")
LAYA_ENABLED = os.getenv("INTENT_ROUTER", "true").strip().lower() in ("1", "true", "yes", "on")

# Known phonetic misrecognitions from macOS SpeechTranscriber on technical/domain terms
_DOMAIN_PHONETIC_RULES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\bchurch\s+session\b", re.IGNORECASE), "chat session"),
    (re.compile(r"\bchart\s+session\b", re.IGNORECASE), "chat session"),
    (re.compile(r"^\s*(?:hey|hi|hello|ok|okay)[\s,]+(?:you\s+)?think\s*so\b[\s,.:;!?-]*$", re.IGNORECASE), "Hey FixO"),
    (re.compile(r"\bfix\s+or\s+native\b", re.IGNORECASE), "FixO Native"),
    (re.compile(r"\b(?:fix\s+off|fix\s+oh|fix\s+so|fix\s+on|fixow)\b", re.IGNORECASE), "FixO"),
    (re.compile(r"\b(?:abraar|abrah)\b", re.IGNORECASE), "Abrar"),
    (re.compile(r"\b(?:god'?s\s+i\s+view|god\s+eye\s+view|gods\s+eye\s+view)\b", re.IGNORECASE), "God's Eye View"),
    (re.compile(r"\b(?:liar|layer)\s+mlx\b", re.IGNORECASE), "laya-mlx"),
    (re.compile(r"\bomni\s+root\b", re.IGNORECASE), "OmniRoute"),
    (
        re.compile(
            r"^\s*(?:rain|train|drain)[\s,]+(the\s+(?:traffic|flights?|aircraft|satellites?|vessels?|ships?)\s+overhead)\b",
            re.IGNORECASE,
        ),
        r"Frame \1",
    ),
    (
        re.compile(
            r"^(?:believe|relieve|we\s+need)\s+(that|the|this|my)\s+((?:scheduled\s+)?(?:meeting|meetings|event|events|appointment))\b",
            re.IGNORECASE,
        ),
        r"Delete \1 \2",
    ),
    (
        re.compile(r"\b(?:we\s+have|you\s+have|was)\s+should\s+use\b", re.IGNORECASE),
        "we have scheduled",
    ),
    (re.compile(r"\b(?:mukashup|muka\s*shop|muka\s*up)\b", re.IGNORECASE), "Look up"),
    (re.compile(r"\b(?:bookie|boggie)\s+preference\b", re.IGNORECASE), "cookie preference"),
    (re.compile(r"\bmove\s+harshad\b", re.IGNORECASE), "move cursor"),
    (re.compile(r"\bharshad\b", re.IGNORECASE), "cursor"),
    (re.compile(r"\bshut\s+the\s+book\s+down\b", re.IGNORECASE), "close the browser"),
    (re.compile(r"\bdashboard\.hdm\b", re.IGNORECASE), "dashboard.html"),
    (re.compile(r"\bdesktop\.hdm\b", re.IGNORECASE), "desktop.html"),
]

_POLITE_SHORT_RE = re.compile(
    r"^\s*(?:thank\s+you(?:\s+very\s+much)?|thanks(?:\s+a\s+lot)?|yes|no|okay|ok|stop|cancel|never\s+mind)[\s,.:;!?-]*$",
    re.IGNORECASE,
)
_BARE_FUNCTION_WORDS = {
    "if", "to", "the", "a", "an", "in", "on", "at", "of", "or", "and", "but", "so", "for", "by", "as", "it",
}


class LayaDecisionEngine:
    """Thread-safe, lazy-loaded singleton wrapper around `laya_mlx.Agent`."""

    def __init__(self, model_id: str = DEFAULT_LAYA_MODEL) -> None:
        self.model_id = model_id
        self._agent: Any = None
        self._failed = False
        self._last_fail_time = 0.0
        self._fail_cooldown_s = 15.0
        self._lock = threading.Lock()

    @property
    def ready(self) -> bool:
        return self._agent is not None

    def reset_failed(self) -> None:
        """Clear failure latch to allow immediate retry."""
        with self._lock:
            self._failed = False
            self._last_fail_time = 0.0

    def load_sync(self) -> bool:
        """Load the MLX checkpoint (preferring offline local cache) and run a 1-pass Metal shader warmup."""
        if self._agent is not None:
            return True
        if not LAYA_ENABLED:
            return False
        if self._failed:
            if time.monotonic() - self._last_fail_time > self._fail_cooldown_s:
                self._failed = False
            else:
                return False
        with self._lock:
            if self._agent is not None:
                return True
            if self._failed:
                if time.monotonic() - self._last_fail_time > self._fail_cooldown_s:
                    self._failed = False
                else:
                    return False
            try:
                t0 = time.monotonic()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    import laya_mlx as laya
                    from huggingface_hub import hf_hub_download, snapshot_download

                    try:
                        local_dir = snapshot_download(self.model_id, local_files_only=True)
                    except Exception:
                        try:
                            local_dir = snapshot_download(self.model_id, local_files_only=False)
                        except Exception:
                            local_dir = self.model_id

                    safetensors_path = os.path.join(local_dir, "model.safetensors") if os.path.isdir(local_dir) else ""
                    if not safetensors_path or not os.path.exists(safetensors_path):
                        try:
                            hf_hub_download(self.model_id, "model.safetensors")
                            local_dir = snapshot_download(self.model_id, local_files_only=True)
                        except Exception as dl_err:
                            log.debug("safetensors fetch attempt: %s", dl_err)

                    agent = laya.load(local_dir, cache_prompts=True)
                    # Warm up Metal shaders so the first real user utterance takes ~13ms instead of ~1s
                    agent.predict(
                        {"utterance": "warmup"},
                        {
                            "ok": {
                                "type": "noul",
                                "instructions": "Is `utterance` non-empty?",
                            }
                        },
                    )
                self._agent = agent
                self._failed = False
                log.info("⚡ Laya-MLX (%s) ready on Metal GPU in %.2fs", self.model_id, time.monotonic() - t0)
                return True
            except Exception as exc:
                self._failed = True
                self._last_fail_time = time.monotonic()
                log.warning("Laya-MLX unavailable (%s); falling back to deterministic rules", exc)
                return False

    async def warmup(self) -> bool:
        return await asyncio.to_thread(self.load_sync)

    def predict_sync(self, state: dict | str, questions: dict) -> Optional[dict]:
        if not self.load_sync() or self._agent is None:
            return None
        try:
            with self._lock:
                return self._agent.predict(state, questions)
        except Exception as exc:
            log.debug("Laya-MLX predict error: %s", exc)
            return None


laya_engine = LayaDecisionEngine()


def apply_domain_phonetics(text: str) -> str:
    """Fast deterministic normalization for known SpeechTranscriber phonetic errors."""
    out = (text or "").strip()
    if not out:
        return ""
    for pattern, replacement in _DOMAIN_PHONETIC_RULES:
        out = pattern.sub(replacement, out)
    return out


def _build_alt_candidates(words: list[dict], base_text: str, max_candidates: int = 4) -> list[str]:
    """
    Construct candidate full transcripts when `fixo_ear` reports low-confidence
    words that have alternative transcriptions (`alts`).
    """
    if not words:
        return [base_text]

    # Find indices of words with alternatives and sub-optimal confidence
    low_conf_indices = []
    for idx, w in enumerate(words):
        alts = w.get("alts") or []
        conf = w.get("conf")
        if alts and (conf is None or float(conf) < 0.82):
            low_conf_indices.append(idx)

    if not low_conf_indices:
        return [base_text]

    candidates = [base_text]
    base_tokens = [str(w.get("text") or "") for w in words]

    for idx in low_conf_indices[:2]:
        alts = words[idx].get("alts") or []
        for alt in alts[:2]:
            alt_str = str(alt).strip()
            if not alt_str:
                continue
            orig_token = base_tokens[idx]
            leading_space = " " if orig_token.startswith(" ") and not alt_str.startswith(" ") else ""
            modified = list(base_tokens)
            modified[idx] = leading_space + alt_str
            cand = "".join(modified).replace("  ", " ").strip()
            cand = apply_domain_phonetics(cand)
            if cand and cand.lower() not in {c.lower() for c in candidates}:
                candidates.append(cand)
                if len(candidates) >= max_candidates:
                    return candidates

    return candidates


def filter_and_disambiguate_sync(
    raw_text: str,
    avg_conf: Optional[float] = None,
    min_conf: Optional[float] = None,
    words: Optional[list[dict]] = None,
    recent_history: Optional[list[dict]] = None,
) -> tuple[bool, str]:
    """
    Run Laya-MLX coherence gating and N-best STT disambiguation synchronously.

    Returns `(is_valid_utterance, cleaned_transcript)`.
    """
    cleaned = apply_domain_phonetics(raw_text)
    if not cleaned:
        return False, ""

    is_polite_short = bool(_POLITE_SHORT_RE.match(cleaned))
    floor = 0.20 if is_polite_short else 0.28

    # 1. Hard acoustic floor for unintelligible noise
    if avg_conf is not None and avg_conf < floor:
        log.info("🛡️ Filtered ultra-low-confidence audio (avg_conf=%.2f): %r", avg_conf, cleaned)
        return False, ""

    word_list = cleaned.split()
    num_words = len(word_list)
    if num_words == 1 and word_list[0].strip(".,!?;:\"'").lower() in _BARE_FUNCTION_WORDS:
        log.info("🛡️ Filtered isolated function-word fragment: %r", cleaned)
        return False, ""
    if is_polite_short:
        return True, cleaned

    # 2. Construct N-best candidates from fixo_ear's `alts` if any words had low confidence
    candidates = _build_alt_candidates(words or [], cleaned)

    # 3. Only check for background babble when either:
    #    - acoustic confidence is genuinely very low (< 0.42), OR
    #    - the utterance is a long/fragmented multi-clause ramble (>= 8 words with low confidence or multiple sentences).
    #    Never drop short 2-7 word commands with moderate confidence (>= 0.42).
    suspicious_babble = (
        (avg_conf is not None and avg_conf < 0.42)
        or (num_words >= 8 and avg_conf is not None and avg_conf < 0.60)
        or (num_words >= 8 and min_conf is not None and min_conf < 0.30)
        or (num_words >= 10 and cleaned.count(".") >= 2)
    )
    needs_laya = len(candidates) > 1 or suspicious_babble

    if not needs_laya or not laya_engine.ready:
        return True, cleaned

    state: dict[str, Any] = {"transcript": cleaned}
    if recent_history:
        last_turns = [
            f"{m.get('role')}: {m.get('content', '')[:120]}"
            for m in recent_history[-2:]
        ]
        if last_turns:
            state["recent_context"] = " | ".join(last_turns)

    questions: dict[str, Any] = {}
    if suspicious_babble:
        questions["is_coherent"] = {
            "type": "noul",
            "instructions": "Is `transcript` a direct command or question spoken to a voice assistant?",
        }
        questions["quality"] = {
            "type": "choice",
            "instructions": "How would you classify `transcript`?",
            "criteria": {
                "valid_request": "a clear command, question, or statement to an AI assistant",
                "garbled_babble": "random disconnected phrases, overheard background talk, or speech recognition gibberish",
            },
        }

    if len(candidates) > 1:
        questions["best_candidate"] = {
            "type": "choice",
            "instructions": (
                "Which speech-to-text candidate best represents a grammatically coherent and "
                "sensible request to a macOS AI assistant?"
            ),
            "criteria": candidates,
        }

    t0 = time.monotonic()
    res = laya_engine.predict_sync(state, questions)
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    if not res or "answers" not in res:
        return True, cleaned

    answers = res["answers"]

    if "best_candidate" in answers:
        chosen = answers["best_candidate"].get("choice")
        if chosen and chosen != cleaned:
            log.info("⚡ Laya-MLX STT disambiguated in %.1fms: %r -> %r", elapsed_ms, cleaned, chosen)
            cleaned = chosen

    if "is_coherent" in answers or "quality" in answers:
        p_coherent = float(answers.get("is_coherent", {}).get("noul", 1.0))
        qual_choice = answers.get("quality", {}).get("choice", "valid_request")
        if (p_coherent < 0.30 and qual_choice == "garbled_babble") and (avg_conf is None or avg_conf < 0.62):
            log.info(
                "🛡️ Laya-MLX filtered background babble in %.1fms (p_coherent=%.2f, quality=%s, avg_conf=%s): %r",
                elapsed_ms, p_coherent, qual_choice, f"{avg_conf:.2f}" if avg_conf is not None else "n/a", cleaned,
            )
            return False, ""

    return True, cleaned


async def filter_and_disambiguate(
    raw_text: str,
    avg_conf: Optional[float] = None,
    min_conf: Optional[float] = None,
    words: Optional[list[dict]] = None,
    recent_history: Optional[list[dict]] = None,
) -> tuple[bool, str]:
    """Async wrapper for Laya-MLX STT coherence gating and N-best disambiguation."""
    return await asyncio.to_thread(
        filter_and_disambiguate_sync,
        raw_text,
        avg_conf,
        min_conf,
        words,
        recent_history,
    )


def classify_intent_sync(user_text: str) -> Optional[dict]:
    """
    Use Laya-MLX on-device typed decisions (~11ms) to classify natural-language
    requests that do not match rigid regexes.
    """
    text = (user_text or "").strip()
    if not text or len(text.split()) < 3 or not laya_engine.ready:
        return None

    t_low = text.lower()
    # Quick keyword pre-check: only invoke Laya intent router when the utterance
    # plausibly relates to one of the direct system capabilities.
    trigger_words = (
        "calendar", "schedule", "scheduled", "meeting", "meetings", "appointment", "appointments", "event",
        "delete", "remove", "cancel", "unschedule",
        "screen", "display", "monitor", "looking at", "what is this on",
        "weather", "temperature", "forecast", "outside",
        "mail", "email", "inbox",
        "task", "todo", "to-do", "to do",
        "html", "webpage", "web page", "interactive page", "file on desktop", "file", "dashboard",
    )
    if not any(w in t_low for w in trigger_words):
        return None

    questions = {
        "intent": {
            "type": "choice",
            "instructions": "What is the user asking the assistant to do in `utterance`?",
            "criteria": {
                "check_calendar": "view, list, or check today's calendar schedule, appointments, or events",
                "schedule": "create, book, schedule, or add a new meeting or event onto the calendar",
                "delete_event": "delete, remove, cancel, clear, or unschedule an existing or scheduled meeting or calendar event",
                "delete_file": "delete, remove, trash, or unlink a file, document, or HTML page on Desktop or project directory",
                "describe_screen": "look at, read, or describe what is currently visible on the computer screen or monitor",
                "weather": "check the current weather, temperature, or forecast",
                "check_mail": "check or read unread emails in the inbox",
                "check_tasks": "list or check open to-do tasks",
                "create_file": "create or generate an HTML page, interactive visualization, or file on Desktop",
                "chat": "casual conversation, general knowledge question, or none of the above",
            },
        },
    }

    t0 = time.monotonic()
    res = laya_engine.predict_sync({"utterance": text}, questions)
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    if not res or "answers" not in res:
        return None

    intent_ans = res["answers"].get("intent", {})
    choice = intent_ans.get("choice", "chat")
    probs = intent_ans.get("probabilities", {})
    p_choice = float(probs.get(choice, 0.0))

    # Hard polarity safeguards
    delete_words = {"delete", "remove", "cancel", "unschedule", "clear", "drop", "dismiss"}
    is_file_request = any(w in t_low for w in ("file", "html", "doc", "document", "dashboard", ".py", ".txt", ".json", ".md"))
    if is_file_request and any(w in t_low.split() for w in delete_words):
        choice = "delete_file"
        p_choice = max(p_choice, 0.95)
    else:
        from calendar_access import is_delete_calendar_intent
        if is_delete_calendar_intent(text):
            choice = "delete_event"
            p_choice = max(p_choice, 0.95)

    if choice == "chat" or p_choice < 0.78:
        return None

    log.info(
        "⚡ Laya-MLX intent classified in %.1fms: %s (p=%.3f)",
        elapsed_ms, choice, p_choice,
    )

    if choice == "check_calendar":
        return {"action": "check_calendar", "target": ""}
    if choice == "check_mail":
        return {"action": "check_mail", "target": ""}
    if choice == "check_tasks":
        return {"action": "check_tasks", "target": ""}
    if choice == "describe_screen":
        return {"action": "describe_screen", "target": text}
    if choice == "weather":
        m = re.search(r"\b(?:in|for|at)\s+([a-zA-Z\s]{2,30})$", text.rstrip(".!?"))
        loc = m.group(1).strip() if m else ""
        return {"action": "weather", "target": loc}
    if choice == "schedule":
        return {"action": "schedule", "target": text}
    if choice == "delete_event":
        return {"action": "delete_event", "target": text}
    if choice == "delete_file":
        return {"action": "delete_file", "target": text}
    if choice == "create_file":
        return {"action": "create_file", "target": text}

    return None
