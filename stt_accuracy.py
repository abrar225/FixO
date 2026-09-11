"""
FixO STT Accuracy Layer (Phase 1.4).

Three mechanisms, all local/free:

1. Hotword rescoring — replaces low-confidence STT tokens with known bias
   terms (apps, projects, user name) using edit distance + a consonant-skeleton
   phonetic boost, informed by per-word alternatives from fixo_ear.
2. Learned corrections — persistent wrong->right mappings in SQLite
   (speech_corrections table). Token-level pairs generalize across phrases;
   exact utterance pairs fix recurring misrecognitions verbatim.
3. Confidence gate — classifies utterances by their low-confidence word
   fraction: act / confirm-once / ask-pardon.
"""

from __future__ import annotations

import difflib
import logging
import os
import re
import time
from pathlib import Path
from typing import Callable, Optional

from db import get_connection

log = logging.getLogger("fixo.stt_accuracy")

# ---------------------------------------------------------------------------
# Config

REPLACE_RATIO = float(os.getenv("FIXO_BIAS_RATIO", "0.74"))
MIN_BIAS_LEN = int(os.getenv("FIXO_BIAS_MINLEN", "4"))
BIAS_TERM_MIN_LEN = int(os.getenv("FIXO_BIAS_TERM_MINLEN", "5"))  # proper-noun-like only
WORD_CONF_LOW = float(os.getenv("FIXO_GATE_LOW", "0.45"))
CONFIRM_FRACTION = float(os.getenv("FIXO_GATE_CONFIRM", "0.40"))
PARDON_FRACTION = float(os.getenv("FIXO_GATE_PARDON", "0.70"))
MIN_GATE_WORDS = int(os.getenv("FIXO_GATE_MIN", "4"))

_BIAS_TTL_S = 300.0
_bias_cache: list[str] = []
_bias_loaded_at = 0.0
_bias_provider: Optional[Callable[[], list[str]]] = None
_corrections_cache: dict[str, str] | None = None

_TOKEN_RE = re.compile(r"[A-Za-z0-9']+")


# ---------------------------------------------------------------------------
# Bias terms

def set_bias_provider(provider: Callable[[], list[str]]) -> None:
    """Register a callback that returns current bias terms (apps, projects...)."""
    global _bias_provider
    _bias_provider = provider


def get_bias_terms() -> list[str]:
    global _bias_cache, _bias_loaded_at
    now = time.time()
    if _bias_cache and now - _bias_loaded_at < _BIAS_TTL_S:
        return _bias_cache
    terms: set[str] = set()
    if _bias_provider:
        try:
            # Only proper-noun-like terms (>= BIAS_TERM_MIN_LEN). Short generic
            # aliases ("code", "maps") must never bias rescoring — they mangle
            # ordinary English tokens.
            terms.update(t for t in _bias_provider() if t and len(t) >= BIAS_TERM_MIN_LEN)
        except Exception as e:
            log.debug("bias provider failed: %s", e)
    _bias_cache = sorted(terms)
    _bias_loaded_at = now
    return _bias_cache


def invalidate_bias_cache() -> None:
    global _bias_loaded_at
    _bias_loaded_at = 0.0


# ---------------------------------------------------------------------------
# Hotword rescoring

def _skeleton(word: str) -> str:
    """Consonant-skeleton phonetic key (vowels stripped, deduped)."""
    w = re.sub(r"[aeiouy]", "", word.lower())
    out = ""
    for ch in w:
        if not out or out[-1] != ch:
            out += ch
    return out


def _similarity(a: str, b: str) -> float:
    a, b = a.lower().strip(".,!?;:'\""), b.lower().strip(".,!?;:'\"")
    if not a or not b:
        return 0.0
    r = difflib.SequenceMatcher(None, a, b).ratio()
    if a == b:
        return 1.0
    if _skeleton(a) == _skeleton(b):
        r = max(r, 0.85)
    return r


def rescore_utterance(words: list[dict], bias_terms: Optional[list[str]] = None) -> dict:
    """Replace low-confidence tokens with bias terms when strongly similar.

    words: utterance_end['words'] entries (text, conf, alts).
    Returns {"text": ..., "fixes": [{"from":..., "to":..., "ratio":...}]}.
    """
    if bias_terms is None:
        bias_terms = get_bias_terms()
    bias_lows = [(b, b.lower()) for b in bias_terms]
    if not bias_lows or not words:
        return {"text": "".join(w.get("text", "") for w in words), "fixes": []}

    fixes: list[dict] = []
    pieces: list[str] = []
    for w in words:
        chunk = w.get("text", "")
        conf = w.get("conf")
        conf = float(conf) if conf is not None else 1.0
        tokens = re.split(r"(\s+)", chunk)
        rebuilt: list[str] = []
        for tok in tokens:
            if not tok.strip():
                rebuilt.append(tok)
                continue
            core = tok.strip(".,!?;:'\"")
            if not core or not _TOKEN_RE.fullmatch(core):
                rebuilt.append(tok)
                continue
            core_l = core.lower()
            # already a known bias term?
            if any(core_l == bl for _, bl in bias_lows):
                rebuilt.append(tok)
                continue
            if conf >= 0.80 and len(core) >= MIN_BIAS_LEN:
                rebuilt.append(tok)  # high confidence — never touch
                continue
            orig_best = max((_similarity(core, bl) for _, bl in bias_lows), default=0.0)
            best = None
            for b, bl in bias_lows:
                r = _similarity(core, bl)
                if r >= REPLACE_RATIO and (best is None or r > best["ratio"]):
                    best = {"from": core, "to": b, "ratio": round(r, 3)}
            # Second chance: chunk alternatives — ONLY safe when the chunk is a
            # single token (1:1 alignment). For multi-token chunks, alternatives
            # cannot be aligned to positions and mangle valid words.
            if best is None and conf < 0.80 and len(_TOKEN_RE.findall(chunk)) == 1:
                for alt in w.get("alts", []):
                    if alt == chunk:
                        continue
                    for alt_tok in _TOKEN_RE.findall(alt):
                        for b, bl in bias_lows:
                            r = _similarity(alt_tok, bl)
                            # must be a DECISIVE improvement over what was heard
                            if r >= REPLACE_RATIO and r > orig_best + 0.1 and \
                               (best is None or r > best["ratio"]):
                                best = {"from": core, "to": b, "ratio": round(r, 3)}
            if best:
                fixes.append(best)
                rebuilt.append(tok.replace(best["from"], best["to"]))
            else:
                rebuilt.append(tok)
        pieces.append("".join(rebuilt))

    return {"text": "".join(pieces), "fixes": fixes}


# ---------------------------------------------------------------------------
# Learned corrections (SQLite, data/jarvis.db)

def _ensure_table(conn) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS speech_corrections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            wrong TEXT NOT NULL UNIQUE,
            right TEXT NOT NULL,
            is_token INTEGER NOT NULL DEFAULT 1,
            count INTEGER NOT NULL DEFAULT 1,
            updated_at REAL NOT NULL
        )
        """
    )
    conn.commit()


def record_correction(wrong: str, right: str) -> bool:
    """Persist a wrong->right mapping (token-level when possible)."""
    wrong, right = (wrong or "").strip().lower(), (right or "").strip().lower()
    if not wrong or not right or wrong == right:
        return False
    is_token = 1 if len(wrong.split()) == 1 and len(right.split()) == 1 else 0
    conn = get_connection()
    try:
        _ensure_table(conn)
        conn.execute(
            """
            INSERT INTO speech_corrections (wrong, right, is_token, count, updated_at)
            VALUES (?, ?, ?, 1, ?)
            ON CONFLICT(wrong) DO UPDATE SET
                right = excluded.right, count = count + 1, updated_at = excluded.updated_at
            """,
            (wrong, right, is_token, time.time()),
        )
        conn.commit()
    finally:
        conn.close()
    global _corrections_cache
    _corrections_cache = None
    log.info("Correction learned: %r -> %r (token=%s)", wrong, right, bool(is_token))
    return True


def load_corrections() -> dict[str, str]:
    global _corrections_cache
    if _corrections_cache is not None:
        return _corrections_cache
    out: dict[str, str] = {}
    try:
        conn = get_connection()
        try:
            _ensure_table(conn)
            for row in conn.execute("SELECT wrong, right FROM speech_corrections"):
                out[row["wrong"]] = row["right"]
        finally:
            conn.close()
    except Exception as e:
        log.warning("corrections load failed: %s", e)
    _corrections_cache = out
    return out


_TOKEN_BOUNDARY = re.compile(r"\b({})\b")


def apply_corrections(text: str) -> str:
    """Apply learned corrections: exact utterance pairs first, then tokens."""
    if not text:
        return text
    corr = load_corrections()
    if not corr:
        return text
    exact = corr.get(text.lower().strip())
    if exact and len(exact.split()) > 1:
        return exact
    out = text
    for wrong, right in corr.items():
        if len(wrong.split()) == 1 and len(right.split()) == 1:
            out = re.sub(rf"\b{re.escape(wrong)}\b", right, out, flags=re.IGNORECASE)
    return out


def extract_token_correction(wrong: str, right: str) -> tuple[str, str] | None:
    """If wrong/right differ by a single token substitution, return (w, r)."""
    wt, rt = wrong.lower().split(), right.lower().split()
    if len(wt) != len(rt):
        return None
    diffs = [(w, r) for w, r in zip(wt, rt) if w != r]
    if len(diffs) == 1:
        return diffs[0]
    return None


# ---------------------------------------------------------------------------
# Confidence gate + confirmation parsing

def confidence_gate_decision(words: list[dict]) -> str:
    """'act' | 'confirm' | 'pardon' from the low-confidence word fraction."""
    confs = [float(w["conf"]) for w in words if w.get("conf") is not None]
    if len(confs) < MIN_GATE_WORDS:
        return "act"
    low = sum(1 for c in confs if c < WORD_CONF_LOW) / len(confs)
    if low > PARDON_FRACTION:
        return "pardon"
    if low > CONFIRM_FRACTION:
        return "confirm"
    return "act"


_AFFIRM = {"yes", "yeah", "yep", "correct", "right", "affirmative", "sure", "exactly", "that's right"}
_NEGATE = {"no", "nope", "wrong", "negative", "incorrect", "not quite", "i said", "no i said", "no, i said"}


def parse_confirmation(text: str) -> tuple[str, str]:
    """Interpret a reply to 'Did you say X, sir?'.

    Returns ("yes", "") | ("no", "") | ("correct", new_text) | ("none", "").
    """
    t = re.sub(r"[,.!?;:]", " ", (text or "").strip()).lower()
    t = re.sub(r"\s+", " ", t).strip()
    if not t:
        return ("none", "")
    for a in _AFFIRM:
        if t == a:
            return ("yes", "")
    stripped = t
    # longest prefixes first; strip only on word boundaries so "nope" != "no pe"
    for neg in ("no i said", "i said", "no"):
        if stripped == neg:
            return ("no", "")
        if stripped.startswith(neg + " "):
            rest = stripped[len(neg):].strip(" ,")
            if rest:
                return ("correct", rest)
            return ("no", "")
    if t in _NEGATE:
        return ("no", "")
    return ("none", "")
