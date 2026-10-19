"""
Per-turn telemetry for the native daemon.

FixO's whole debugging history used to live in the monolith it was migrated out
of, and the native daemon recorded nothing at all: 19 spoken turns left
chat_messages at exactly the same row count. That makes every "why did it say
that" unfalsifiable, so this module writes one row per turn from the daemon.

Deliberate choices:
* A new table, not new columns on chat_messages. Nothing here can corrupt or
  migrate a table the rest of the app reads.
* Never raises. A logging failure must not cost the user an answer — but it
  does get logged, because silent logging failures are how this gap happened.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Optional

from app.db.connection import get_connection

log = logging.getLogger("fixo.telemetry")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS turn_telemetry (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ts            REAL NOT NULL,
    session_id    TEXT DEFAULT '',
    utterance     TEXT NOT NULL,
    tier          TEXT NOT NULL,          -- regex | laya | gev | cloud | local | none
    model         TEXT DEFAULT '',
    action        TEXT DEFAULT '',        -- the action that actually ran, if any
    action_json   TEXT DEFAULT '',
    reply         TEXT DEFAULT '',
    outcome       TEXT DEFAULT '',        -- executed_ok | refused | failed | no_action
    ttft_ms       REAL DEFAULT 0,         -- first token back
    first_audio_ms REAL DEFAULT 0,        -- first spoken syllable; what the user hears as speed
    total_ms      REAL DEFAULT 0,
    tokens_per_sec REAL DEFAULT 0,
    detail        TEXT DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_turn_ts ON turn_telemetry(ts);
CREATE INDEX IF NOT EXISTS idx_turn_tier ON turn_telemetry(tier);
"""


def ensure_table() -> None:
    try:
        conn = get_connection()
        conn.executescript(_SCHEMA)
        conn.commit()
        conn.close()
    except Exception as exc:
        log.warning("telemetry table unavailable: %s", exc)


def record_turn(**fields: Any) -> None:
    """Insert one turn. Every key is optional except `utterance` and `tier`."""
    try:
        row = {"ts": time.time(), **fields}
        cols = ", ".join(row)
        marks = ", ".join("?" * len(row))
        conn = get_connection()
        conn.execute(f"INSERT INTO turn_telemetry ({cols}) VALUES ({marks})",
                     [json.dumps(v) if isinstance(v, (dict, list)) else v for v in row.values()])
        conn.commit()
        conn.close()
    except Exception as exc:
        log.warning("telemetry write failed: %s", exc)


def recent_turns(limit: int = 20) -> list[dict]:
    """Newest first. For /api/status and for any human reading the DB directly."""
    try:
        conn = get_connection()
        rows = conn.execute(
            "SELECT * FROM turn_telemetry ORDER BY ts DESC LIMIT ?", (int(limit),)
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]
    except Exception as exc:
        log.warning("telemetry read failed: %s", exc)
        return []


def tier_counts(limit: int = 500) -> dict[str, int]:
    """Which tier actually answered recently — the number the whole plan is judged on."""
    try:
        conn = get_connection()
        rows = conn.execute(
            "SELECT tier, COUNT(*) n FROM (SELECT tier FROM turn_telemetry "
            "ORDER BY ts DESC LIMIT ?) GROUP BY tier", (int(limit),)
        ).fetchall()
        conn.close()
        return {r["tier"]: r["n"] for r in rows}
    except Exception:
        return {}
