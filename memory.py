"""
JARVIS Memory & Planning — persistent context, tasks, notes, and smart routing.

Three systems:
1. Memory — facts, preferences, project context JARVIS learns from conversations
2. Tasks — to-do items with priority, due dates, project association
3. Notes — freeform context tied to projects, people, or topics

Everything stored in SQLite. Relevant memories injected into every LLM call
so JARVIS gets smarter over time.
"""

import json
import logging
import re
import sqlite3
import time
from datetime import datetime, timedelta
from pathlib import Path

from db import DB_PATH, get_connection

log = logging.getLogger("fixo.memory")


def _get_db() -> sqlite3.Connection:
    return get_connection(DB_PATH)


def init_db():
    """Create tables if they don't exist."""
    conn = _get_db()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            type TEXT NOT NULL,          -- 'fact', 'preference', 'project', 'person', 'decision'
            content TEXT NOT NULL,
            source TEXT DEFAULT '',      -- what conversation/context it came from
            importance INTEGER DEFAULT 5, -- 1-10, higher = more important
            created_at REAL NOT NULL,
            last_accessed REAL,
            access_count INTEGER DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            description TEXT DEFAULT '',
            priority TEXT DEFAULT 'medium', -- 'high', 'medium', 'low'
            status TEXT DEFAULT 'open',     -- 'open', 'in_progress', 'done', 'cancelled'
            due_date TEXT,                  -- ISO date string
            due_time TEXT,                  -- HH:MM
            project TEXT DEFAULT '',
            tags TEXT DEFAULT '[]',         -- JSON array
            notes TEXT DEFAULT '',
            created_at REAL NOT NULL,
            completed_at REAL
        );

        CREATE TABLE IF NOT EXISTS notes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT DEFAULT '',
            content TEXT NOT NULL,
            topic TEXT DEFAULT '',       -- project name, person, or topic
            tags TEXT DEFAULT '[]',      -- JSON array
            created_at REAL NOT NULL,
            updated_at REAL
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
            content, type, source,
            content='memories', content_rowid='id'
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS task_fts USING fts5(
            title, description, project, notes,
            content='tasks', content_rowid='id'
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS note_fts USING fts5(
            title, content, topic,
            content='notes', content_rowid='id'
        );
    """)
    conn.close()
    log.info("Memory database initialized")


# ---------------------------------------------------------------------------
# Memories — facts JARVIS learns
# ---------------------------------------------------------------------------

def remember(content: str, mem_type: str = "fact", source: str = "", importance: int = 5) -> int:
    """Store a memory. Returns the memory ID."""
    conn = _get_db()
    cur = conn.execute(
        "INSERT INTO memories (type, content, source, importance, created_at) VALUES (?, ?, ?, ?, ?)",
        (mem_type, content, source, importance, time.time())
    )
    mem_id = cur.lastrowid
    # Update FTS
    conn.execute(
        "INSERT INTO memory_fts (rowid, content, type, source) VALUES (?, ?, ?, ?)",
        (mem_id, content, mem_type, source)
    )
    conn.commit()
    conn.close()
    log.info(f"Stored memory [{mem_type}]: {content[:60]}")
    return mem_id


def _sanitize_fts_query(query: str) -> str:
    """Clean a query string for FTS5 — remove special characters that break it."""
    # Remove apostrophes, quotes, and FTS operators
    cleaned = query.replace("'", "").replace('"', "").replace("*", "").replace("-", " ")
    # Take meaningful words only
    words = [w for w in cleaned.split() if len(w) > 2]
    if not words:
        return ""
    # Join with OR for broader matching
    return " OR ".join(words[:5])


# Recency is worth a full point at the moment of saving and fades to nothing
# after a month. Linear, because SQLite has no exp() unless the math extension
# is compiled in, and this must be decided in the query.
RECENCY_WINDOW_S = 30 * 24 * 3600.0
# Importance is 1-10 in the schema; scaled to a point so it nudges rather than
# dominates a real topical match.
IMPORTANCE_WEIGHT = 0.1


def recall(query: str, limit: int = 5) -> list[dict]:
    """
    Search memories by relevance, with weight for what matters and what is new.

    Ordering by BM25 rank alone buries a memory saved ten seconds ago under
    twenty older ones that match the same words equally well — and because the
    ranking is a tie, the database returns them oldest-first, so the new one is
    not merely ranked low, it never reaches the caller at all. Being told
    something is itself a reason to surface it, so relevance, stored importance
    and recency are combined *inside* the query, before the limit is applied.
    """
    fts_query = _sanitize_fts_query(query)
    if not fts_query:
        return []
    conn = _get_db()
    now = time.time()
    try:
        results = conn.execute("""
            SELECT m.id, m.type, m.content, m.importance, m.created_at, m.access_count,
                   (-f.rank + m.importance * ?
                    + MAX(0.0, 1.0 - (? - m.created_at) / ?)) AS score
            FROM memory_fts f
            JOIN memories m ON f.rowid = m.id
            WHERE memory_fts MATCH ?
            ORDER BY score DESC
            LIMIT ?
        """, (IMPORTANCE_WEIGHT, now, RECENCY_WINDOW_S, fts_query, limit)).fetchall()
    except Exception:
        results = []

    # Update access counts
    for r in results:
        conn.execute(
            "UPDATE memories SET last_accessed = ?, access_count = access_count + 1 WHERE id = ?",
            (time.time(), r["id"])
        )
    conn.commit()
    conn.close()
    return [dict(r) for r in results]


def get_recent_memories(limit: int = 10) -> list[dict]:
    """Get most recent memories."""
    conn = _get_db()
    results = conn.execute(
        "SELECT * FROM memories ORDER BY created_at DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in results]


def memories_of_type(mem_type: str, limit: int = 3) -> list[dict]:
    """Newest memories of one type. Used to recall research the voice already did."""
    conn = _get_db()
    results = conn.execute(
        "SELECT * FROM memories WHERE type = ? ORDER BY created_at DESC LIMIT ?",
        (mem_type, int(limit)),
    ).fetchall()
    conn.close()
    return [dict(r) for r in results]


def get_important_memories(limit: int = 10) -> list[dict]:
    """Get highest importance memories."""
    conn = _get_db()
    results = conn.execute(
        "SELECT * FROM memories ORDER BY importance DESC, access_count DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in results]


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------

def create_task(title: str, description: str = "", priority: str = "medium",
                due_date: str = "", due_time: str = "", project: str = "",
                tags: list[str] = None) -> int:
    """Create a task. Returns task ID."""
    conn = _get_db()
    cur = conn.execute(
        """INSERT INTO tasks (title, description, priority, due_date, due_time,
           project, tags, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (title, description, priority, due_date, due_time,
         project, json.dumps(tags or []), time.time())
    )
    task_id = cur.lastrowid
    conn.execute(
        "INSERT INTO task_fts (rowid, title, description, project, notes) VALUES (?, ?, ?, ?, ?)",
        (task_id, title, description, project, "")
    )
    conn.commit()
    conn.close()
    log.info(f"Created task [{priority}]: {title}")
    return task_id


def get_open_tasks(project: str = None) -> list[dict]:
    """Get all open/in-progress tasks, optionally filtered by project."""
    for attempt in range(2):
        try:
            conn = _get_db()
            if project:
                results = conn.execute(
                    "SELECT * FROM tasks WHERE status IN ('open','in_progress') AND project LIKE ? ORDER BY "
                    "CASE priority WHEN 'high' THEN 1 WHEN 'medium' THEN 2 ELSE 3 END, due_date",
                    (f"%{project}%",)
                ).fetchall()
            else:
                results = conn.execute(
                    "SELECT * FROM tasks WHERE status IN ('open','in_progress') ORDER BY "
                    "CASE priority WHEN 'high' THEN 1 WHEN 'medium' THEN 2 ELSE 3 END, due_date"
                ).fetchall()
            conn.close()
            return [dict(r) for r in results]
        except sqlite3.OperationalError:
            init_db()
    return []


def get_goal_progress(project: str) -> dict:
    """Phase 4.3b: open/total task counts for a project's goal tracking.

    A 'goal' is the set of tasks carrying the project name; progress is the
    done fraction. Returns {project, total, done, open, percent, next_due}.
    """
    conn = _get_db()
    rows = conn.execute(
        "SELECT status, due_date, title FROM tasks WHERE project LIKE ? "
        "AND status != 'cancelled'",
        (f"%{project}%",)
    ).fetchall()
    conn.close()
    total = len(rows)
    done = sum(1 for r in rows if r["status"] == "done")
    open_rows = [r for r in rows if r["status"] in ("open", "in_progress")]
    next_due = next((r["due_date"] for r in
                     sorted(open_rows, key=lambda x: x["due_date"] or "9999")
                     if r["due_date"]), None)
    return {"project": project, "total": total, "done": done,
            "open": len(open_rows),
            "percent": round(100 * done / total) if total else 0,
            "next_due": next_due}


def get_tasks_for_date(date_str: str) -> list[dict]:
    """Get tasks due on a specific date (YYYY-MM-DD)."""
    conn = _get_db()
    results = conn.execute(
        "SELECT * FROM tasks WHERE due_date = ? AND status != 'cancelled' ORDER BY "
        "CASE priority WHEN 'high' THEN 1 WHEN 'medium' THEN 2 ELSE 3 END, due_time",
        (date_str,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in results]


def complete_task(task_id: int):
    """Mark a task as done."""
    conn = _get_db()
    conn.execute(
        "UPDATE tasks SET status = 'done', completed_at = ? WHERE id = ?",
        (time.time(), task_id)
    )
    conn.commit()
    conn.close()


def search_tasks(query: str, limit: int = 10) -> list[dict]:
    """Search tasks by text."""
    fts_query = _sanitize_fts_query(query)
    if not fts_query:
        return []
    conn = _get_db()
    try:
        results = conn.execute("""
            SELECT t.* FROM task_fts f
            JOIN tasks t ON f.rowid = t.id
            WHERE task_fts MATCH ?
            ORDER BY rank LIMIT ?
        """, (fts_query, limit)).fetchall()
    except Exception:
        results = []
    conn.close()
    return [dict(r) for r in results]


# ---------------------------------------------------------------------------
# Notes
# ---------------------------------------------------------------------------

def create_note(content: str, title: str = "", topic: str = "", tags: list[str] = None) -> int:
    """Create a note. Returns note ID."""
    conn = _get_db()
    now = time.time()
    cur = conn.execute(
        "INSERT INTO notes (title, content, topic, tags, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
        (title, content, topic, json.dumps(tags or []), now, now)
    )
    note_id = cur.lastrowid
    conn.execute(
        "INSERT INTO note_fts (rowid, title, content, topic) VALUES (?, ?, ?, ?)",
        (note_id, title, content, topic)
    )
    conn.commit()
    conn.close()
    log.info(f"Created note: {title or content[:40]}")
    return note_id


def search_notes(query: str, limit: int = 10) -> list[dict]:
    """Search notes by text."""
    fts_query = _sanitize_fts_query(query)
    if not fts_query:
        return []
    conn = _get_db()
    try:
        results = conn.execute("""
            SELECT n.* FROM note_fts f
            JOIN notes n ON f.rowid = n.id
            WHERE note_fts MATCH ?
            ORDER BY rank LIMIT ?
        """, (fts_query, limit)).fetchall()
    except Exception:
        results = []
    conn.close()
    return [dict(r) for r in results]


def get_notes_by_topic(topic: str) -> list[dict]:
    """Get all notes for a topic/project."""
    conn = _get_db()
    results = conn.execute(
        "SELECT * FROM notes WHERE topic LIKE ? ORDER BY updated_at DESC",
        (f"%{topic}%",)
    ).fetchall()
    conn.close()
    return [dict(r) for r in results]


# ---------------------------------------------------------------------------
# Context Builder — smart context for LLM calls
# ---------------------------------------------------------------------------

def latest_outcome_for(user_message: str) -> str:
    """
    The newest outcome that shares a word with this utterance.

    Read from the memories table itself. A brand-new row is visible here even
    when the full-text index has not been queried yet.
    """
    words = [w.lower() for w in re.findall(r"[A-Za-z0-9]{4,}", user_message or "")]
    if not words:
        return ""
    try:
        conn = _get_db()
        row = conn.execute(
            "SELECT content FROM memories WHERE type = 'outcome' "
            "ORDER BY created_at DESC, id DESC LIMIT 1"
        ).fetchone()
        conn.close()
    except Exception:
        return ""
    if not row:
        return ""
    content = row["content"] or ""
    lowered = content.lower()
    if not any(word in lowered for word in words):
        return ""
    return content


def build_memory_context(user_message: str) -> str:
    """Build relevant context from memories, tasks, and notes for the LLM.

    Searches for relevant memories based on what the user is talking about.
    Fast — runs FTS queries, no heavy computation.
    """
    parts = []

    # Always include: open high-priority tasks
    high_tasks = [t for t in get_open_tasks() if t["priority"] == "high"]
    if high_tasks:
        task_lines = [f"  - [{t['priority']}] {t['title']}" +
                      (f" (due {t['due_date']})" if t["due_date"] else "")
                      for t in high_tasks[:5]]
        parts.append("HIGH PRIORITY TASKS:\n" + "\n".join(task_lines))

    # Search memories relevant to what user is saying
    if len(user_message) > 5:
        relevant = recall(user_message, limit=3)
        if relevant:
            mem_lines = [f"  - [{m['type']}] {m['content']}" for m in relevant]
            parts.append("RELEVANT MEMORIES:\n" + "\n".join(mem_lines))

    # Recent important memories (always available)
    important = get_important_memories(limit=3)
    if important:
        imp_lines = [f"  - {m['content']}" for m in important
                     if not any(m["content"] == r["content"] for r in (relevant if 'relevant' in dir() else []))]
        if imp_lines:
            parts.append("KEY FACTS:\n" + "\n".join(imp_lines[:3]))

    # Direct row read, so the next utterance can see an outcome saved on the
    # previous turn without waiting on the full-text index.
    latest = latest_outcome_for(user_message)
    if latest:
        parts.append("LATEST OUTCOME:\n  - " + latest)

    return "\n\n".join(parts) if parts else ""


def format_tasks_for_voice(tasks: list[dict]) -> str:
    """Format tasks for voice response."""
    if not tasks:
        return "No tasks on the list, sir."
    count = len(tasks)
    high = [t for t in tasks if t["priority"] == "high"]
    if count == 1:
        t = tasks[0]
        return f"One task: {t['title']}." + (f" Due {t['due_date']}." if t["due_date"] else "")
    result = f"You have {count} open tasks."
    if high:
        result += f" {len(high)} are high priority."
    top = tasks[:3]
    for t in top:
        result += f" {t['title']}."
    if count > 3:
        result += f" And {count - 3} more."
    return result


def format_plan_for_voice(tasks: list[dict], events: list[dict]) -> str:
    """Format a day plan combining tasks and calendar events."""
    if not tasks and not events:
        return "Your day looks clear, sir. No events or tasks scheduled."

    parts = []
    if events:
        parts.append(f"{len(events)} events on the calendar")
    if tasks:
        high = [t for t in tasks if t["priority"] == "high"]
        parts.append(f"{len(tasks)} tasks" + (f", {len(high)} high priority" if high else ""))

    result = f"For tomorrow: {', '.join(parts)}. "

    # List events first
    if events:
        for e in events[:3]:
            result += f"{e.get('start', '')} {e['title']}. "

    # Then high priority tasks
    if tasks:
        for t in [t for t in tasks if t["priority"] == "high"][:2]:
            result += f"Priority: {t['title']}. "

    result += "Shall I adjust anything?"
    return result


# ---------------------------------------------------------------------------
# Memory extraction — learn from conversations
# ---------------------------------------------------------------------------

_MEMORY_CUES = (
    "remember that",
    "keep in mind that",
    "my name is",
    "my email is",
    "i prefer",
    "always use",
    "never use",
)

_CORRECTION_PHRASES = (
    "no, i said",
    "i meant",
    "that's wrong",
    "that is wrong",
)

# A result that is a refusal or an outage is not something the next turn should
# treat as a fact that happened.
_OUTCOME_SKIP = (
    "without inventing",
    "not reachable",
    "not wired",
    "did not work",
    "could not",
    "failed",
)


def store_explicit_cue(user_text: str) -> str:
    """
    The rule half of memory extraction. Explicit phrases only, no model call.

    Returns the stored clause, or "" when the sentence did not ask to be kept.
    """
    if not user_text or len(user_text) < 15:
        return ""
    lower = user_text.lower()
    for cue in _MEMORY_CUES:
        if cue not in lower:
            continue
        fact = user_text[lower.find(cue):].strip()
        if len(fact) <= 5:
            continue
        remember(
            content=fact,
            mem_type="preference" if "prefer" in cue or "use" in cue else "fact",
            source=user_text[:50],
            importance=8,
        )
        return fact
    return ""


def _is_correction(text: str) -> bool:
    folded = (text or "").lower().replace("\u2019", "'")
    return any(phrase in folded for phrase in _CORRECTION_PHRASES)


def _one_sentence(text: str) -> str:
    flat = " ".join((text or "").split())
    for mark in (". ", "? ", "! "):
        if mark in flat:
            return (flat.split(mark, 1)[0] + mark.strip()).strip()
    return flat


def record_turn_outcome(user_text: str, steps: list | None = None, corrections: str = "", outcome: str = "") -> None:
    """
    Remember an explicit cue, one real result, or a correction.

    The model extractor stays unused. Chat and refusals do not grow the table.
    """
    try:
        init_db()
        steps = list(steps or [])
        already_remembered = any(
            (step.get("action") == "remember" and step.get("status") == "done")
            for step in steps
        )
        if not already_remembered:
            store_explicit_cue(user_text)

        correction = (corrections or "").strip()
        if not correction and _is_correction(user_text):
            correction = (user_text or "").strip()
        if correction:
            remember(
                content=correction,
                mem_type="correction",
                source="correction",
                importance=8,
            )

        if outcome in {"refused", "failed", "no_action"}:
            return
        done = [
            step for step in steps
            if step.get("status") == "done" and step.get("action")
        ]
        if not done:
            return
        results = " ".join((step.get("result") or "") for step in done).lower()
        if any(phrase in results for phrase in _OUTCOME_SKIP):
            return
        did = "; ".join(
            f"{step.get('action') or ''} {step.get('target') or ''}".strip()
            for step in done
        )
        content = f"Asked: {user_text}. Did: {did}. Result: {_one_sentence(done[-1].get('result') or '')}"
        remember(
            content=content[:300],
            mem_type="outcome",
            source="turn",
            importance=6,
        )
    except Exception as exc:
        log.warning("Turn outcome was not stored: %s", exc)


async def extract_memories(user_text: str, jarvis_response: str, brain) -> list[str]:
    """After a conversation turn, extract any facts worth remembering."""
    if not user_text or len(user_text) < 15:
        return []

    # The rule portion runs on its own from the turn runner. This function is
    # not called from there: its model branch filled memory with junk.
    fact = store_explicit_cue(user_text)
    if fact:
        return [fact]

    # If running in local brain mode, skip background LLM extraction to keep Ollama responsive
    from app.core.config import settings
    if settings.use_local_brain or not settings.use_omniroute or not brain:
        return []

    try:
        response = await brain.generate(
            model=settings.vision_model,
            max_tokens=200,
            system=(
                "Extract facts worth remembering from this conversation. "
                "Only extract CONCRETE facts: preferences, decisions, names, dates, plans, goals. "
                "NOT opinions, greetings, or casual chat. "
                "Return JSON array of objects: [{\"type\": \"fact|preference|project|person|decision\", \"content\": \"...\", \"importance\": 1-10}] "
                "Return [] if nothing worth remembering. Be very selective."
            ),
            messages=[{"role": "user", "content": f"User: {user_text}\nJARVIS: {jarvis_response}"}],
        )

        text = response.choices[0].message.content.strip()
        if text.startswith("["):
            items = json.loads(text)
            stored = []
            for item in items:
                if isinstance(item, dict) and "content" in item:
                    remember(
                        content=item["content"],
                        mem_type=item.get("type", "fact"),
                        source=user_text[:50],
                        importance=item.get("importance", 5),
                    )
                    stored.append(item["content"])
            return stored
    except Exception as e:
        log.debug(f"Memory extraction failed: {e}")

    return []


# Initialize on import
init_db()
