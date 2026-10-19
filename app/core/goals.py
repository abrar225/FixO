"""
A voice goal that outlives the utterance it started in.

These tables are new on purpose. The old planner tables are a stale backlog
and this module never reads or writes them. A failure here is logged and
swallowed: losing a goal must not cost the user the answer they just heard.
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Optional

from app.db.connection import get_connection

log = logging.getLogger("fixo.goals")

# Fifteen minutes, then an unfinished goal is no longer something "yes" can hit.
GOAL_TTL_S = 15 * 60
# A delete question expires faster. "Yes" a minute later must not remove an event.
CONFIRM_TTL_S = 60

_OPEN = ("active", "waiting_confirm", "waiting_slot")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS voice_goals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    utterance TEXT NOT NULL,
    status TEXT NOT NULL,
    summary TEXT DEFAULT '',
    pending_json TEXT DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS voice_goal_steps (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    goal_id INTEGER NOT NULL,
    sequence_index INTEGER NOT NULL,
    action TEXT NOT NULL,
    target TEXT DEFAULT '',
    status TEXT NOT NULL,
    result TEXT DEFAULT '',
    created_at REAL NOT NULL
);
"""

_YES = {"yes", "yeah", "go ahead", "do it", "confirm"}
_NO = {"no", "cancel", "stop", "never mind"}
_REST = {"the rest", "do the rest", "carry on"}
_CHOICE = {
    "the cheaper one": "cheaper",
    "the second one": "second",
    "the first one": "first",
}
_CITY_PAIR = re.compile(
    r"^(?:from\s+)?([A-Za-z][A-Za-z .'-]{1,40}?)\s+to\s+([A-Za-z][A-Za-z .'-]{1,40})$",
    re.IGNORECASE,
)
_NUMBERED = re.compile(r"^\s*(\d+)\s*[.)]\s+(.+?)\s*$")
_PRICE = re.compile(r"(?:₹|rs\.?|inr|\$)\s*([0-9][0-9,]*)", re.IGNORECASE)


def ensure_table() -> None:
    try:
        conn = get_connection()
        conn.executescript(_SCHEMA)
        conn.commit()
        conn.close()
    except Exception as exc:
        log.warning("voice goal table unavailable: %s", exc)


def _norm(text: str) -> str:
    return " ".join((text or "").lower().split()).rstrip(".!?")


def _loads(raw: str) -> dict:
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def start_goal(
    utterance: str,
    summary: str = "",
    status: str = "active",
    pending_json: str = "",
) -> int:
    """Open one goal and retire any other open one. Returns 0 when the write fails."""
    try:
        ensure_table()
        now = time.time()
        conn = get_connection()
        conn.execute(
            "UPDATE voice_goals SET status = 'abandoned', updated_at = ? "
            "WHERE status IN ('active', 'waiting_confirm', 'waiting_slot')",
            (now,),
        )
        cur = conn.execute(
            "INSERT INTO voice_goals (utterance, status, summary, pending_json, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (utterance or "", status, summary or utterance or "", pending_json or "", now, now),
        )
        goal_id = int(cur.lastrowid or 0)
        conn.commit()
        conn.close()
        return goal_id
    except Exception as exc:
        log.warning("voice goal start failed: %s", exc)
        return 0


def add_step(
    goal_id: int,
    action: str,
    target: str = "",
    status: str = "pending",
    result: str = "",
    sequence_index: Optional[int] = None,
) -> int:
    try:
        if not goal_id:
            return 0
        ensure_table()
        conn = get_connection()
        if sequence_index is None:
            row = conn.execute(
                "SELECT COALESCE(MAX(sequence_index), -1) + 1 AS n FROM voice_goal_steps WHERE goal_id = ?",
                (int(goal_id),),
            ).fetchone()
            sequence_index = int(row["n"]) if row else 0
        now = time.time()
        cur = conn.execute(
            "INSERT INTO voice_goal_steps "
            "(goal_id, sequence_index, action, target, status, result, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (int(goal_id), int(sequence_index), action, target or "", status, result or "", now),
        )
        conn.execute("UPDATE voice_goals SET updated_at = ? WHERE id = ?", (now, int(goal_id)))
        step_id = int(cur.lastrowid or 0)
        conn.commit()
        conn.close()
        return step_id
    except Exception as exc:
        log.warning("voice goal step failed: %s", exc)
        return 0


def steps_of(goal_id: int) -> list[dict]:
    try:
        if not goal_id:
            return []
        ensure_table()
        conn = get_connection()
        rows = conn.execute(
            "SELECT * FROM voice_goal_steps WHERE goal_id = ? ORDER BY sequence_index ASC, id ASC",
            (int(goal_id),),
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]
    except Exception as exc:
        log.warning("voice goal steps unreadable: %s", exc)
        return []


def _touch(conn, goal_id: int, now: float) -> None:
    conn.execute("UPDATE voice_goals SET updated_at = ? WHERE id = ?", (now, int(goal_id)))


def complete_goal(goal_id: int) -> None:
    try:
        if not goal_id:
            return
        ensure_table()
        now = time.time()
        conn = get_connection()
        conn.execute(
            "UPDATE voice_goals SET status = 'done', pending_json = '', updated_at = ? WHERE id = ?",
            (now, int(goal_id)),
        )
        conn.commit()
        conn.close()
    except Exception as exc:
        log.warning("voice goal complete failed: %s", exc)


def abandon_goal(goal_id: int) -> None:
    try:
        if not goal_id:
            return
        ensure_table()
        now = time.time()
        conn = get_connection()
        conn.execute(
            "UPDATE voice_goals SET status = 'abandoned', pending_json = '', updated_at = ? WHERE id = ?",
            (now, int(goal_id)),
        )
        conn.commit()
        conn.close()
    except Exception as exc:
        log.warning("voice goal abandon failed: %s", exc)


def set_pending(
    status: str,
    action: str,
    target: str = "",
    utterance: str = "",
    summary: str = "",
) -> int:
    """Point the open goal at one action the next utterance can confirm or fill."""
    try:
        payload = json.dumps({"action": action, "target": target or ""})
        goal = active_goal()
        now = time.time()
        if goal is None:
            return start_goal(utterance or summary or action, summary or utterance or action, status, payload)
        ensure_table()
        conn = get_connection()
        conn.execute(
            "UPDATE voice_goals SET status = ?, pending_json = ?, summary = ?, utterance = ?, updated_at = ? "
            "WHERE id = ?",
            (
                status,
                payload,
                summary or goal.get("summary") or utterance,
                utterance or goal.get("utterance") or "",
                now,
                int(goal["id"]),
            ),
        )
        conn.commit()
        conn.close()
        return int(goal["id"])
    except Exception as exc:
        log.warning("voice goal pending failed: %s", exc)
        return 0


def active_goal(now: Optional[float] = None) -> Optional[dict]:
    """Newest open goal that is still inside the window. Older ones are abandoned."""
    try:
        ensure_table()
        moment = time.time() if now is None else now
        conn = get_connection()
        rows = conn.execute(
            "SELECT * FROM voice_goals WHERE status IN ('active', 'waiting_confirm', 'waiting_slot') "
            "ORDER BY updated_at DESC, id DESC"
        ).fetchall()
        chosen = None
        for row in rows:
            age = moment - float(row["updated_at"] or 0)
            ttl = CONFIRM_TTL_S if row["status"] == "waiting_confirm" else GOAL_TTL_S
            if age > ttl:
                conn.execute(
                    "UPDATE voice_goals SET status = 'abandoned', pending_json = '', updated_at = ? WHERE id = ?",
                    (moment, int(row["id"])),
                )
                continue
            if chosen is None:
                chosen = dict(row)
        conn.commit()
        conn.close()
        return chosen
    except Exception as exc:
        log.warning("voice goal lookup failed: %s", exc)
        return None


def goal_by_id(goal_id: int) -> Optional[dict]:
    try:
        ensure_table()
        conn = get_connection()
        row = conn.execute("SELECT * FROM voice_goals WHERE id = ?", (int(goal_id),)).fetchone()
        conn.close()
        return dict(row) if row else None
    except Exception as exc:
        log.warning("voice goal read failed: %s", exc)
        return None


def next_pending_step(goal_id: int) -> Optional[dict]:
    for step in steps_of(goal_id):
        if step.get("status") == "pending":
            return step
    return None


def _last_result(goal_id: int) -> str:
    found = ""
    for step in steps_of(goal_id):
        text = (step.get("result") or "").strip()
        if text:
            found = text
    return found


def _numbered_lines(result: str) -> list[str]:
    lines = []
    for raw in (result or "").splitlines():
        match = _NUMBERED.match(raw)
        if match:
            lines.append(match.group(2).strip())
    return lines


def _cheapest(lines: list[str]) -> str:
    best = ""
    best_price = None
    for line in lines:
        match = _PRICE.search(line)
        if not match:
            continue
        price = int(match.group(1).replace(",", ""))
        if best_price is None or price < best_price:
            best_price = price
            best = line
    return best


def _choice_target(which: str, result: str) -> str:
    lines = _numbered_lines(result)
    if which == "first" and lines:
        return lines[0]
    if which == "second" and len(lines) >= 2:
        return lines[1]
    if which == "cheaper":
        return _cheapest(lines) or (lines[0] if lines else "")
    return ""


def record_turn(utterance: str, steps: list[dict]) -> Optional[int]:
    """Write a goal when a turn did two jobs, or when a step is waiting on a missing slot."""
    if not steps:
        return None
    confirms = [s for s in steps if s.get("ask") == "confirm"]
    slots = [s for s in steps if s.get("ask") == "slot"]
    ran = [s for s in steps if s.get("ask") not in {"slot", "confirm"}]
    try:
        if confirms:
            step = confirms[-1]
            return set_pending(
                status="waiting_confirm",
                action=step.get("confirm_action") or step.get("action") or "",
                target=step.get("confirm_target") or step.get("target") or "",
                utterance=utterance,
                summary=utterance,
            )
        if slots:
            slot = slots[-1]
            gid = set_pending(
                status="waiting_slot",
                action=slot.get("action") or "",
                target="",
                utterance=utterance,
                summary=utterance,
            )
            if not gid:
                return None
            for index, step in enumerate(ran):
                add_step(
                    gid, step.get("action") or "", step.get("target") or "",
                    step.get("status") or "done", step.get("result") or "", index,
                )
            add_step(
                gid, slot.get("action") or "", "", "pending",
                slot.get("result") or "", len(ran),
            )
            return gid
        if len(ran) < 2:
            return None
        gid = start_goal(utterance, summary=utterance)
        if not gid:
            return None
        for index, step in enumerate(ran):
            add_step(
                gid, step.get("action") or "", step.get("target") or "",
                step.get("status") or "done", step.get("result") or "", index,
            )
        if all((step.get("status") or "done") == "done" for step in ran):
            complete_goal(gid)
        return gid
    except Exception as exc:
        log.warning("voice goal record failed: %s", exc)
        return None


def prompt_line() -> str:
    """One line for the system prompt. Empty when nothing is waiting."""
    goal = active_goal()
    if not goal:
        return ""
    steps = steps_of(int(goal["id"]))
    done = [s["action"] for s in steps if s.get("status") == "done" and s.get("action")]
    pending = [s["action"] for s in steps if s.get("status") == "pending" and s.get("action")]
    if not pending:
        waiting = _loads(goal.get("pending_json") or "").get("action") or ""
        if waiting and goal.get("status") in ("waiting_confirm", "waiting_slot"):
            pending = [waiting]
    summary = goal.get("summary") or goal.get("utterance") or ""
    return (
        f"ACTIVE GOAL: {summary}. "
        f"Steps done: {', '.join(done) if done else 'none'}. "
        f"Pending: {', '.join(pending) if pending else 'none'}."
    )


def resume_utterance(text: str) -> Optional[dict]:
    """
    What a short follow-up means against the open goal.

    None means the sentence is ordinary and the caller should keep going.
    Abandon is applied here so a crashed speaker cannot leave the goal armed.
    """
    goal = active_goal()
    if not goal:
        return None
    said = _norm(text)
    status = goal.get("status") or ""
    pending = _loads(goal.get("pending_json") or "")
    goal_id = int(goal["id"])

    if said in _YES:
        if status == "waiting_confirm" and pending.get("action"):
            step = next_pending_step(goal_id)
            decision = {
                "kind": "run",
                "goal_id": goal_id,
                "action": pending["action"],
                "target": pending.get("target") or "",
            }
            if step and step.get("action") == pending["action"]:
                decision["step_id"] = int(step["id"])
            return decision
        return None

    if said in _NO:
        if status in ("waiting_confirm", "waiting_slot"):
            abandon_goal(goal_id)
            return {"kind": "abandon", "goal_id": goal_id, "speak": "Leaving that, sir."}
        return None

    if said in _REST:
        if status != "active":
            return None
        step = next_pending_step(goal_id)
        if not step:
            return None
        return {
            "kind": "run",
            "goal_id": goal_id,
            "step_id": int(step["id"]),
            "action": step["action"],
            "target": step.get("target") or "",
        }

    which = _CHOICE.get(said)
    if which and status == "active":
        step = next_pending_step(goal_id)
        choice = _choice_target(which, _last_result(goal_id))
        if not step or not choice:
            return None
        return {
            "kind": "run",
            "goal_id": goal_id,
            "step_id": int(step["id"]),
            "action": step["action"],
            "target": choice,
        }

    if status == "waiting_slot" and (pending.get("action") or "") == "flights":
        match = _CITY_PAIR.match(" ".join((text or "").split()).strip(" .!?"))
        if not match:
            return None
        origin, dest = match.group(1).strip(), match.group(2).strip()
        step = next_pending_step(goal_id)
        decision = {
            "kind": "run",
            "goal_id": goal_id,
            "action": "flights",
            "target": f"{origin} to {dest}",
        }
        if step:
            decision["step_id"] = int(step["id"])
        return decision
    return None


def note_resume(decision: dict, step: Optional[dict]) -> None:
    """Record the action a resume just ran, and close the goal when nothing is left."""
    try:
        goal_id = int(decision.get("goal_id") or 0)
        if not goal_id or not step:
            return
        status = step.get("status") or "done"
        result = step.get("result") or ""
        action = step.get("action") or decision.get("action") or ""
        target = step.get("target") or decision.get("target") or ""
        step_id = decision.get("step_id")
        now = time.time()
        ensure_table()
        conn = get_connection()
        if step_id:
            conn.execute(
                "UPDATE voice_goal_steps SET status = ?, result = ?, target = ?, action = ? WHERE id = ?",
                (status, result, target, action, int(step_id)),
            )
        else:
            conn.close()
            add_step(goal_id, action, target, status, result)
            conn = get_connection()
        if status == "failed":
            _touch(conn, goal_id, now)
            conn.commit()
            conn.close()
            return
        conn.commit()
        conn.close()
        if next_pending_step(goal_id) is None:
            complete_goal(goal_id)
        else:
            conn = get_connection()
            _touch(conn, goal_id, now)
            conn.execute(
                "UPDATE voice_goals SET status = 'active', pending_json = '' WHERE id = ? "
                "AND status IN ('waiting_confirm', 'waiting_slot')",
                (goal_id,),
            )
            conn.commit()
            conn.close()
    except Exception as exc:
        log.warning("voice goal resume note failed: %s", exc)
