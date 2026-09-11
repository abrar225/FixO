"""
JARVIS Dispatch Registry — tracks all active and recent project builds/dispatches.

Persists to SQLite so JARVIS always knows what he's working on,
what just finished, and what the user is likely referring to.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from db import DB_PATH, get_connection

log = logging.getLogger("fixo.dispatch")


def _get_db() -> sqlite3.Connection:
    return get_connection(DB_PATH)


def init_dispatch_db():
    conn = _get_db()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS dispatches (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            project_name TEXT NOT NULL,
            project_path TEXT NOT NULL,
            original_prompt TEXT NOT NULL,
            refined_prompt TEXT DEFAULT '',
            status TEXT DEFAULT 'pending',
            claude_response TEXT DEFAULT '',
            summary TEXT DEFAULT '',
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            completed_at REAL
        );
        CREATE INDEX IF NOT EXISTS idx_dispatch_status ON dispatches(status);
        CREATE INDEX IF NOT EXISTS idx_dispatch_updated ON dispatches(updated_at DESC);

        CREATE TABLE IF NOT EXISTS plans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            goal TEXT NOT NULL,
            status TEXT DEFAULT 'draft',
            cancellation_reason TEXT DEFAULT '',
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_plans_status ON plans(status);
        CREATE INDEX IF NOT EXISTS idx_plans_updated ON plans(updated_at DESC);

        CREATE TABLE IF NOT EXISTS skills (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            source TEXT DEFAULT 'skills.sh',
            version TEXT DEFAULT '1.0.0',
            description TEXT DEFAULT '',
            agent_type_scope TEXT DEFAULT 'skill_task',
            local_path TEXT DEFAULT '',
            content_hash TEXT DEFAULT '',
            status TEXT DEFAULT 'pending_review',
            has_scripts INTEGER DEFAULT 0,
            audit_notes TEXT DEFAULT '',
            installed_at REAL NOT NULL,
            reviewed_at REAL
        );
        CREATE INDEX IF NOT EXISTS idx_skills_status ON skills(status);
        CREATE INDEX IF NOT EXISTS idx_skills_name ON skills(name);

        CREATE TABLE IF NOT EXISTS plan_tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            plan_id INTEGER NOT NULL REFERENCES plans(id) ON DELETE CASCADE,
            sequence_index INTEGER NOT NULL,
            description TEXT NOT NULL,
            agent_type TEXT NOT NULL,
            skill_id INTEGER REFERENCES skills(id),
            depends_on TEXT DEFAULT '[]',
            status TEXT DEFAULT 'pending',
            result TEXT DEFAULT '{}',
            qa_verdict TEXT DEFAULT '',
            qa_reason TEXT DEFAULT '',
            qa_model TEXT DEFAULT '',
            executor_model TEXT DEFAULT '',
            retry_count INTEGER DEFAULT 0,
            max_retries INTEGER DEFAULT 2,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_plan_tasks_plan ON plan_tasks(plan_id, sequence_index);
        CREATE INDEX IF NOT EXISTS idx_plan_tasks_status ON plan_tasks(status);
    """)
    conn.close()


class DispatchRegistry:
    def __init__(self):
        init_dispatch_db()

    def register(self, project_name: str, project_path: str, prompt: str) -> int:
        """Register a new dispatch. Returns dispatch ID."""
        conn = _get_db()
        now = time.time()
        cur = conn.execute(
            "INSERT INTO dispatches (project_name, project_path, original_prompt, status, created_at, updated_at) "
            "VALUES (?, ?, ?, 'pending', ?, ?)",
            (project_name, project_path, prompt, now, now)
        )
        dispatch_id = cur.lastrowid
        conn.commit()
        conn.close()
        log.info(f"Registered dispatch #{dispatch_id}: {project_name}")
        return dispatch_id

    def update_status(self, dispatch_id: int, status: str,
                      response: str = None, summary: str = None):
        """Update dispatch status and optionally store response/summary."""
        conn = _get_db()
        now = time.time()
        if response is not None:
            conn.execute(
                "UPDATE dispatches SET status=?, claude_response=?, summary=?, updated_at=?, "
                "completed_at=? WHERE id=?",
                (status, response[:5000], summary or "", now,
                 now if status in ("completed", "failed", "timeout") else None,
                 dispatch_id)
            )
        else:
            conn.execute(
                "UPDATE dispatches SET status=?, updated_at=? WHERE id=?",
                (status, now, dispatch_id)
            )
        conn.commit()
        conn.close()

    def get(self, dispatch_id: int) -> dict | None:
        """Get dispatch by ID."""
        conn = _get_db()
        row = conn.execute(
            "SELECT * FROM dispatches WHERE id = ?", (dispatch_id,)
        ).fetchone()
        conn.close()
        return dict(row) if row else None

    def get_most_recent(self) -> dict | None:
        """Get the most recently updated dispatch."""
        conn = _get_db()
        row = conn.execute(
            "SELECT * FROM dispatches ORDER BY updated_at DESC LIMIT 1"
        ).fetchone()
        conn.close()
        return dict(row) if row else None

    def get_active(self) -> list[dict]:
        """Get all pending/building dispatches."""
        conn = _get_db()
        rows = conn.execute(
            "SELECT * FROM dispatches WHERE status IN ('pending','building','planning') "
            "ORDER BY updated_at DESC"
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    def get_by_name(self, name: str) -> dict | None:
        """Fuzzy match dispatch by project name."""
        conn = _get_db()
        row = conn.execute(
            "SELECT * FROM dispatches WHERE project_name LIKE ? ORDER BY updated_at DESC LIMIT 1",
            (f"%{name}%",)
        ).fetchone()
        conn.close()
        return dict(row) if row else None

    def get_recent_for_project(self, project_name: str, max_age_seconds: int = 300) -> dict | None:
        """Return the most recent completed dispatch for a project if within max_age."""
        conn = _get_db()
        cutoff = time.time() - max_age_seconds
        row = conn.execute(
            "SELECT * FROM dispatches WHERE project_name LIKE ? AND status = 'completed' "
            "AND completed_at IS NOT NULL AND completed_at >= ? "
            "ORDER BY completed_at DESC LIMIT 1",
            (f"%{project_name}%", cutoff)
        ).fetchone()
        conn.close()
        return dict(row) if row else None

    def get_recent(self, limit: int = 5) -> list[dict]:
        """Get last N dispatches."""
        conn = _get_db()
        rows = conn.execute(
            "SELECT * FROM dispatches ORDER BY updated_at DESC LIMIT ?", (limit,)
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    def format_for_prompt(self) -> str:
        """Format active + recent dispatches as context for the LLM."""
        active = self.get_active()
        recent = self.get_recent(3)

        parts = []

        if active:
            lines = []
            for d in active:
                elapsed = int(time.time() - d["created_at"])
                lines.append(f"  - [{d['status']}] {d['project_name']} ({elapsed}s ago): {d['original_prompt'][:80]}")
            parts.append("CURRENTLY WORKING ON:\n" + "\n".join(lines))

        completed = [d for d in recent if d["status"] == "completed" and d not in active]
        if completed:
            lines = []
            for d in completed[:2]:
                lines.append(f"  - {d['project_name']}: {d['summary'][:80]}" if d["summary"] else f"  - {d['project_name']}: completed")
            parts.append("RECENTLY COMPLETED:\n" + "\n".join(lines))

        return "\n".join(parts) if parts else "No active or recent dispatches."

    # -----------------------------------------------------------------------
    # Plans & Multi-Agent Tasks
    # -----------------------------------------------------------------------

    def create_plan(self, goal: str, status: str = "draft") -> int:
        """Create a new plan. Returns plan_id."""
        conn = _get_db()
        now = time.time()
        cur = conn.execute(
            "INSERT INTO plans (goal, status, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (goal, status, now, now),
        )
        plan_id = cur.lastrowid
        conn.commit()
        conn.close()
        log.info(f"Created plan #{plan_id}: {goal[:60]}")
        return plan_id

    def get_plan(self, plan_id: int) -> dict | None:
        """Retrieve a plan by ID."""
        conn = _get_db()
        row = conn.execute("SELECT * FROM plans WHERE id = ?", (plan_id,)).fetchone()
        conn.close()
        return dict(row) if row else None

    def update_plan_status(self, plan_id: int, status: str, cancellation_reason: str = ""):
        """Update plan status."""
        conn = _get_db()
        now = time.time()
        conn.execute(
            "UPDATE plans SET status = ?, cancellation_reason = ?, updated_at = ? WHERE id = ?",
            (status, cancellation_reason, now, plan_id),
        )
        conn.commit()
        conn.close()
        log.info(f"Updated plan #{plan_id} status -> {status}")

    def get_active_plans(self) -> list[dict]:
        """Get all plans in 'running' status."""
        conn = _get_db()
        rows = conn.execute(
            "SELECT * FROM plans WHERE status = 'running' ORDER BY created_at ASC"
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    def list_plans(self, limit: int = 20) -> list[dict]:
        """List recent plans."""
        conn = _get_db()
        rows = conn.execute(
            "SELECT * FROM plans ORDER BY updated_at DESC LIMIT ?", (limit,)
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    def create_plan_task(
        self,
        plan_id: int,
        sequence_index: int,
        description: str,
        agent_type: str,
        skill_id: int | None = None,
        depends_on: list[int] | None = None,
        max_retries: int = 2,
    ) -> int:
        """Create a task associated with a plan."""
        conn = _get_db()
        now = time.time()
        deps_json = json.dumps(depends_on or [])
        cur = conn.execute(
            """INSERT INTO plan_tasks
               (plan_id, sequence_index, description, agent_type, skill_id, depends_on, status, max_retries, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?)""",
            (plan_id, sequence_index, description, agent_type, skill_id, deps_json, max_retries, now, now),
        )
        task_id = cur.lastrowid
        conn.commit()
        conn.close()
        return task_id

    def get_plan_task(self, task_id: int) -> dict | None:
        """Get a single plan task by ID."""
        conn = _get_db()
        row = conn.execute("SELECT * FROM plan_tasks WHERE id = ?", (task_id,)).fetchone()
        conn.close()
        if not row:
            return None
        res = dict(row)
        try:
            res["depends_on"] = json.loads(res.get("depends_on") or "[]")
        except Exception:
            res["depends_on"] = []
        try:
            res["result"] = json.loads(res.get("result") or "{}") if isinstance(res.get("result"), str) else (res.get("result") or {})
        except Exception:
            res["result"] = {}
        return res

    def get_tasks_for_plan(self, plan_id: int) -> list[dict]:
        """Get all tasks for a plan ordered by sequence_index."""
        conn = _get_db()
        rows = conn.execute(
            "SELECT * FROM plan_tasks WHERE plan_id = ? ORDER BY sequence_index ASC, id ASC",
            (plan_id,),
        ).fetchall()
        conn.close()
        tasks = []
        for r in rows:
            t = dict(r)
            try:
                t["depends_on"] = json.loads(t.get("depends_on") or "[]")
            except Exception:
                t["depends_on"] = []
            try:
                t["result"] = json.loads(t.get("result") or "{}") if isinstance(t.get("result"), str) else (t.get("result") or {})
            except Exception:
                t["result"] = {}
            tasks.append(t)
        return tasks

    def update_plan_task(self, task_id: int, **kwargs):
        """Update fields on a plan_task."""
        allowed = {
            "status", "result", "qa_verdict", "qa_reason", "qa_model",
            "executor_model", "retry_count", "sequence_index", "skill_id", "depends_on"
        }
        updates = []
        values = []
        for k, v in kwargs.items():
            if k in allowed:
                updates.append(f"{k} = ?")
                if k in ("result", "depends_on") and not isinstance(v, str):
                    values.append(json.dumps(v))
                else:
                    values.append(v)

        if not updates:
            return

        updates.append("updated_at = ?")
        values.append(time.time())
        values.append(task_id)

        conn = _get_db()
        conn.execute(
            f"UPDATE plan_tasks SET {', '.join(updates)} WHERE id = ?",
            values,
        )
        conn.commit()
        conn.close()

    # -----------------------------------------------------------------------
    # Skills Management
    # -----------------------------------------------------------------------

    def register_skill(
        self,
        name: str,
        description: str,
        source: str = "skills.sh",
        version: str = "1.0.0",
        agent_type_scope: str = "skill_task",
        local_path: str = "",
        content_hash: str = "",
        has_scripts: bool = False,
        audit_notes: str = "",
        status: str = "pending_review",
    ) -> int:
        """Register or update a skill in the database."""
        conn = _get_db()
        now = time.time()
        existing = conn.execute("SELECT id, content_hash, status FROM skills WHERE name = ?", (name,)).fetchone()
        if existing:
            skill_id = existing["id"]
            old_hash = existing["content_hash"]
            # If hash changed on an approved skill, revert to pending_review
            effective_status = status
            if old_hash and old_hash != content_hash:
                effective_status = "pending_review"
                audit_notes = f"[Content Changed] {audit_notes}".strip()

            conn.execute(
                """UPDATE skills SET
                   description = ?, source = ?, version = ?, agent_type_scope = ?,
                   local_path = ?, content_hash = ?, has_scripts = ?, audit_notes = ?,
                   status = ? WHERE id = ?""",
                (description, source, version, agent_type_scope, local_path, content_hash, 1 if has_scripts else 0, audit_notes, effective_status, skill_id),
            )
            conn.commit()
            conn.close()
            log.info(f"Updated skill #{skill_id}: {name} (status={effective_status})")
            return skill_id
        else:
            cur = conn.execute(
                """INSERT INTO skills
                   (name, source, version, description, agent_type_scope, local_path, content_hash, status, has_scripts, audit_notes, installed_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (name, source, version, description, agent_type_scope, local_path, content_hash, status, 1 if has_scripts else 0, audit_notes, now),
            )
            skill_id = cur.lastrowid
            conn.commit()
            conn.close()
            log.info(f"Registered new skill #{skill_id}: {name} (status={status})")
            return skill_id

    def get_skill(self, skill_id: int) -> dict | None:
        """Get a skill by ID."""
        conn = _get_db()
        row = conn.execute("SELECT * FROM skills WHERE id = ?", (skill_id,)).fetchone()
        conn.close()
        return dict(row) if row else None

    def get_skill_by_name(self, name: str) -> dict | None:
        """Get a skill by exact name."""
        conn = _get_db()
        row = conn.execute("SELECT * FROM skills WHERE name = ?", (name,)).fetchone()
        conn.close()
        return dict(row) if row else None

    def list_skills(self, status: str | None = None) -> list[dict]:
        """List skills, optionally filtered by status ('approved', 'pending_review', etc.)."""
        conn = _get_db()
        if status:
            rows = conn.execute("SELECT * FROM skills WHERE status = ? ORDER BY name ASC", (status,)).fetchall()
        else:
            rows = conn.execute("SELECT * FROM skills ORDER BY name ASC").fetchall()
        conn.close()
        return [dict(r) for r in rows]

    def approve_skill(self, skill_id: int, local_path: str, audit_notes: str = "") -> dict | None:
        """Mark a skill as approved and set its local canonical path."""
        conn = _get_db()
        now = time.time()
        conn.execute(
            "UPDATE skills SET status = 'approved', local_path = ?, audit_notes = ?, reviewed_at = ? WHERE id = ?",
            (local_path, audit_notes, now, skill_id),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM skills WHERE id = ?", (skill_id,)).fetchone()
        conn.close()
        log.info(f"Approved skill #{skill_id}: {local_path}")
        return dict(row) if row else None

    def reject_skill(self, skill_id: int, reason: str = "") -> dict | None:
        """Mark a skill as rejected."""
        conn = _get_db()
        now = time.time()
        conn.execute(
            "UPDATE skills SET status = 'rejected', audit_notes = ?, reviewed_at = ? WHERE id = ?",
            (reason, now, skill_id),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM skills WHERE id = ?", (skill_id,)).fetchone()
        conn.close()
        log.info(f"Rejected skill #{skill_id}: {reason}")
        return dict(row) if row else None

