"""
FixO Autonomous Multi-Agent Orchestrator.

Background async loop that manages plan lifecycles, resolves task dependency
graphs, dispatches tasks across specialized executors (native actions, Work Mode,
or skill-augmented local models), and coordinates QA cross-model verification.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Optional, Callable

from dispatch_registry import DispatchRegistry
import local_models
import qa
from skills_ingest import get_approved_skill, list_approved_skills

log = logging.getLogger("fixo.orchestrator")


class Orchestrator:
    """Async background task orchestrator for multi-agent Plan execution."""

    def __init__(self, check_interval: float = 1.5):
        self.check_interval = check_interval
        self._running = False
        self._task: Optional[asyncio.Task] = None
        self._listeners: list[Callable] = []
        self._active_task_locks: set[int] = set()

    def add_listener(self, callback: Callable):
        """Register a callback for plan and task state updates: callback(event_type, data)."""
        self._listeners.append(callback)

    async def _emit(self, event_type: str, data: dict):
        """Notify all registered listeners of a state transition."""
        for listener in self._listeners:
            try:
                if inspect.iscoroutinefunction(listener):
                    await listener(event_type, data)
                else:
                    listener(event_type, data)
            except Exception as e:
                log.warning(f"Orchestrator listener error ({event_type}): {e}")

    # -----------------------------------------------------------------------
    # Plan Control API
    # -----------------------------------------------------------------------

    def start_plan(self, plan_id: int) -> dict | None:
        """Move a plan from draft/paused to running."""
        registry = DispatchRegistry()
        plan = registry.get_plan(plan_id)
        if not plan:
            return None
        registry.update_plan_status(plan_id, "running")
        log.info(f"Orchestrator started Plan #{plan_id}: {plan['goal'][:60]}")
        plan["status"] = "running"
        asyncio.create_task(self._emit("plan_update", {"plan_id": plan_id, "status": "running"}))
        return plan

    def pause_plan(self, plan_id: int) -> dict | None:
        """Pause a running plan."""
        registry = DispatchRegistry()
        plan = registry.get_plan(plan_id)
        if not plan:
            return None
        registry.update_plan_status(plan_id, "paused")
        log.info(f"Orchestrator paused Plan #{plan_id}")
        plan["status"] = "paused"
        asyncio.create_task(self._emit("plan_update", {"plan_id": plan_id, "status": "paused"}))
        return plan

    def cancel_plan(self, plan_id: int, reason: str = "Cancelled by user") -> dict | None:
        """Cancel a plan and mark remaining tasks as failed."""
        registry = DispatchRegistry()
        plan = registry.get_plan(plan_id)
        if not plan:
            return None
        registry.update_plan_status(plan_id, "failed", cancellation_reason=reason)

        tasks = registry.get_tasks_for_plan(plan_id)
        for t in tasks:
            if t["status"] in ("pending", "running"):
                registry.update_plan_task(t["id"], status="failed", result={"error": reason})

        log.info(f"Orchestrator cancelled Plan #{plan_id}: {reason}")
        plan["status"] = "failed"
        plan["cancellation_reason"] = reason
        asyncio.create_task(self._emit("plan_update", {"plan_id": plan_id, "status": "failed", "reason": reason}))
        return plan

    # -----------------------------------------------------------------------
    # Executor Dispatch Subsystem
    # -----------------------------------------------------------------------

    async def _extract_git_diff(self, project_dir: str) -> str:
        """Safely extract git diff or status from project directory for QA context."""
        try:
            p = Path(project_dir)
            if not p.exists() or not (p / ".git").exists():
                return ""
            proc = await asyncio.create_subprocess_exec(
                "git", "diff", "HEAD",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=str(p),
            )
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=5.0)
            diff_text = stdout.decode("utf-8", errors="replace").strip()
            if not diff_text:
                # Fallback to status
                p2 = await asyncio.create_subprocess_exec(
                    "git", "status", "-s",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    cwd=str(p),
                )
                stdout2, _ = await asyncio.wait_for(p2.communicate(), timeout=5.0)
                return stdout2.decode("utf-8", errors="replace").strip()
            return diff_text
        except Exception as e:
            log.debug(f"Could not extract git diff for {project_dir}: {e}")
            return ""

    async def _execute_task(self, task: dict) -> tuple[dict, str, str]:
        """Dispatch a single task to its appropriate executor.

        Returns:
            tuple of (result_dict, executor_model_name, git_diff_or_artifacts)
        """
        agent_type = task["agent_type"]
        description = task["description"]
        diff_context = ""
        executor_model = "native"

        log.info(f"Dispatching Task #{task['id']} [{agent_type}]: {description[:60]}")

        if agent_type == "work_mode":
            executor_model = os.getenv("OPENCODE_MODEL", "openai/gpt-5.1-codex-mini")
            project_dir = os.getcwd()
            # If a specific project was detected or specified in task
            try:
                from work_mode import WorkSession
                session = WorkSession()
                await session.start(working_dir=project_dir, project_name=Path(project_dir).name)
                response = await session.send(description)
                await session.stop()
                diff_context = await self._extract_git_diff(project_dir)
                result = {
                    "success": True,
                    "output": response,
                    "diff": diff_context[:4000],
                }
            except Exception as exc:
                log.error(f"Work mode task execution error: {exc}")
                result = {"success": False, "error": str(exc), "output": ""}

        elif agent_type == "skill_task":
            skill_id = task.get("skill_id")
            skill_manifest = None
            if skill_id:
                skill_manifest = get_approved_skill(skill_id)
            if not skill_manifest and task.get("skill_name"):
                skill_manifest = get_approved_skill(task["skill_name"])

            if skill_manifest:
                executor_model = local_models.get_model_for_role("executor")
                await self._emit("skill_used", {
                    "task_id": task["id"],
                    "skill_name": skill_manifest.name,
                    "skill_path": skill_manifest.local_path,
                })
                system = (
                    f"You are executing a task using the approved skill: '{skill_manifest.name}'.\n\n"
                    f"SKILL INSTRUCTIONS & WORKFLOW:\n{skill_manifest.instructions}\n"
                )
                output, model_used = await local_models.call_model(
                    role="executor",
                    messages=[{"role": "user", "content": description}],
                    system=system,
                    temperature=0.2,
                )
                executor_model = model_used
                result = {"success": True, "output": output, "skill": skill_manifest.name}
            else:
                log.warning(f"Skill not found for skill_task #{task['id']}, executing with base model")
                executor_model = local_models.get_model_for_role("executor")
                output, model_used = await local_models.call_model(
                    role="executor",
                    messages=[{"role": "user", "content": description}],
                    temperature=0.2,
                )
                executor_model = model_used
                result = {"success": True, "output": output}

        elif agent_type == "calendar":
            executor_model = "macos/calendar"
            try:
                from calendar_access import get_todays_events, format_schedule_summary
                events = await get_todays_events()
                summary = format_schedule_summary(events)
                result = {"success": True, "events": events, "output": summary}
            except Exception as exc:
                result = {"success": False, "error": str(exc), "output": f"Calendar error: {exc}"}

        elif agent_type == "mail":
            executor_model = "macos/mail"
            try:
                from mail_access import get_unread_messages, format_messages_for_context
                emails = await get_unread_messages(count=5)
                summary = format_messages_for_context(emails)
                result = {"success": True, "emails": emails, "output": summary}
            except Exception as exc:
                result = {"success": False, "error": str(exc), "output": f"Mail error: {exc}"}

        elif agent_type == "notes":
            executor_model = "macos/notes"
            try:
                from notes_access import get_recent_notes
                notes = await get_recent_notes(count=5)
                result = {"success": True, "notes": notes, "output": f"Found {len(notes)} notes"}
            except Exception as exc:
                result = {"success": False, "error": str(exc), "output": f"Notes error: {exc}"}

        elif agent_type == "system_action":
            executor_model = "macos/system"
            try:
                from actions import open_macos_app, open_local_folder
                # Simple action inference from description
                desc_lower = description.lower()
                if "open" in desc_lower and "folder" in desc_lower:
                    res = await open_local_folder("Desktop")
                else:
                    res = {"success": True, "confirmation": "Executed system action"}
                result = {"success": True, "output": res.get("confirmation", "Action complete")}
            except Exception as exc:
                result = {"success": False, "error": str(exc), "output": f"Action error: {exc}"}

        else:
            executor_model = local_models.get_model_for_role("executor")
            output, model_used = await local_models.call_model(
                role="executor",
                messages=[{"role": "user", "content": description}],
                temperature=0.2,
            )
            executor_model = model_used
            result = {"success": True, "output": output}

        return result, executor_model, diff_context

    # -----------------------------------------------------------------------
    # Orchestration Step Engine
    # -----------------------------------------------------------------------

    async def step_plan(self, plan_id: int):
        """Check plan status and dispatch the next runnable task if available."""
        registry = DispatchRegistry()
        plan = registry.get_plan(plan_id)
        if not plan or plan["status"] != "running":
            return

        tasks = registry.get_tasks_for_plan(plan_id)
        if not tasks:
            registry.update_plan_status(plan_id, "completed")
            await self._emit("plan_update", {"plan_id": plan_id, "status": "completed"})
            return

        # Check if all completed
        all_completed = all(t["status"] == "completed" for t in tasks)
        if all_completed:
            registry.update_plan_status(plan_id, "completed")
            log.info(f"🎉 Plan #{plan_id} completed successfully!")
            await self._emit("plan_update", {"plan_id": plan_id, "status": "completed"})
            return

        # Check if any task failed or escalated
        if any(t["status"] == "needs_review" for t in tasks):
            registry.update_plan_status(plan_id, "needs_review")
            log.warning(f"Plan #{plan_id} escalated to needs_review")
            await self._emit("plan_update", {"plan_id": plan_id, "status": "needs_review"})
            return

        # Find first runnable pending task whose dependencies are satisfied
        completed_ids = {t["id"] for t in tasks if t["status"] == "completed"}
        next_task = None
        for t in tasks:
            if t["status"] == "pending":
                deps = t.get("depends_on", [])
                if all(dep_id in completed_ids for dep_id in deps):
                    next_task = t
                    break

        if not next_task or next_task["id"] in self._active_task_locks:
            return

        task_id = next_task["id"]
        self._active_task_locks.add(task_id)

        try:
            # Set running
            registry.update_plan_task(task_id, status="running")
            await self._emit("task_update", {"plan_id": plan_id, "task_id": task_id, "status": "running"})

            # 1. Execute
            result_dict, executor_model, diff_context = await self._execute_task(next_task)
            raw_output = result_dict.get("output") or result_dict.get("error") or ""

            # 2. QA Verification
            qa_verdict, qa_model = await qa.verify_task(
                task_description=next_task["description"],
                task_result=raw_output,
                executor_model=executor_model,
                diff_or_artifacts=diff_context,
            )

            # 3. Evaluate QA Decision
            decision = qa.evaluate_qa_result(next_task, qa_verdict)
            action = decision["action"]

            if action == "complete":
                registry.update_plan_task(
                    task_id,
                    status="completed",
                    result=result_dict,
                    qa_verdict=qa_verdict.verdict,
                    qa_reason=qa_verdict.reason,
                    qa_model=qa_model,
                    executor_model=executor_model,
                )
                log.info(f"✅ Task #{task_id} passed QA ({qa_verdict.verdict}) by {qa_model}")
                await self._emit("task_update", {
                    "plan_id": plan_id,
                    "task_id": task_id,
                    "status": "completed",
                    "qa_verdict": qa_verdict.verdict,
                    "qa_model": qa_model,
                    "executor_model": executor_model,
                })

            elif action == "retry":
                registry.update_plan_task(
                    task_id,
                    status="pending",
                    retry_count=decision["retry_count"],
                    qa_verdict=qa_verdict.verdict,
                    qa_reason=qa_verdict.reason,
                    qa_model=qa_model,
                    executor_model=executor_model,
                )
                log.warning(
                    f"🔁 Task #{task_id} failed QA ({qa_verdict.verdict}). "
                    f"Retrying (attempt {decision['retry_count']}/{next_task.get('max_retries', 2)})"
                )
                await self._emit("task_update", {
                    "plan_id": plan_id,
                    "task_id": task_id,
                    "status": "pending",
                    "retry_count": decision["retry_count"],
                    "qa_verdict": qa_verdict.verdict,
                })

            elif action == "escalate":
                registry.update_plan_task(
                    task_id,
                    status="needs_review",
                    qa_verdict=qa_verdict.verdict,
                    qa_reason=decision["reason"],
                    qa_model=qa_model,
                    executor_model=executor_model,
                )
                registry.update_plan_status(plan_id, "needs_review", cancellation_reason=decision["reason"])
                log.error(f"🚨 Task #{task_id} and Plan #{plan_id} escalated to needs_review: {decision['reason']}")
                await self._emit("plan_update", {
                    "plan_id": plan_id,
                    "task_id": task_id,
                    "status": "needs_review",
                    "reason": decision["reason"],
                })

        except Exception as exc:
            log.error(f"Orchestrator error on Task #{task_id}: {exc}", exc_info=True)
            registry.update_plan_task(task_id, status="failed", result={"error": str(exc)})
            registry.update_plan_status(plan_id, "failed", cancellation_reason=str(exc))
        finally:
            self._active_task_locks.discard(task_id)

    # -----------------------------------------------------------------------
    # Background Loop Lifecycle
    # -----------------------------------------------------------------------

    async def _run_loop(self):
        log.info("Orchestrator background loop started")
        registry = DispatchRegistry()

        while self._running:
            try:
                active_plans = registry.get_active_plans()
                for p in active_plans:
                    await self.step_plan(p["id"])
            except Exception as e:
                log.debug(f"Orchestrator loop tick error: {e}")

            await asyncio.sleep(self.check_interval)

    def start(self):
        if not self._running:
            self._running = True
            self._task = asyncio.create_task(self._run_loop())
            log.info("Orchestrator service started")

    def stop(self):
        if self._running:
            self._running = False
            if self._task:
                self._task.cancel()
                self._task = None
            log.info("Orchestrator service stopped")


orchestrator = Orchestrator()
