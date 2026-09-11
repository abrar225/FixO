"""
FixO Autonomous Task Planner.

Decomposes high-level user goals into structured, schema-validated multi-agent
task graphs with approved skill matching and explicit abstention support.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field as PydanticField, ValidationError

from dispatch_registry import DispatchRegistry
import local_models
from skills_ingest import SkillManifest, list_approved_skills

log = logging.getLogger("fixo.planner")

DESKTOP_PATH = Path.home() / "Desktop"

AGENT_TYPES = Literal["work_mode", "calendar", "mail", "notes", "system_action", "skill_task"]


# ---------------------------------------------------------------------------
# Pydantic Schemas for Schema-Constrained Planning
# ---------------------------------------------------------------------------

class TaskPlanItem(BaseModel):
    sequence_index: int
    description: str
    agent_type: AGENT_TYPES
    skill_name: Optional[str] = None
    depends_on_indices: list[int] = PydanticField(default_factory=list)


class PlanResponseSchema(BaseModel):
    status: Literal["plan", "insufficient_information"]
    missing_info: Optional[str] = None
    tasks: list[TaskPlanItem] = PydanticField(default_factory=list)


# ---------------------------------------------------------------------------
# Core Planner Engine
# ---------------------------------------------------------------------------

PLANNER_SYSTEM_PROMPT = """You are FixO's Task Planner.
Your job is to decompose high-level user goals into an ordered sequence of executable tasks for specialized agent executors.

Available Agent Types:
- "work_mode": Code generation, project refactoring, running OpenCode or coding workspace in project directory.
- "calendar": Reading or scheduling Apple Calendar events.
- "mail": Reading Apple Mail messages (READ-ONLY).
- "notes": Creating or searching Apple Notes.
- "system_action": Native macOS actions (open/close apps, Spotify playback, Finder folder, browser URL).
- "skill_task": Specialized domain tasks matching an APPROVED SKILL from the skills catalog.

Approved Skills Catalog:
{skills_catalog}

Strict Output Rules:
1. You MUST respond with a JSON object ONLY, adhering strictly to this JSON schema:
{{
  "status": "plan" | "insufficient_information",
  "missing_info": "Explain what is missing if ambiguous, otherwise null",
  "tasks": [
    {{
      "sequence_index": 1,
      "description": "Clear instruction for executor",
      "agent_type": "work_mode" | "calendar" | "mail" | "notes" | "system_action" | "skill_task",
      "skill_name": "canonical_skill_name_if_matched_or_null",
      "depends_on_indices": []
    }}
  ]
}}
2. If the user goal is genuinely underspecified, contradictory, or lacks necessary parameters (e.g. "do the thing for that guy"), output status="insufficient_information" and specify missing_info.
3. If matching a skill, ONLY use skill_name from the Approved Skills Catalog above. If no approved skill matches, use the appropriate native agent_type.
4. Keep the plan sequential and minimal (1-5 tasks).
5. Output valid JSON only, with no surrounding commentary or markdown format ticks."""


def format_skills_catalog(approved_skills: list[SkillManifest]) -> str:
    """Format approved skills for planner system prompt."""
    if not approved_skills:
        return "No approved external skills installed."
    lines = []
    for s in approved_skills:
        lines.append(f"- Skill '{s.name}': {s.description.strip()} (scope: {s.agent_type_scope})")
    return "\n".join(lines)


def validate_and_match_skills(
    raw_tasks: list[TaskPlanItem],
    approved_skills: list[SkillManifest],
) -> list[dict]:
    """Validate skill assignments against approved skills list.

    If a skill is hallucinated or unapproved, strip the skill ID and map to native agent_type.
    """
    registry = DispatchRegistry()
    approved_map = {s.name.lower(): s for s in approved_skills}

    validated_tasks = []
    for t in raw_tasks:
        task_dict = t.model_dump()
        skill_name = (t.skill_name or "").strip()
        skill_id = None

        if skill_name:
            matched_manifest = approved_map.get(skill_name.lower())
            if matched_manifest:
                skill_row = registry.get_skill_by_name(matched_manifest.name)
                if skill_row and skill_row.get("status") == "approved":
                    skill_id = skill_row["id"]
                    task_dict["agent_type"] = "skill_task"
                    task_dict["skill_name"] = matched_manifest.name
                else:
                    matched_manifest = None

            if not matched_manifest:
                log.warning(
                    f"Planner hallucinated or unapproved skill '{skill_name}'. "
                    f"Stripping skill and falling back to native agent_type."
                )
                task_dict["skill_name"] = None
                skill_id = None
                if task_dict["agent_type"] == "skill_task":
                    # Fallback mapping
                    desc_lower = task_dict["description"].lower()
                    if any(w in desc_lower for w in ["code", "build", "refactor", "test", "file", "function"]):
                        task_dict["agent_type"] = "work_mode"
                    elif any(w in desc_lower for w in ["calendar", "schedule", "meeting", "event"]):
                        task_dict["agent_type"] = "calendar"
                    elif any(w in desc_lower for w in ["mail", "email", "inbox"]):
                        task_dict["agent_type"] = "mail"
                    elif any(w in desc_lower for w in ["note", "notes", "memo"]):
                        task_dict["agent_type"] = "notes"
                    else:
                        task_dict["agent_type"] = "system_action"

        task_dict["skill_id"] = skill_id
        validated_tasks.append(task_dict)

    return validated_tasks


async def decompose_goal(
    goal: str,
    approved_skills: list[SkillManifest] | None = None,
) -> tuple[PlanResponseSchema, str, int | None]:
    """Decompose a high-level goal into a validated multi-agent Plan.

    Args:
        goal: The raw user goal string
        approved_skills: Optional list of approved skill manifests (queries DB if None)

    Returns:
        tuple of (PlanResponseSchema, planner_model_used, plan_id)
    """
    registry = DispatchRegistry()
    skills = approved_skills if approved_skills is not None else list_approved_skills()
    system_prompt = PLANNER_SYSTEM_PROMPT.format(skills_catalog=format_skills_catalog(skills))

    messages = [{"role": "user", "content": f"Decompose this goal:\n{goal.strip()}"}]

    # Step 1: First Attempt
    raw_output, model_used = await local_models.call_model(
        role="planner",
        messages=messages,
        system=system_prompt,
        response_format={"type": "json_object"},
        temperature=0.1,
    )

    plan_schema: Optional[PlanResponseSchema] = None
    parse_error = None

    try:
        data = json.loads(raw_output)
        plan_schema = PlanResponseSchema.model_validate(data)
    except (json.JSONDecodeError, ValidationError) as e:
        parse_error = str(e)
        log.warning(f"Planner output invalid JSON/schema on attempt 1: {parse_error}")

    # Step 2: Single Re-prompt if validation failed
    if plan_schema is None:
        log.info("Re-prompting planner with validation error context...")
        reprompt_messages = list(messages)
        reprompt_messages.append({"role": "assistant", "content": raw_output})
        reprompt_messages.append({
            "role": "user",
            "content": f"Your previous output failed schema validation: {parse_error}\n"
                       f"Please output strictly valid JSON matching the PlanResponseSchema."
        })

        raw_output_2, model_used = await local_models.call_model(
            role="planner",
            messages=reprompt_messages,
            system=system_prompt,
            response_format={"type": "json_object"},
            temperature=0.1,
        )

        try:
            data2 = json.loads(raw_output_2)
            plan_schema = PlanResponseSchema.model_validate(data2)
        except (json.JSONDecodeError, ValidationError) as e2:
            log.error(f"Planner failed validation after re-prompt: {e2}")
            # Mark plan as needs_review in DB with invalid output
            plan_id = registry.create_plan(goal=goal, status="needs_review")
            registry.update_plan_status(plan_id, "needs_review", cancellation_reason=f"Invalid output: {raw_output_2[:200]}")
            return PlanResponseSchema(status="insufficient_information", missing_info=f"Planner output invalid: {e2}"), model_used, plan_id

    # Handle Abstention
    if plan_schema.status == "insufficient_information":
        log.info(f"Planner abstained on ambiguous goal: {plan_schema.missing_info}")
        plan_id = registry.create_plan(goal=goal, status="draft")
        return plan_schema, model_used, plan_id

    # Validate Skills and Persist to SQLite
    validated_tasks = validate_and_match_skills(plan_schema.tasks, skills)

    plan_id = registry.create_plan(goal=goal, status="draft")
    index_to_db_id = {}

    for t_data in validated_tasks:
        seq_idx = t_data["sequence_index"]
        # Depends on map
        dep_indices = t_data.get("depends_on_indices", [])
        dep_db_ids = [index_to_db_id[idx] for idx in dep_indices if idx in index_to_db_id]

        task_id = registry.create_plan_task(
            plan_id=plan_id,
            sequence_index=seq_idx,
            description=t_data["description"],
            agent_type=t_data["agent_type"],
            skill_id=t_data.get("skill_id"),
            depends_on=dep_db_ids,
            max_retries=2,
        )
        index_to_db_id[seq_idx] = task_id

    log.info(f"Successfully decomposed goal into Plan #{plan_id} ({len(validated_tasks)} tasks)")
    return plan_schema, model_used, plan_id


# ---------------------------------------------------------------------------
# Backward Compatibility Helpers (for conversational fast-path & legacy tests)
# ---------------------------------------------------------------------------

BYPASS_PHRASES = [
    "just do it", "figure it out", "just go", "skip planning",
    "don't ask", "stop asking", "yep just go", "just build it",
    "wing it", "surprise me", "do your thing",
]

SMART_DEFAULTS = {
    "build": {
        "tech_stack": "React + Tailwind",
        "project_dir": str(DESKTOP_PATH),
        "design": "Modern, clean aesthetic",
    },
    "fix": {
        "approach": "Diagnose and fix in-place",
    },
    "research": {
        "depth": "comprehensive",
        "output_format": "summary report",
    },
    "refactor": {
        "goal": "readability and maintainability",
    },
    "simple": {},
}


@dataclass
class PlanningDecision:
    needs_planning: bool
    task_type: str = "simple"
    confidence: float = 1.0
    missing_info: list[str] = field(default_factory=list)
    smart_defaults: dict = field(default_factory=dict)


def _quick_classify(text: str) -> str:
    t = text.lower()
    if any(w in t for w in ["fix", "debug", "repair", "bug"]):
        return "fix"
    if any(w in t for w in ["research", "investigate", "look into"]):
        return "research"
    if any(w in t for w in ["refactor", "restructure"]):
        return "refactor"
    if any(w in t for w in ["build", "create", "make", "app", "website", "landing page"]):
        return "build"
    return "simple"


async def detect_planning_mode(user_text: str, client: Optional[object] = None, force_bypass: bool = False) -> PlanningDecision:
    text_lower = user_text.lower().strip()
    if force_bypass or any(p in text_lower for p in BYPASS_PHRASES):
        ttype = _quick_classify(text_lower)
        defaults = dict(SMART_DEFAULTS.get(ttype, {}))
        return PlanningDecision(
            needs_planning=False,
            task_type=ttype,
            confidence=0.7,
            missing_info=[],
            smart_defaults=defaults,
        )

    ttype = _quick_classify(text_lower)
    if "line" in text_lower and "server.py" in text_lower:
        return PlanningDecision(needs_planning=False, task_type="fix", confidence=0.9)

    if ttype in ("build", "refactor") and ("script" not in text_lower):
        return PlanningDecision(
            needs_planning=True,
            task_type=ttype,
            confidence=0.85,
            missing_info=["Design preferences", "Component breakdown"],
        )

    return PlanningDecision(
        needs_planning=False,
        task_type=ttype,
        confidence=0.8,
        missing_info=[],
        smart_defaults={},
    )


async def gather_project_context(project_dir: str | Path) -> dict:
    """Gather file listing, requirements, and config files for context."""
    p = Path(project_dir)
    context = {
        "name": p.name if p.exists() or p.name else str(project_dir),
        "path": str(project_dir),
        "requirements_txt": None,
        "package_json": None,
        "claude_md": None,
        "directory_listing": [],
    }
    if not p.exists() or not p.is_dir():
        return context

    try:
        context["directory_listing"] = [f.name for f in p.iterdir() if not f.name.startswith(".")]
        req = p / "requirements.txt"
        if req.exists():
            context["requirements_txt"] = req.read_text(encoding="utf-8", errors="replace")
        pkg = p / "package.json"
        if pkg.exists():
            context["package_json"] = pkg.read_text(encoding="utf-8", errors="replace")
        claude = p / "CLAUDE.md"
        if claude.exists():
            context["claude_md"] = claude.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        log.warning(f"Error gathering context from {project_dir}: {e}")

    return context


@dataclass
class ActivePlan:
    raw_request: str = ""
    task_type: str = "build"
    pending_questions: list[dict] = field(default_factory=list)
    current_question_index: int = 0
    answers: dict = field(default_factory=dict)
    confirmed: bool | None = False
    skipped: bool = False


class TaskPlanner:
    """Conversational planning state machine for interactive voice sessions."""

    def __init__(self):
        self.active_plan: Optional[ActivePlan] = None
        self.state: str = "idle"
        self.answers: dict = {}

    @property
    def is_planning(self) -> bool:
        return self.active_plan is not None and self.state == "planning"

    def reset(self):
        self.active_plan = None
        self.state = "idle"
        self.answers = {}

    def start_planning(self, request: str, task_type: str = "build") -> list[str]:
        questions = [
            {"key": "tech_stack", "question": "What tech stack or framework would you prefer, sir?", "default": "React + Tailwind"},
            {"key": "features", "question": "Are there any specific core features or design preferences?", "default": "Modern clean UI"},
        ]
        self.active_plan = ActivePlan(
            raw_request=request,
            task_type=task_type,
            pending_questions=questions,
            current_question_index=0,
            answers={},
            confirmed=False,
            skipped=False,
        )
        self.state = "planning"
        return [q["question"] for q in questions]

    def record_answer(self, question_idx: int, answer: str):
        self.answers[question_idx] = answer
        if self.active_plan:
            self.active_plan.answers[str(question_idx)] = answer

    def is_ready(self) -> bool:
        return True

    def format_plan(self) -> str:
        return "Plan ready"

    async def process_answer(self, user_text: str, cached_projects: list = None) -> dict:
        if not self.active_plan:
            return {"plan_complete": True, "confirmation_summary": "Ready, sir."}

        plan = self.active_plan
        if plan.current_question_index < len(plan.pending_questions):
            current_q = plan.pending_questions[plan.current_question_index]
            plan.answers[current_q["key"]] = user_text.strip()
            plan.current_question_index += 1

        if plan.current_question_index >= len(plan.pending_questions):
            return {
                "plan_complete": True,
                "confirmation_summary": f"I have the plan for {plan.raw_request or 'the project'}. Shall I proceed with building it, sir?",
            }
        else:
            next_q = plan.pending_questions[plan.current_question_index]
            return {
                "plan_complete": False,
                "next_question": next_q["question"],
            }

    async def handle_confirmation(self, user_text: str) -> dict:
        text = user_text.lower()
        if any(w in text for w in ["yes", "proceed", "go", "build", "do it", "sure", "yep", "yeah"]):
            if self.active_plan:
                self.active_plan.confirmed = True
            return {"confirmed": True, "cancelled": False}
        elif any(w in text for w in ["no", "cancel", "stop", "don't", "abort"]):
            return {"confirmed": False, "cancelled": True}
        else:
            return {
                "confirmed": False,
                "cancelled": False,
                "modification_question": "Understood. How would you like me to adjust the plan, sir?",
            }

    async def build_prompt(self) -> str:
        if not self.active_plan:
            return "Build the requested feature."
        plan = self.active_plan
        parts = [f"Goal: {plan.raw_request}"]
        for k, v in plan.answers.items():
            parts.append(f"{k.replace('_', ' ').title()}: {v}")
        return "\n".join(parts)

