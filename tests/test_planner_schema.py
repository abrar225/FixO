import json
import pytest

import local_models
from planner import decompose_goal, PlanResponseSchema, TaskPlanItem
from skills_ingest import SkillManifest
from dispatch_registry import DispatchRegistry


@pytest.mark.asyncio
async def test_planner_valid_json_decomposition(monkeypatch):
    mock_plan_json = json.dumps({
        "status": "plan",
        "missing_info": None,
        "tasks": [
            {
                "sequence_index": 1,
                "description": "Check todays calendar for meetings",
                "agent_type": "calendar",
                "skill_name": None,
                "depends_on_indices": [],
            },
            {
                "sequence_index": 2,
                "description": "Build modern login component in React",
                "agent_type": "work_mode",
                "skill_name": None,
                "depends_on_indices": [1],
            }
        ]
    })

    async def fake_call_model(*args, **kwargs):
        return mock_plan_json, "mock/qwen-planner"

    monkeypatch.setattr(local_models, "call_model", fake_call_model)

    plan_schema, model_used, plan_id = await decompose_goal("Check schedule and start building auth", approved_skills=[])
    assert plan_schema.status == "plan"
    assert len(plan_schema.tasks) == 2
    assert model_used == "mock/qwen-planner"
    assert plan_id is not None

    reg = DispatchRegistry()
    plan_rec = reg.get_plan(plan_id)
    assert plan_rec["status"] == "draft"

    tasks = reg.get_tasks_for_plan(plan_id)
    assert len(tasks) == 2
    assert tasks[0]["agent_type"] == "calendar"
    assert tasks[1]["agent_type"] == "work_mode"
    # Verify dependency resolution mapped sequence index 1 to task 0's actual db ID
    assert tasks[1]["depends_on"] == [tasks[0]["id"]]


@pytest.mark.asyncio
async def test_planner_abstention_on_ambiguous_goal(monkeypatch):
    mock_abstain_json = json.dumps({
        "status": "insufficient_information",
        "missing_info": "User requested 'do that thing' without specifying which project or action to take.",
        "tasks": [],
    })

    async def fake_call_model(*args, **kwargs):
        return mock_abstain_json, "mock/qwen-planner"

    monkeypatch.setattr(local_models, "call_model", fake_call_model)

    plan_schema, model_used, plan_id = await decompose_goal("do that thing please", approved_skills=[])
    assert plan_schema.status == "insufficient_information"
    assert "User requested" in plan_schema.missing_info
    assert len(plan_schema.tasks) == 0


@pytest.mark.asyncio
async def test_planner_reprompt_on_invalid_output(monkeypatch):
    calls = []

    async def fake_call_model(*args, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            # First attempt: invalid free-text
            return "Here is my plan: First do step 1, then step 2.", "mock/qwen-planner"
        # Second attempt: valid schema JSON
        return json.dumps({
            "status": "plan",
            "missing_info": None,
            "tasks": [
                {
                    "sequence_index": 1,
                    "description": "Read notes",
                    "agent_type": "notes",
                    "skill_name": None,
                    "depends_on_indices": [],
                }
            ]
        }), "mock/qwen-planner"

    monkeypatch.setattr(local_models, "call_model", fake_call_model)

    plan_schema, model_used, plan_id = await decompose_goal("Check my notes", approved_skills=[])
    assert len(calls) == 2
    assert plan_schema.status == "plan"
    assert len(plan_schema.tasks) == 1
    assert plan_schema.tasks[0].agent_type == "notes"


@pytest.mark.asyncio
async def test_planner_escalates_on_repeated_invalid_output(monkeypatch):
    async def fake_call_model(*args, **kwargs):
        return "Still invalid text without JSON", "mock/qwen-planner"

    monkeypatch.setattr(local_models, "call_model", fake_call_model)

    plan_schema, model_used, plan_id = await decompose_goal("Do some task", approved_skills=[])
    assert plan_schema.status == "insufficient_information"
    assert "invalid" in plan_schema.missing_info.lower()

    reg = DispatchRegistry()
    plan_rec = reg.get_plan(plan_id)
    assert plan_rec["status"] == "needs_review"


@pytest.mark.asyncio
async def test_planner_skill_matching_and_fallback(monkeypatch, tmp_path):
    reg = DispatchRegistry()
    skill_id = reg.register_skill(
        name="react-perf",
        description="Optimize React rendering performance",
        status="approved",
        local_path=str(tmp_path),
    )

    approved_manifests = [
        SkillManifest(
            name="react-perf",
            description="Optimize React rendering performance",
            local_path=str(tmp_path),
        )
    ]

    mock_plan_json = json.dumps({
        "status": "plan",
        "missing_info": None,
        "tasks": [
            {
                "sequence_index": 1,
                "description": "Profile react components",
                "agent_type": "skill_task",
                "skill_name": "react-perf",  # Approved
                "depends_on_indices": [],
            },
            {
                "sequence_index": 2,
                "description": "Scaffold marketing campaign",
                "agent_type": "skill_task",
                "skill_name": "unapproved-marketing-skill",  # Hallucinated / Unapproved
                "depends_on_indices": [1],
            }
        ]
    })

    async def fake_call_model(*args, **kwargs):
        return mock_plan_json, "mock/qwen-planner"

    monkeypatch.setattr(local_models, "call_model", fake_call_model)

    plan_schema, model_used, plan_id = await decompose_goal("Optimize react and plan marketing", approved_skills=approved_manifests)

    tasks = reg.get_tasks_for_plan(plan_id)
    assert len(tasks) == 2

    # Task 1: Approved skill
    assert tasks[0]["agent_type"] == "skill_task"
    assert tasks[0]["skill_id"] == skill_id

    # Task 2: Unapproved skill stripped, fallen back to native agent_type
    assert tasks[1]["skill_id"] is None
    assert tasks[1]["agent_type"] in ("system_action", "work_mode")
