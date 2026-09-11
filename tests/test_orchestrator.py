import json
import pytest
from pathlib import Path

import local_models
import qa
from orchestrator import Orchestrator
from dispatch_registry import DispatchRegistry
from skills_ingest import SkillManifest


@pytest.mark.asyncio
async def test_orchestrator_multi_step_dispatch(monkeypatch, tmp_path):
    reg = DispatchRegistry()
    plan_id = reg.create_plan("Test multi-step execution")

    # Task 1: calendar task
    t1_id = reg.create_plan_task(
        plan_id=plan_id,
        sequence_index=1,
        description="Check upcoming meetings",
        agent_type="calendar",
        depends_on=[],
    )

    # Task 2: skill task
    t2_id = reg.create_plan_task(
        plan_id=plan_id,
        sequence_index=2,
        description="Run performance check",
        agent_type="skill_task",
        depends_on=[t1_id],
    )

    # Mock calendar access
    import calendar_access
    async def mock_get_todays_events():
        return [{"title": "Team Standup", "start": "10:00 AM", "calendar": "Work"}]
    monkeypatch.setattr(calendar_access, "get_todays_events", mock_get_todays_events)

    # Mock local models
    async def fake_call_model(*args, **kwargs):
        return "Performance metrics: 60fps, 0 dropped frames", "mock/executor"
    monkeypatch.setattr(local_models, "call_model", fake_call_model)

    # Mock QA to always pass
    async def fake_verify_task(*args, **kwargs):
        return qa.QAVerdictSchema(verdict="pass", reason="Verification clean", confidence=1.0), "mock/verifier"
    monkeypatch.setattr(qa, "verify_task", fake_verify_task)

    orchestrator = Orchestrator(check_interval=0.1)
    orchestrator.start_plan(plan_id)

    # Step 1: Should execute Task 1
    await orchestrator.step_plan(plan_id)
    t1 = reg.get_plan_task(t1_id)
    assert t1["status"] == "completed"
    assert t1["qa_verdict"] == "pass"

    # Step 2: Should execute Task 2 (now that Task 1 is completed)
    await orchestrator.step_plan(plan_id)
    t2 = reg.get_plan_task(t2_id)
    assert t2["status"] == "completed"
    assert t2["qa_verdict"] == "pass"

    # Step 3: All tasks complete -> Plan marked completed
    await orchestrator.step_plan(plan_id)
    plan = reg.get_plan(plan_id)
    assert plan["status"] == "completed"


@pytest.mark.asyncio
async def test_orchestrator_captures_work_mode_output_and_diff(monkeypatch, tmp_path):
    reg = DispatchRegistry()
    plan_id = reg.create_plan("Build component")
    task_id = reg.create_plan_task(
        plan_id=plan_id,
        sequence_index=1,
        description="Implement navbar component",
        agent_type="work_mode",
    )

    # Mock WorkSession
    import work_mode
    class MockWorkSession:
        async def start(self, *args, **kwargs):
            pass
        async def send(self, prompt):
            return "Built Navbar.tsx successfully"
        async def stop(self):
            pass

    monkeypatch.setattr(work_mode, "WorkSession", MockWorkSession)

    # Mock git diff extraction
    orchestrator = Orchestrator(check_interval=0.1)
    async def mock_diff(pdir):
        return "+ export function Navbar() { return <nav></nav>; }"
    monkeypatch.setattr(orchestrator, "_extract_git_diff", mock_diff)

    # Mock QA
    async def fake_verify_task(task_description, task_result, executor_model, diff_or_artifacts):
        assert "Navbar" in task_result
        assert "export function Navbar" in diff_or_artifacts
        return qa.QAVerdictSchema(verdict="pass", reason="Diff looks good", confidence=1.0), "mock/verifier"
    monkeypatch.setattr(qa, "verify_task", fake_verify_task)

    orchestrator.start_plan(plan_id)
    await orchestrator.step_plan(plan_id)

    task = reg.get_plan_task(task_id)
    assert task["status"] == "completed"
    assert task["result"]["output"] == "Built Navbar.tsx successfully"
    assert "export function Navbar" in task["result"]["diff"]


@pytest.mark.asyncio
async def test_orchestrator_crash_resumability(monkeypatch):
    reg = DispatchRegistry()
    plan_id = reg.create_plan("Resumable Plan", status="running")

    # Task 1 already completed before crash
    t1_id = reg.create_plan_task(
        plan_id=plan_id,
        sequence_index=1,
        description="Step 1 already done",
        agent_type="system_action",
    )
    reg.update_plan_task(t1_id, status="completed", qa_verdict="pass")

    # Task 2 pending
    t2_id = reg.create_plan_task(
        plan_id=plan_id,
        sequence_index=2,
        description="Step 2 to resume",
        agent_type="notes",
        depends_on=[t1_id],
    )

    # Mock notes
    import notes_access
    async def mock_get_recent_notes(limit=5):
        return [{"id": "n1", "name": "Sprint Notes"}]
    monkeypatch.setattr(notes_access, "get_recent_notes", mock_get_recent_notes)

    # Mock QA
    async def fake_verify_task(*args, **kwargs):
        return qa.QAVerdictSchema(verdict="pass", reason="Notes read successfully", confidence=1.0), "mock/verifier"
    monkeypatch.setattr(qa, "verify_task", fake_verify_task)

    # New orchestrator instance simulates restart
    new_orchestrator = Orchestrator(check_interval=0.1)

    # Active plans on startup includes our running plan
    active_plans = reg.get_active_plans()
    assert any(p["id"] == plan_id for p in active_plans)

    # Step executes Task 2 without touching Task 1
    await new_orchestrator.step_plan(plan_id)
    t1_after = reg.get_plan_task(t1_id)
    t2_after = reg.get_plan_task(t2_id)

    assert t1_after["status"] == "completed"
    assert t2_after["status"] == "completed"

    # Next step finishes the plan
    await new_orchestrator.step_plan(plan_id)
    assert reg.get_plan(plan_id)["status"] == "completed"


@pytest.mark.asyncio
async def test_orchestrator_plan_cancellation():
    reg = DispatchRegistry()
    plan_id = reg.create_plan("Plan to cancel")
    t1_id = reg.create_plan_task(plan_id=plan_id, sequence_index=1, description="Task 1", agent_type="notes")
    t2_id = reg.create_plan_task(plan_id=plan_id, sequence_index=2, description="Task 2", agent_type="notes", depends_on=[t1_id])

    orchestrator = Orchestrator(check_interval=0.1)
    orchestrator.start_plan(plan_id)

    # Cancel plan
    res = orchestrator.cancel_plan(plan_id, reason="User clicked cancel")
    assert res["status"] == "failed"

    plan = reg.get_plan(plan_id)
    assert plan["status"] == "failed"
    assert plan["cancellation_reason"] == "User clicked cancel"

    t1 = reg.get_plan_task(t1_id)
    t2 = reg.get_plan_task(t2_id)
    assert t1["status"] == "failed"
    assert t2["status"] == "failed"


@pytest.mark.asyncio
async def test_orchestrator_qa_failure_escalates_plan(monkeypatch):
    reg = DispatchRegistry()
    plan_id = reg.create_plan("Flaky Plan")
    t1_id = reg.create_plan_task(
        plan_id=plan_id,
        sequence_index=1,
        description="Task that will fail",
        agent_type="system_action",
        max_retries=1,  # 1 retry max
    )

    # Mock QA to always fail
    async def fake_verify_task(*args, **kwargs):
        return qa.QAVerdictSchema(verdict="fail", reason="Critical error detected", confidence=0.9), "mock/verifier"
    monkeypatch.setattr(qa, "verify_task", fake_verify_task)

    orchestrator = Orchestrator(check_interval=0.1)
    orchestrator.start_plan(plan_id)

    # Attempt 1: Fails QA -> Retry count becomes 1, status reset to pending
    await orchestrator.step_plan(plan_id)
    t1_attempt1 = reg.get_plan_task(t1_id)
    assert t1_attempt1["retry_count"] == 1
    assert t1_attempt1["status"] == "pending"

    # Attempt 2: Fails QA again -> Exceeds max_retries (1) -> Escalates to needs_review
    await orchestrator.step_plan(plan_id)
    t1_attempt2 = reg.get_plan_task(t1_id)
    assert t1_attempt2["status"] == "needs_review"

    plan = reg.get_plan(plan_id)
    assert plan["status"] == "needs_review"
