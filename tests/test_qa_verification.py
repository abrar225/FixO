import json
import pytest

import local_models
from qa import verify_task, evaluate_qa_result, QAVerdictSchema
from local_models import validate_model_separation, get_model_for_role


def test_qa_model_separation():
    exec_model = "ollama/qwen2.5-coder:14b"
    verif_model = "ollama/gemma2:2b"
    assert validate_model_separation(exec_model, verif_model) is True
    assert validate_model_separation(exec_model, exec_model) is False


@pytest.mark.asyncio
async def test_qa_verifier_calls_distinct_model(monkeypatch):
    called_models = []

    async def fake_call_model(*args, **kwargs):
        role = kwargs.get("role") or args[0]
        model = local_models.get_model_for_role(role)
        called_models.append(model)
        return json.dumps({
            "verdict": "pass",
            "reason": "Code meets all requirements cleanly",
            "confidence": 0.98,
        }), model

    monkeypatch.setattr(local_models, "call_model", fake_call_model)

    executor_model = "ollama/qwen2.5-coder:14b"
    verdict, verifier_model = await verify_task(
        task_description="Build helper function",
        task_result="def helper(): return True",
        executor_model=executor_model,
    )

    assert verdict.verdict == "pass"
    assert verifier_model != executor_model
    assert bool(verifier_model)


def test_qa_evaluation_pass():
    task = {"id": 1, "description": "Write tests", "retry_count": 0, "max_retries": 2}
    verdict = QAVerdictSchema(verdict="pass", reason="Tests look complete", confidence=0.95)
    decision = evaluate_qa_result(task, verdict)
    assert decision["action"] == "complete"
    assert decision["status"] == "completed"


def test_qa_evaluation_retry_and_escalate():
    task = {"id": 1, "description": "Write tests", "retry_count": 0, "max_retries": 2}
    verdict_fail = QAVerdictSchema(verdict="fail", reason="Missing edge case tests", confidence=0.9)

    # First retry
    d1 = evaluate_qa_result(task, verdict_fail)
    assert d1["action"] == "retry"
    assert d1["retry_count"] == 1
    assert "Missing edge case" in d1["augmented_description"]

    # Second retry
    task["retry_count"] = 1
    d2 = evaluate_qa_result(task, verdict_fail)
    assert d2["action"] == "retry"
    assert d2["retry_count"] == 2

    # Third failure -> exceeds max_retries=2 -> escalate
    task["retry_count"] = 2
    d3 = evaluate_qa_result(task, verdict_fail)
    assert d3["action"] == "escalate"
    assert d3["status"] == "needs_review"
    assert "Exceeded maximum retries" in d3["reason"]


@pytest.mark.asyncio
async def test_qa_reprompts_on_invalid_output(monkeypatch):
    calls = []

    async def fake_call_model(*args, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return "This code looks okay I guess.", "mock/gemma-verifier"
        return json.dumps({
            "verdict": "pass",
            "reason": "All checks passed",
            "confidence": 1.0,
        }), "mock/gemma-verifier"

    monkeypatch.setattr(local_models, "call_model", fake_call_model)

    verdict, model_used = await verify_task("Implement sorting", "def sort(l): return sorted(l)", "mock/executor")
    assert len(calls) == 2
    assert verdict.verdict == "pass"
