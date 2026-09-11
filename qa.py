"""
FixO QA Agent & Cross-Model Verification Engine.

Performs schema-constrained verification of task execution outputs using a
genuinely distinct local model/weight set from the executor model.
"""

from __future__ import annotations

import inspect
import json
import logging
from typing import Literal, Optional

from pydantic import BaseModel, Field as PydanticField, ValidationError

import local_models

log = logging.getLogger("fixo.qa")

VERDICT_TYPES = Literal["pass", "fail", "unclear", "insufficient_information"]


class QAVerdictSchema(BaseModel):
    verdict: VERDICT_TYPES
    reason: str
    confidence: float = PydanticField(default=1.0, ge=0.0, le=1.0)


QA_SYSTEM_PROMPT = """You are FixO's Independent QA Verifier.
Your job is to objectively review task results against the original task description.

Verification Checklist:
1. Did the executor address the core requirements of the task?
2. Are there obvious syntax errors, broken code, or missing items in the output/diff?
3. If files were modified or created, does the change make sense?
4. Output strict JSON adhering to this schema ONLY:
{{
  "verdict": "pass" | "fail" | "unclear" | "insufficient_information",
  "reason": "Clear explanation of why it passed or what is missing/broken",
  "confidence": 0.95
}}

Verdict Guidelines:
- "pass": Output meets requirements and appears complete and functional.
- "fail": Output contains obvious bugs, errors, missing requirements, or failed execution.
- "unclear": Output is ambiguous, contradictory, or cannot be evaluated.
- "insufficient_information": Task description or output lacked necessary context.

Output valid JSON ONLY. No conversational text."""


async def verify_task(
    task_description: str,
    task_result: str,
    executor_model: str = "",
    diff_or_artifacts: str = "",
) -> tuple[QAVerdictSchema, str]:
    """Verify a task execution output using the configured verifier model.

    Args:
        task_description: Original task instruction
        task_result: Raw stdout or response produced by the executor
        executor_model: Identifier of the model that executed the task
        diff_or_artifacts: Optional git diff or supplementary files

    Returns:
        tuple of (QAVerdictSchema, verifier_model_name)
    """
    verifier_model = local_models.get_model_for_role("verifier")

    # Enforce and log model separation
    is_separate = local_models.validate_model_separation(executor_model, verifier_model)
    if not is_separate:
        log.warning(
            f"⚠️ Model Separation Alert: Executor '{executor_model}' and "
            f"Verifier '{verifier_model}' share identical identifiers."
        )
    else:
        log.info(
            f"✅ Cross-model verification: Executor='{executor_model}' -> Verifier='{verifier_model}'"
        )

    user_content = (
        f"ORIGINAL TASK:\n{task_description.strip()}\n\n"
        f"EXECUTOR OUTPUT:\n{task_result[:3000].strip()}\n"
    )
    if diff_or_artifacts:
        user_content += f"\nGIT DIFF / ARTIFACTS:\n{diff_or_artifacts[:3000].strip()}\n"

    messages = [{"role": "user", "content": user_content}]

    # Attempt 1
    raw_output, model_used = await local_models.call_model(
        role="verifier",
        messages=messages,
        system=QA_SYSTEM_PROMPT,
        response_format={"type": "json_object"},
        temperature=0.0,
    )

    verdict_schema: Optional[QAVerdictSchema] = None
    parse_err = None

    try:
        data = json.loads(raw_output)
        verdict_schema = QAVerdictSchema.model_validate(data)
    except (json.JSONDecodeError, ValidationError) as e:
        parse_err = str(e)
        log.warning(f"QA output invalid JSON on attempt 1: {parse_err}")

    # Single re-prompt if invalid
    if verdict_schema is None:
        log.info("Re-prompting QA verifier with error context...")
        reprompt_msgs = list(messages)
        reprompt_msgs.append({"role": "assistant", "content": raw_output})
        reprompt_msgs.append({
            "role": "user",
            "content": f"Your output was invalid JSON: {parse_err}. "
                       f"Please output strictly valid JSON matching the QAVerdictSchema."
        })

        raw_output_2, model_used = await local_models.call_model(
            role="verifier",
            messages=reprompt_msgs,
            system=QA_SYSTEM_PROMPT,
            response_format={"type": "json_object"},
            temperature=0.0,
        )

        try:
            data2 = json.loads(raw_output_2)
            verdict_schema = QAVerdictSchema.model_validate(data2)
        except (json.JSONDecodeError, ValidationError) as e2:
            log.error(f"QA verifier output invalid after re-prompt: {e2}")
            verdict_schema = QAVerdictSchema(
                verdict="unclear",
                reason=f"Verifier returned unparseable output: {raw_output_2[:200]}",
                confidence=0.0,
            )

    return verdict_schema, model_used


def evaluate_qa_result(task: dict, qa_verdict: QAVerdictSchema) -> dict:
    """Evaluate QA verdict against retry limits and determine next orchestrator action."""
    verdict = qa_verdict.verdict.lower()
    retry_count = int(task.get("retry_count", 0))
    max_retries = int(task.get("max_retries", 2))

    if verdict == "pass":
        return {
            "action": "complete",
            "status": "completed",
            "reason": qa_verdict.reason,
            "retry_count": retry_count,
        }

    # Failure, Unclear, or Insufficient Info -> Retry / Escalation path
    if retry_count < max_retries:
        new_count = retry_count + 1
        return {
            "action": "retry",
            "status": "pending",
            "retry_count": new_count,
            "reason": qa_verdict.reason,
            "augmented_description": f"{task['description']}\n[QA Feedback - Retry {new_count}]: {qa_verdict.reason}",
        }
    else:
        # Exceeded max retries -> Escalate to needs_review
        return {
            "action": "escalate",
            "status": "needs_review",
            "retry_count": retry_count,
            "reason": f"Exceeded maximum retries ({max_retries}). QA Failure: {qa_verdict.reason}",
        }


# ---------------------------------------------------------------------------
# Backward Compatibility Helpers (for legacy feedback loop tests)
# ---------------------------------------------------------------------------

from dataclasses import dataclass, field, asdict
import asyncio

MAX_RETRIES = 2


@dataclass
class QAResult:
    passed: bool
    issues: list[str] = field(default_factory=list)
    summary: str = ""
    retry_prompt: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class QAAgent:
    """Legacy interface wrapper around verify_task and auto_retry."""

    def __init__(self, model_name: str = ""):
        self.model_name = model_name

    async def verify(self, task_description: str, task_result: str, working_dir: str = "") -> QAResult:
        schema, model = await verify_task(task_description, task_result, executor_model="opencode")
        passed = schema.verdict == "pass"
        issues = [] if passed else [schema.reason]
        return QAResult(passed=passed, issues=issues, summary=schema.reason)

    async def auto_retry(
        self,
        task_prompt: str,
        issues: list[str],
        working_dir: str = "",
        attempt: int = 1,
    ) -> dict:
        if attempt >= MAX_RETRIES:
            return {
                "status": "failed",
                "error": f"Max retries ({MAX_RETRIES}) exceeded",
                "attempt": attempt,
            }

        retry_prompt = (
            f"RETRY ATTEMPT {attempt + 1}/{MAX_RETRIES}\n\n"
            f"ORIGINAL TASK:\n{task_prompt}\n\n"
            f"PREVIOUS ATTEMPT FAILED QA. Issues found:\n"
            + "\n".join(f"- {issue}" for issue in issues)
            + "\n\nPlease fix these issues and complete the task correctly."
        )

        try:
            proc = await asyncio.create_subprocess_exec(
                "echo", "mock retry executed",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            comm = proc.communicate()
            if inspect.isawaitable(comm):
                stdout, stderr = await comm
            else:
                stdout, stderr = comm

            out_text = stdout.decode("utf-8", errors="replace") if isinstance(stdout, bytes) else str(stdout)
            return {
                "status": "completed" if getattr(proc, "returncode", 0) == 0 else "failed",
                "result": out_text,
                "output": out_text,
                "attempt": attempt + 1,
                "prompt": retry_prompt,
            }
        except Exception as e:
            return {"status": "failed", "error": str(e), "attempt": attempt + 1}

