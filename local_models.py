"""
FixO Local Model Runtime & Role Router.

Provides standard local-first model calling for FixO's Planner, Orchestrator,
and QA verifier. Enforces strict executor-verifier model separation.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Optional

import litellm

log = logging.getLogger("fixo.local_models")

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
# Ollama binds IPv4-only; litellm's async connector hangs on localhost->::1.
if "localhost" in OLLAMA_HOST:
    OLLAMA_HOST = OLLAMA_HOST.replace("localhost", "127.0.0.1")

USE_OMNIROUTE = os.getenv("USE_OMNIROUTE", "true").lower() in ("true", "1", "yes")
ALLOW_LOCAL_FALLBACK = os.getenv("ALLOW_LOCAL_FALLBACK", "false").lower() in ("true", "1", "yes")
_cloud_default = "openai/auto" if USE_OMNIROUTE else ("ollama/llama3.1:8b" if ALLOW_LOCAL_FALLBACK else "groq/llama-3.3-70b-versatile")

PLANNER_MODEL = os.getenv("FIXO_PLANNER_MODEL", os.getenv("PLANNER_MODEL", _cloud_default))
EXECUTOR_MODEL = os.getenv("FIXO_EXECUTOR_MODEL", os.getenv("EXECUTOR_MODEL", _cloud_default))
VERIFIER_MODEL = os.getenv("FIXO_VERIFIER_MODEL", os.getenv("VERIFIER_MODEL", _cloud_default))
BASE_MODEL = os.getenv("FIXO_BASE_MODEL", os.getenv("BASE_MODEL", _cloud_default))


def get_model_for_role(role: str) -> str:
    """Resolve configured model identifier for a specific agent role."""
    r = role.lower().strip()
    if r in ("planner", "plan"):
        return os.getenv("FIXO_PLANNER_MODEL", os.getenv("PLANNER_MODEL", PLANNER_MODEL))
    if r in ("executor", "exec", "worker", "skill_task"):
        return os.getenv("FIXO_EXECUTOR_MODEL", os.getenv("EXECUTOR_MODEL", EXECUTOR_MODEL))
    if r in ("verifier", "qa", "reviewer"):
        return os.getenv("FIXO_VERIFIER_MODEL", os.getenv("VERIFIER_MODEL", VERIFIER_MODEL))
    if r in ("base", "routing", "fast"):
        return os.getenv("FIXO_BASE_MODEL", os.getenv("BASE_MODEL", BASE_MODEL))

    # If already a model string (e.g. "ollama/foo" or "groq/bar")
    if "/" in role or ":" in role:
        return role

    return os.getenv("FIXO_BASE_MODEL", BASE_MODEL)


def validate_model_separation(executor_model: str, verifier_model: str) -> bool:
    """Verify that executor model and verifier model are genuinely distinct."""
    exec_clean = (executor_model or "").strip().lower()
    verif_clean = (verifier_model or "").strip().lower()
    if not exec_clean or not verif_clean:
        return True
    return exec_clean != verif_clean


# ---------------------------------------------------------------------------
# Role-model probe (Phase 3.1)

def installed_ollama_models() -> set[str]:
    """Names of models currently available in the local Ollama instance."""
    import httpx
    try:
        r = httpx.get(f"{OLLAMA_HOST}/api/tags", timeout=3.0)
        r.raise_for_status()
        return {m.get("name", "") for m in r.json().get("models", [])}
    except Exception as e:
        log.debug(f"ollama tags probe failed: {e}")
        return set()


def probe_role_models(warm: bool = True) -> dict:
    """Validate each configured role model exists; optionally warm local ones.

    Returns {role: {"model": str, "ok": bool, "note": str}}.
    """
    roles = {
        "planner": PLANNER_MODEL,
        "executor": EXECUTOR_MODEL,
        "verifier": VERIFIER_MODEL,
        "base": BASE_MODEL,
    }
    installed = installed_ollama_models()
    report: dict[str, dict] = {}
    for role, model in roles.items():
        entry = {"model": model, "ok": True, "note": "cloud/gateway"}
        if model.startswith("ollama/"):
            name = model.split("/", 1)[1]
            bare = name.split(":")[0]
            if name in installed or f"{bare}:latest" in installed:
                entry.update(ok=True, note="installed")
                if warm:
                    entry["note"] = _warm_ollama(name)
            else:
                entry.update(ok=False, note=f"MISSING from ollama ({', '.join(sorted(installed)) or 'none'})")
        report[role] = entry
        if not entry["ok"]:
            log.warning("Role model probe: %s -> %s unavailable: %s", role, model, entry["note"])
    return report


def _warm_ollama(name: str) -> str:
    """Load a model into memory with a capped context (avoids first-call stall
    and the 128K-context OOM that kills Ollama on 16GB machines).
    Long budget: cold-loading ~5GB on a busy 16GB Mac can take minutes, and a
    client timeout mid-load makes Ollama ABORT the load (cold-load death loop)."""
    import httpx
    try:
        r = httpx.post(
            f"{OLLAMA_HOST}/api/generate",
            json={"model": name, "prompt": "OK", "max_tokens": 4,
                  "keep_alive": "60m",
                  "options": {"num_ctx": 4096}},
            timeout=300.0,
        )
        ok = r.status_code == 200
        return "warmed" if ok else f"warm failed: HTTP {r.status_code}"
    except Exception as e:
        return f"warm failed: {str(e)[:80]}"


def clean_model_output(raw_content: str) -> str:
    """Clean model response by removing thinking tokens while preserving content."""
    if not raw_content:
        return ""
    text = re.sub(r"<think>.*?</think>", "", raw_content, flags=re.DOTALL).strip()
    text = re.sub(r"<think>.*$", "", text, flags=re.DOTALL).strip()
    return text


async def call_model(
    role: str,
    messages: list[dict],
    system: str = "",
    response_format: dict | None = None,
    max_tokens: int = 1500,
    temperature: float = 0.2,
    timeout: float = 60.0,
    model_override: str | None = None,
) -> tuple[str, str]:
    """Call a local model assigned to a role.

    Args:
        role: Role name ("planner", "executor", "verifier", "base")
        messages: Conversation messages list
        system: Optional system prompt
        response_format: Optional format dict (e.g. {"type": "json_object"})
        max_tokens: Max tokens to generate
        temperature: Sampling temperature
        timeout: Subprocess/HTTP timeout in seconds
        model_override: Optional model name to override role lookup

    Returns:
        tuple of (response_text, model_name_used)
    """
    model_name = model_override or get_model_for_role(role)
    full_messages = []
    if system:
        full_messages.append({"role": "system", "content": system})
    full_messages.extend(messages)

    kwargs = {
        "model": model_name,
        "messages": full_messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "timeout": timeout,
    }

    if response_format:
        kwargs["response_format"] = response_format

    if model_name.startswith("ollama/"):
        kwargs["api_base"] = OLLAMA_HOST
        kwargs["num_ctx"] = 2048
        kwargs["extra_body"] = {"options": {"num_ctx": 2048}, "keep_alive": "2m"}
    elif model_name.startswith("openai/") or model_name == "auto":
        kwargs["api_base"] = os.getenv("OMNIROUTE_BASE_URL", "http://localhost:20128/v1")
        kwargs["api_key"] = os.getenv("OMNIROUTE_API_KEY", "omniroute-default")

    try:
        response = await litellm.acompletion(**kwargs)
        content = ""
        if response and hasattr(response, "choices") and response.choices:
            content = response.choices[0].message.content or ""
        cleaned = clean_model_output(content)
        return cleaned, model_name
    except Exception as exc:
        err_str = str(exc).lower()
        if not model_name.startswith("ollama/") and ("rate" in err_str or "429" in err_str or "limit" in err_str or "quota" in err_str):
            log.warning(f"OmniRoute cloud rate-limit hit for {model_name} (role={role}). Cascading to cloud providers: {exc}")
            groq_key = os.getenv("GROQ_API_KEY")
            gemini_key = os.getenv("GEMINI_API_KEY")
            if groq_key:
                try:
                    fallback_model = "groq/llama-3.3-70b-versatile"
                    f_kw = dict(kwargs)
                    f_kw["model"] = fallback_model
                    f_kw.pop("api_base", None)
                    f_kw.pop("api_key", None)
                    response = await litellm.acompletion(**f_kw)
                    content = response.choices[0].message.content if response and response.choices else ""
                    return clean_model_output(content), fallback_model
                except Exception as g_err:
                    log.warning(f"Groq cloud fallback failed: {g_err}")
            if gemini_key:
                try:
                    fallback_model = "gemini/gemini-2.5-flash"
                    f_kw = dict(kwargs)
                    f_kw["model"] = fallback_model
                    f_kw.pop("api_base", None)
                    f_kw.pop("api_key", None)
                    response = await litellm.acompletion(**f_kw)
                    content = response.choices[0].message.content if response and response.choices else ""
                    return clean_model_output(content), fallback_model
                except Exception as gem_err:
                    log.warning(f"Gemini cloud fallback failed: {gem_err}")

            if ALLOW_LOCAL_FALLBACK:
                fallback_model = "ollama/llama3.1:8b"
                fallback_kw = dict(kwargs)
                fallback_kw["model"] = fallback_model
                fallback_kw["api_base"] = OLLAMA_HOST
                fallback_kw["num_ctx"] = 2048
                fallback_kw["extra_body"] = {"options": {"num_ctx": 2048}, "keep_alive": "2m"}
                fallback_kw.pop("api_key", None)
                try:
                    response = await litellm.acompletion(**fallback_kw)
                    content = response.choices[0].message.content if response and response.choices else ""
                    return clean_model_output(content), fallback_model
                except Exception as fb_exc:
                    log.error(f"Local Ollama fallback also failed: {fb_exc}")
                    raise fb_exc
            raise exc
