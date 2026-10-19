"""
Core Configuration & Environment Settings for FixO Native.

Uses Pydantic to validate environment variables, paths, model endpoints, and runtime flags.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional
from pydantic import BaseModel, Field, ConfigDict

# Load .env from project root if present
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ENV_PATH = REPO_ROOT / ".env"

if ENV_PATH.exists():
    for line in ENV_PATH.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            key = k.strip()
            val = v.strip().strip('"').strip("'")
            if key not in os.environ:
                os.environ[key] = val

# Add common bin paths for macOS
for p in ["/usr/local/bin", "/opt/homebrew/bin"]:
    if p not in os.environ.get("PATH", ""):
        os.environ["PATH"] = f"{p}:{os.environ.get('PATH', '')}"

# Prevent LiteLLM from hanging 12s on startup fetching remote GitHub model cost map
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")


def _get_bool(key: str, default: bool = False) -> bool:
    val = os.getenv(key)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def _get_float(key: str, default: float) -> float:
    try:
        val = os.getenv(key)
        return float(val) if val is not None else default
    except (ValueError, TypeError):
        return default


def _get_int(key: str, default: int) -> int:
    try:
        val = os.getenv(key)
        return int(val) if val is not None else default
    except (ValueError, TypeError):
        return default


class Settings(BaseModel):
    # Paths
    repo_root: Path = Field(default_factory=lambda: REPO_ROOT)
    data_dir: Path = Field(default_factory=lambda: REPO_ROOT / "data")
    db_path: Path = Field(default_factory=lambda: REPO_ROOT / "data" / "jarvis.db")
    models_dir: Path = Field(default_factory=lambda: REPO_ROOT / "data" / "models")

    # API Keys
    groq_api_key: str = Field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    gemini_api_key: str = Field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    nvidia_api_key: str = Field(default_factory=lambda: os.getenv("NVIDIA_API_KEY", ""))
    firecrawl_api_key: str = Field(default_factory=lambda: os.getenv("FIRECRAWL_API_KEY", ""))

    # OmniRoute (AI Gateway) — the single cloud entry point.
    # Every cloud model must be addressed *through* the gateway, because it owns
    # the 5 free Google AI Studio keys, the 5 free Groq keys and the 2 Antigravity
    # pro connections, and it rotates between them itself. The `openai/` prefix is
    # litellm's marker for "generic OpenAI-compatible endpoint"; without it litellm
    # routes `gemini/...` or `groq/...` straight to that vendor and silently skips
    # the gateway (measured: it did exactly that).
    omniroute_api_key: str = Field(default_factory=lambda: os.getenv("OMNIROUTE_API_KEY", ""))
    omniroute_base_url: str = Field(default_factory=lambda: os.getenv("OMNIROUTE_BASE_URL", "http://localhost:20128/v1"))
    omniroute_model: str = Field(default_factory=lambda: os.getenv("OMNIROUTE_MODEL", "openai/groq/openai/gpt-oss-120b"))
    vision_model: str = Field(default_factory=lambda: os.getenv("VISION_MODEL", "openai/gemini/gemini-2.5-flash"))
    use_omniroute: bool = Field(default_factory=lambda: bool(os.getenv("OMNIROUTE_API_KEY") and os.getenv("OMNIROUTE_BASE_URL")))

    # Free tier first: it is the bulk of the quota and, at ~1-3 s to first token,
    # the only part fast enough to carry a spoken conversation.
    cloud_free_models: list[str] = Field(default_factory=lambda: [
        m.strip() for m in os.getenv(
            "FIXO_CLOUD_FREE_MODELS",
            "openai/groq/openai/gpt-oss-120b,openai/gemini/gemini-2.5-flash,openai/auto/best-free",
        ).split(",") if m.strip()
    ])
    # Antigravity pro last, and only ever this one model: those accounts carry the
    # user's day-to-day coding load, so FixO must not spread across pro models.
    cloud_pro_models: list[str] = Field(default_factory=lambda: [
        m.strip() for m in os.getenv("FIXO_CLOUD_PRO_MODELS", "openai/agy/gemini-3.6-flash-low").split(",")
        if m.strip()
    ])

    # Personality & Identity
    user_name: str = Field(default_factory=lambda: os.getenv("USER_NAME", "sir"))

    # Local Brain & Ollama
    # ollama_model is FixO's last-resort brain. The coding engines read
    # OPENCODE_MODEL / OLLAMA_MODEL themselves (work_mode.py, actions.py); they
    # must not inherit a chat model as a coder, so there is no alias here.
    ollama_host: str = Field(default_factory=lambda: os.getenv("OLLAMA_HOST", "http://localhost:11434"))
    ollama_model: str = Field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama3.1:8b"))
    use_local_brain: bool = Field(default_factory=lambda: _get_bool("USE_LOCAL_BRAIN", False))
    local_min_available_gb: float = Field(default_factory=lambda: _get_float("FIXO_LOCAL_MIN_AVAILABLE_GB", 2.2))

    # STT & Wake Word
    use_native_stt: bool = Field(default_factory=lambda: _get_bool("USE_NATIVE_STT", False))
    wake_engine: bool = Field(default_factory=lambda: _get_bool("WAKE_ENGINE", True))
    wake_provisional_s: float = Field(default_factory=lambda: _get_float("FIXO_WAKE_PROVISIONAL_S", 3.0))

    # TTS
    tts_engine: str = Field(default_factory=lambda: os.getenv("TTS_ENGINE", "auto").lower())
    tts_voice: str = Field(default_factory=lambda: os.getenv("FIXO_TTS_VOICE", "bm_george"))
    tts_speed: float = Field(default_factory=lambda: _get_float("FIXO_TTS_SPEED", 1.0))
    say_voice: str = Field(default_factory=lambda: os.getenv("SAY_VOICE", "Daniel"))

    # Server Ports
    server_port: int = Field(default_factory=lambda: _get_int("PORT", 8340))
    server_host: str = Field(default_factory=lambda: os.getenv("HOST", "127.0.0.1"))

    # Native IPC
    native_ipc_socket: str = Field(default="/tmp/fixo_native.sock")

    # Jev System One (TypeSafe AI via Experiential Labs)
    jev_enabled: bool = Field(default_factory=lambda: _get_bool("FIXO_JEV_ENABLED", True))
    experiential_api_key: str = Field(default_factory=lambda: os.getenv("EXPERIENTIAL_API_KEY", ""))
    experiential_base_url: str = Field(
        default_factory=lambda: os.getenv("EXPERIENTIAL_BASE_URL", "https://api.experientiallabs.ai/v1/systemone")
    )
    jev_model: str = Field(default_factory=lambda: os.getenv("FIXO_JEV_MODEL", "jev-latest"))
    jev_timeout_s: float = Field(default_factory=lambda: _get_float("FIXO_JEV_TIMEOUT_S", 2.0))
    jev_cooldown_s: float = Field(default_factory=lambda: _get_float("FIXO_JEV_COOLDOWN_S", 60.0))

    model_config = ConfigDict(arbitrary_types_allowed=True)


# Global settings singleton
settings = Settings()
