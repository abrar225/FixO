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

    # OmniRoute (AI Gateway)
    omniroute_api_key: str = Field(default_factory=lambda: os.getenv("OMNIROUTE_API_KEY", ""))
    omniroute_base_url: str = Field(default_factory=lambda: os.getenv("OMNIROUTE_BASE_URL", "http://localhost:20128/v1"))
    omniroute_model: str = Field(default_factory=lambda: os.getenv("OMNIROUTE_MODEL", "openai/gpt-4o-mini"))
    use_omniroute: bool = Field(default_factory=lambda: bool(os.getenv("OMNIROUTE_API_KEY") and os.getenv("OMNIROUTE_BASE_URL")))

    # Personality & Identity
    user_name: str = Field(default_factory=lambda: os.getenv("USER_NAME", "sir"))

    # Local Brain & Ollama
    ollama_host: str = Field(default_factory=lambda: os.getenv("OLLAMA_HOST", "http://localhost:11434"))
    ollama_model: str = Field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama3.1:8b"))
    opencode_model: str = Field(default_factory=lambda: os.getenv("OPENCODE_MODEL", "qwen2.5-coder:7b"))
    use_local_brain: bool = Field(default_factory=lambda: _get_bool("USE_LOCAL_BRAIN", False))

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

    model_config = ConfigDict(arbitrary_types_allowed=True)


# Global settings singleton
settings = Settings()
