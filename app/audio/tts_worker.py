"""
Dedicated ProcessPoolExecutor for Non-Blocking Kokoro-82M TTS Synthesis.

Ensures that CPU-bound ONNX graph evaluations never starve the main asyncio event loop.
"""

from __future__ import annotations

import asyncio
import io
import logging
import os
import re
import subprocess
import tempfile
import threading
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from app.core.config import settings

log = logging.getLogger("fixo.tts_worker")
logging.getLogger("phonemizer").setLevel(logging.ERROR)

# Shared ThreadPoolExecutor across the daemon (ONNX C++ runtime & `say` subprocess both release GIL,
# and threads never leak POSIX semaphores on SIGINT/Ctrl+C shutdown).
_executor: Optional[ThreadPoolExecutor] = None
_kokoro_lock = threading.Lock()

# Worker-local Kokoro model cache
_worker_kokoro = None
_worker_kokoro_failed = False


def _get_executor() -> ThreadPoolExecutor:
    global _executor
    if _executor is None:
        _executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="fixo_tts")
    return _executor


def shutdown_tts_executor() -> None:
    """Cleanly shut down the TTS executor."""
    global _executor
    if _executor is not None:
        try:
            _executor.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
        _executor = None


def _sanitize_for_tts(text: str) -> str:
    """Sanitize text for speech synthesis."""
    clean = text or ""
    # Strip any action tags (including spaces or arguments inside brackets)
    clean = re.sub(r"\[\s*(?:ACTION|TOOL|EXEC)\s*:[^\]]*\]", "", clean, flags=re.IGNORECASE)
    # Strip leaked JSON parameter assignments (e.g. layers=[{"id":"satellites"}] scope={"auto":true})
    clean = re.sub(r"\b[a-zA-Z_][a-zA-Z0-9_]*\s*=\s*(?:\[[^\]]*\]|\{[^\}]*\})", "", clean)
    clean = re.sub(r"https?://\S+", "", clean)
    clean = re.sub(r"```[\s\S]*?```", "code omitted", clean)
    # Normalize Unicode typography (non-breaking hyphens, em/en-dashes, narrow spaces, arrows)
    clean = (
        clean.replace("\u2010", "-")
        .replace("\u2011", "-")
        .replace("\u2012", " - ")
        .replace("\u2013", " to ")
        .replace("\u2014", ", ")
        .replace("\u202f", " ")
        .replace("\u00a0", " ")
        .replace("\u2192", " to ")
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace(";", ",")
    )
    clean = re.sub(r"([.!?])([A-Z])", r"\1 \2", clean)
    clean = re.sub(r"(\d+)\.(\d+)\s*°?C", r"\1 point \2 degrees Celsius", clean)
    clean = re.sub(r"(\d+)\.(\d+)\s*°?F", r"\1 point \2 degrees Fahrenheit", clean)
    clean = re.sub(r"(\d+)\.(\d+)", r"\1 point \2", clean)
    clean = clean.replace("°C", " degrees Celsius").replace("°F", " degrees Fahrenheit").replace("%", " percent")
    clean = re.sub(r"[\*\_~`#\[\]\(\)\|]", " ", clean)
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean or "Task complete, sir."


def _say_fallback(text: str, voice: str = "Daniel") -> bytes:
    """Fallback to macOS native say command."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        tmp_path = f.name

    try:
        cmd = ["say", "-v", voice, "-o", tmp_path, "--data-format=LEI16@16000", text]
        res = subprocess.run(cmd, capture_output=True, timeout=5.0)
        if res.returncode == 0 and os.path.exists(tmp_path):
            with open(tmp_path, "rb") as rf:
                return rf.read()
    except Exception as e:
        log.warning(f"say fallback failed: {e}")
    finally:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    return b""


def _synthesize_blocking(text: str, voice: str = "bm_george", speed: float = 1.0) -> bytes:
    """Blocking synthesis run inside an isolated OS process."""
    global _worker_kokoro, _worker_kokoro_failed

    clean_text = _sanitize_for_tts(text)
    if not clean_text:
        return b""

    repo_root = Path(__file__).resolve().parent.parent.parent
    kokoro_model_path = repo_root / "data" / "models" / "kokoro" / "kokoro-v1.0.fp16.onnx"
    kokoro_voices_path = repo_root / "data" / "models" / "kokoro" / "voices-v1.0.bin"

    # Attempt Kokoro synthesis if model files are present
    if kokoro_model_path.exists() and kokoro_voices_path.exists() and not _worker_kokoro_failed:
        with _kokoro_lock:
            if _worker_kokoro is None and not _worker_kokoro_failed:
                try:
                    import numpy as np
                    import onnxruntime as ort
                    from kokoro_onnx import Kokoro

                    ort.set_default_logger_severity(3)

                    class _SpeedFloatSession:
                        def __init__(self, inner):
                            self._inner = inner

                        def __getattr__(self, item):
                            return getattr(self._inner, item)

                        def run(self, output_names, input_feed, *a, **kw):
                            if input_feed and "speed" in input_feed:
                                input_feed["speed"] = np.asarray(input_feed["speed"], dtype=np.float32)
                            return self._inner.run(output_names, input_feed, *a, **kw)

                        @property
                        def _model_path(self):
                            return self._inner._model_path

                    opts = ort.SessionOptions()
                    opts.intra_op_num_threads = 2
                    opts.inter_op_num_threads = 1
                    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

                    raw = ort.InferenceSession(
                        str(kokoro_model_path),
                        sess_options=opts,
                        providers=["CPUExecutionProvider"],
                    )
                    _worker_kokoro = Kokoro.from_session(_SpeedFloatSession(raw), str(kokoro_voices_path))
                except Exception as e:
                    _worker_kokoro_failed = True
                    log.warning(f"Worker thread failed to load Kokoro: {e}")

        if _worker_kokoro is not None:
            try:
                import numpy as np
                samples, sample_rate = _worker_kokoro.create(clean_text, voice=voice, speed=speed)
                pcm = np.clip(samples, -1.0, 1.0)
                pcm = (pcm * 32767).astype("int16")
                buf = io.BytesIO()
                with wave.open(buf, "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(int(sample_rate))
                    w.writeframes(pcm.tobytes())
                return buf.getvalue()
            except Exception as e:
                log.warning(f"Kokoro synthesis failed in worker: {e}")

    # Fallback to macOS native say
    return _say_fallback(clean_text, voice=settings.say_voice)


async def synthesize_speech(text: str, voice: str = "bm_george", speed: float = 1.0) -> bytes:
    """Asynchronously synthesize speech off the event loop via ProcessPoolExecutor."""
    loop = asyncio.get_running_loop()
    executor = _get_executor()
    return await loop.run_in_executor(executor, _synthesize_blocking, text, voice, speed)


def split_sentences(text: str) -> list[str]:
    """Split text into complete sentence chunks for streaming synthesis."""
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]
