"""
FixO Ear — Python wrapper for the SpeechAnalyzer streaming STT daemon.

Manages helpers/fixo_ear (Swift daemon, macOS 26+): raw 16 kHz mono s16le PCM
in on stdin, JSON-line transcription events out on stdout.

Resilience follows the applescript.py pattern: hard timeouts, restart budget,
and a circuit breaker that trips to DISABLED after repeated crashes.

Contract + validated API surface: docs/spike-speech-analyzer.md
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import AsyncIterator, Optional

log = logging.getLogger("fixo.stt")

HELPERS_DIR = Path(__file__).parent / "helpers"
EAR_SRC = HELPERS_DIR / "fixo_ear.swift"
EAR_BIN = HELPERS_DIR / "fixo_ear"
# The transcriber's stderr used to go to DEVNULL, so the one process that decides
# what FixO *heard* was the one process that could not be audited.
EAR_LOG = Path(__file__).parent / "data" / "logs" / "fixo_ear.log"

EAR_SAMPLE_RATE = 16000
EAR_CHUNK_BYTES = 1280  # 40 ms of s16le mono

READY_TIMEOUT_S = 45.0
RESTART_WINDOW_S = 60.0
RESTART_LIMIT = 3


def ear_supported() -> bool:
    """SpeechAnalyzer requires macOS 26+ (Tahoe)."""
    if sys.platform != "darwin":
        return False
    try:
        major = int(os.uname().release.split(".")[0])
    except (ValueError, IndexError):
        return False
    return major >= 25  # Darwin 25.x == macOS 26


def ensure_binary(force: bool = False) -> Path:
    """Compile fixo_ear if missing or older than its source. Raises on failure."""
    if not ear_supported():
        raise RuntimeError("fixo_ear requires macOS 26+ (SpeechAnalyzer)")
    if not shutil.which("swiftc"):
        raise RuntimeError("swiftc not found — install Xcode Command Line Tools")
    if not force and EAR_BIN.exists() and EAR_BIN.stat().st_mtime >= EAR_SRC.stat().st_mtime:
        return EAR_BIN
    log.info("Compiling fixo_ear daemon (first run or source newer)...")
    res = subprocess.run(
        ["swiftc", "-O", str(EAR_SRC), "-o", str(EAR_BIN)],
        capture_output=True, text=True, timeout=180,
    )
    if res.returncode != 0 or not EAR_BIN.exists():
        raise RuntimeError(f"fixo_ear compile failed: {res.stderr[-800:]}")
    log.info("fixo_ear compiled: %s", EAR_BIN)
    return EAR_BIN


class EarDaemon:
    """Long-lived streaming STT session backed by the fixo_ear subprocess.

    Events (dicts): ready | partial | word | utterance_end | error.
    """

    def __init__(self, locale: str = "en-GB", silence_ms: int = 600):
        self.locale = locale
        self.silence_ms = silence_ms
        self._proc: Optional[asyncio.subprocess.Process] = None
        self._reader: Optional[asyncio.Task] = None
        self._queue: asyncio.Queue[dict] = asyncio.Queue()
        self._state = "stopped"  # stopped | starting | running | restarting | disabled
        self._crashes: list[float] = []
        self._stopping = False
        self._stderr_handle = None

    @property
    def state(self) -> str:
        return self._state

    def health(self) -> dict:
        return {
            "state": self._state,
            "pid": self._proc.pid if self._proc else None,
            "restarts_last_minute": sum(1 for t in self._crashes if time.time() - t < RESTART_WINDOW_S),
            "locale": self.locale,
            "silence_ms": self.silence_ms,
        }

    async def start(self) -> dict:
        """Launch the daemon and wait for its 'ready' event."""
        if self._state in ("running", "starting"):
            raise RuntimeError(f"ear already {self._state}")
        binary = await asyncio.to_thread(ensure_binary)
        self._stopping = False
        self._state = "starting"
        EAR_LOG.parent.mkdir(parents=True, exist_ok=True)
        if self._stderr_handle:
            try:
                self._stderr_handle.close()
            except Exception:
                pass
        self._stderr_handle = open(EAR_LOG, "ab")
        self._proc = await asyncio.create_subprocess_exec(
            str(binary), "stream",
            "--locale", self.locale,
            "--silence-ms", str(self.silence_ms),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=self._stderr_handle,
        )
        self._reader = asyncio.create_task(self._read_loop())
        ready = await self._await_ready()
        self._state = "running"
        return ready

    async def _await_ready(self) -> dict:
        deadline = time.time() + READY_TIMEOUT_S
        while time.time() < deadline:
            try:
                evt = await asyncio.wait_for(self._queue.get(), timeout=1.0)
            except asyncio.TimeoutError:
                if self._proc and self._proc.returncode is not None:
                    self._trip("daemon exited before ready")
                    raise RuntimeError("fixo_ear exited before ready")
                continue
            if evt.get("type") == "ready":
                return evt
            if evt.get("type") == "error":
                raise RuntimeError(f"fixo_ear startup error: {evt.get('message')}")
        self._trip("ready timeout")
        raise RuntimeError("fixo_ear ready timeout")

    async def feed(self, pcm: bytes) -> None:
        """Push raw s16le 16 kHz mono PCM to the daemon. Drops silently when down."""
        if self._state != "running" or not self._proc or not self._proc.stdin:
            return
        try:
            self._proc.stdin.write(pcm)
            await self._proc.stdin.drain()
        except (ConnectionResetError, BrokenPipeError, ValueError):
            pass  # read loop will observe EOF and handle restart

    async def events(self) -> AsyncIterator[dict]:
        while True:
            evt = await self._queue.get()
            yield evt

    async def stop(self) -> None:
        self._stopping = True
        if self._proc:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
            except Exception:
                pass
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=8)
            except asyncio.TimeoutError:
                self._proc.kill()
                try:
                    await asyncio.wait_for(self._proc.wait(), timeout=3)
                except Exception:
                    pass
        if self._reader:
            self._reader.cancel()
        if self._stderr_handle:
            try:
                self._stderr_handle.close()
            except Exception:
                pass
            self._stderr_handle = None
        self._state = "stopped"
        self._proc = None

    async def _read_loop(self) -> None:
        proc = self._proc
        assert proc and proc.stdout
        while True:
            line = await proc.stdout.readline()
            if not line:
                break
            line = line.strip()
            if not line:
                continue
            try:
                evt = json.loads(line)
            except json.JSONDecodeError:
                log.debug("ear non-JSON line: %r", line[:200])
                continue
            await self._queue.put(evt)
        code = proc.returncode
        if not self._stopping and code not in (0, -2, -15):
            log.warning("fixo_ear exited unexpectedly (code=%s)", code)
            self._handle_crash()

    def _handle_crash(self) -> None:
        now = time.time()
        self._crashes = [t for t in self._crashes if now - t < RESTART_WINDOW_S]
        if len(self._crashes) >= RESTART_LIMIT:
            self._trip("restart budget exhausted")
        else:
            self._crashes.append(now)
            self._state = "restarting"
            asyncio.get_event_loop().create_task(self._restart())

    async def _restart(self) -> None:
        await asyncio.sleep(1.0)
        try:
            await self.start()
            await self._queue.put({"type": "ready", "restarted": True,
                                   "locale": self.locale, "silence_ms": self.silence_ms})
        except Exception as e:
            log.error("fixo_ear restart failed: %s", e)
            self._trip(f"restart failed: {e}")

    def _trip(self, reason: str) -> None:
        log.error("fixo_ear circuit breaker OPEN: %s", reason)
        self._state = "disabled"
        asyncio.get_event_loop().create_task(
            self._queue.put({"type": "error", "code": "ear_disabled", "message": reason})
        )


WAKE_MODEL_DIR = Path(__file__).parent / "data" / "models" / "wakeword"
WAKE_MODEL_FILE = os.getenv("FIXO_WAKE_MODEL", "hey_fixo_v0.1.onnx")
VAD_MODEL_PATH = Path(__file__).parent / "data" / "models" / "vad" / "silero_vad.onnx"
WAKE_THRESHOLD = float(os.getenv("FIXO_WAKE_THRESHOLD", "0.82"))
WAKE_DEBOUNCE = int(os.getenv("FIXO_WAKE_DEBOUNCE", "4"))
_WAKE_FRAME_SAMPLES = 1280  # 80 ms @ 16 kHz — openWakeWord's native window


class WakeWordDetector:
    """Always-on wake-word detector (Phase 4.0, openWakeWord/ONNX).

    Consumes the same 16 kHz s16le PCM fed to the ear daemon (40 ms chunks
    arrive from the browser; two are buffered into one 80 ms inference
    window). Stateless across utterances except a short refractory period
    after each hit so one utterance yields exactly one event.

    The openWakeWord Model is lazy-loaded (0.05 s) so server import never
    pays for it; a missing model file raises at construction so callers can
    fall back to transcript-phrase wake.
    """

    def __init__(self, model: str = WAKE_MODEL_FILE,
                 threshold: float = WAKE_THRESHOLD,
                 debounce: int = WAKE_DEBOUNCE):
        self.model_path = WAKE_MODEL_DIR / model
        if not self.model_path.exists():
            raise FileNotFoundError(f"wake model missing: {self.model_path}")
        self.threshold = threshold
        self.debounce = max(1, debounce)
        self._model = None
        self._key: Optional[str] = None
        self._buf = bytearray()
        self._hot_run = 0
        self._refractory = 0
        self.hits = 0

    def _load(self) -> None:
        if self._model is not None:
            return
        from openwakeword.model import Model
        self._model = Model(
            wakeword_models=[str(self.model_path)],
            inference_framework="onnx",
            melspec_model_path=str(WAKE_MODEL_DIR / "melspectrogram.onnx"),
            embedding_model_path=str(WAKE_MODEL_DIR / "embedding_model.onnx"),
        )
        self._key = self.model_path.stem
        log.info(f"wake-word engine loaded: {self.model_path.name}")

    def feed(self, pcm: bytes) -> bool:
        """Feed raw s16le PCM. Returns True exactly once per detected utterance."""
        self._load()
        assert self._model is not None and self._key is not None
        self._buf += pcm
        fired = False
        while len(self._buf) >= _WAKE_FRAME_SAMPLES * 2:
            frame = bytes(self._buf[:_WAKE_FRAME_SAMPLES * 2])
            del self._buf[:_WAKE_FRAME_SAMPLES * 2]
            import numpy as np
            scores = self._model.predict(
                np.frombuffer(frame, dtype=np.int16))
            score = float(scores.get(self._key, 0.0))
            if self._refractory > 0:
                self._refractory -= 1
                self._hot_run = 0
                continue
            if score >= self.threshold:
                self._hot_run += 1
                if self._hot_run >= self.debounce:
                    self._hot_run = 0
                    self._refractory = 25  # ~2.0 s quiet period per utterance
                    self.hits += 1
                    fired = True
            else:
                self._hot_run = 0
        return fired

    def reset(self) -> None:
        self._buf.clear()
        self._hot_run = 0
        self._refractory = 0

    def health(self) -> dict:
        return {"model": self.model_path.name, "loaded": self._model is not None,
                "threshold": self.threshold, "debounce": self.debounce,
                "hits": self.hits}


_VAD_WINDOW = 512   # samples @ 16 kHz = 32 ms
_VAD_CONTEXT = 64   # reference wrapper prepends a 64-sample context window


class SileroVad:
    """ONNX-only speech/silence probability (Phase 4.3d).

    Mirrors the snakers4 reference contract exactly (512-sample chunks,
    64-sample carried context, (2,1,128) state). Returns per-chunk speech
    probability; `is_speech` applies a threshold + minimum-run debounce so a
    single noisy frame cannot open the gate. ~0.06 ms/frame on Apple M4.
    """

    def __init__(self, model_path: Path | str = VAD_MODEL_PATH,
                 threshold: float = 0.5, min_speech_frames: int = 3):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"VAD model missing: {self.model_path}")
        self.threshold = threshold
        self.min_speech_frames = max(1, min_speech_frames)
        self._sess = None
        self._state = None
        self._ctx = None
        self._run = 0
        self.speaking = False

    def _load(self) -> None:
        if self._sess is not None:
            return
        import numpy as np
        import onnxruntime as ort
        self._sess = ort.InferenceSession(str(self.model_path),
                                          providers=["CPUExecutionProvider"])
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._ctx = np.zeros((1, _VAD_CONTEXT), dtype=np.float32)

    def reset(self) -> None:
        if self._sess is not None:
            import numpy as np
            self._state = np.zeros((2, 1, 128), dtype=np.float32)
            self._ctx = np.zeros((1, _VAD_CONTEXT), dtype=np.float32)
        self._run = 0
        self.speaking = False

    def feed(self, pcm: bytes) -> bool:
        """Feed s16le PCM; returns True when speech state flips to active."""
        import numpy as np
        self._load()
        arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        became_speech = False
        for i in range(0, len(arr), _VAD_WINDOW):
            ch = arr[i:i + _VAD_WINDOW]
            if len(ch) < _VAD_WINDOW:
                break
            xin = np.concatenate([self._ctx, ch[None, :]], axis=1)
            prob, self._state = self._sess.run(
                None, {"input": xin, "state": self._state,
                       "sr": np.array(16000, dtype=np.int64)})
            self._ctx = xin[:, -_VAD_CONTEXT:]
            if float(np.asarray(prob).ravel()[0]) >= self.threshold:
                self._run += 1
                if not self.speaking and self._run >= self.min_speech_frames:
                    self.speaking = True
                    became_speech = True
            else:
                self._run = 0
                self.speaking = False
        return became_speech

    def health(self) -> dict:
        return {"model": self.model_path.name, "loaded": self._sess is not None,
                "threshold": self.threshold, "speaking": self.speaking}


async def transcribe_file(path: str | Path, locale: str = "en-GB",
                          timeout_s: float = 120.0) -> list[dict]:
    """One-shot file transcription (WER harness / tests). Returns all events."""
    binary = await asyncio.to_thread(ensure_binary)
    proc = await asyncio.create_subprocess_exec(
        str(binary), "file", str(path), "--locale", locale,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    events: list[dict] = []
    assert proc.stdout
    try:
        while True:
            line = await asyncio.wait_for(proc.stdout.readline(), timeout=timeout_s)
            if not line:
                break
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        await asyncio.wait_for(proc.wait(), timeout=10)
    except asyncio.TimeoutError:
        proc.kill()
        raise RuntimeError(f"fixo_ear file timeout after {timeout_s}s")
    if proc.returncode not in (0, None) and not any(e.get("type") == "utterance_end" for e in events):
        raise RuntimeError(f"fixo_ear file failed rc={proc.returncode}")
    return events
