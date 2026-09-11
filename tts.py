"""
FixO TTS Engine Layer (Phase 2.1).

Multi-engine speech synthesis with per-engine circuit breakers:
  kokoro — Kokoro-82M ONNX (fp16), neural British butler voice, ~1 s TTFB, RTF 0.30
  say    — macOS native `say` (Daniel), ~420 ms, always-present tier-2

Engine selection (TTS_ENGINE): auto | kokoro | say.
  auto = kokoro when model files exist, say as runtime fallback.

Validated API surface + latency numbers: docs/spike-tts.md
"""

from __future__ import annotations

import asyncio
import io
import logging
import os
import subprocess
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Optional

log = logging.getLogger("fixo.tts")

REPO = Path(__file__).parent
KOKORO_MODEL = REPO / "data" / "models" / "kokoro" / "kokoro-v1.0.fp16.onnx"
KOKORO_VOICES = REPO / "data" / "models" / "kokoro" / "voices-v1.0.bin"

TTS_ENGINE = os.getenv("TTS_ENGINE", "auto").lower()  # auto | kokoro | say
TTS_VOICE = os.getenv("FIXO_TTS_VOICE", "bm_george")
TTS_SPEED = float(os.getenv("FIXO_TTS_SPEED", "1.0"))
SAY_VOICE = os.getenv("SAY_VOICE", "Daniel")
BREAKER_THRESHOLD = int(os.getenv("TTS_BREAKER_THRESHOLD", "3"))

import re  # noqa: E402  (used by sanitize)


# ---------------------------------------------------------------------------
# Sentence streaming (Phase 2.2)

_ABBREVIATIONS = ("mr", "mrs", "ms", "dr", "st", "jr", "sr", "vs", "etc", "prof", "approx")
_SENTENCE_END = re.compile(r"[.!?][\"')\]]?(?=\s|$)")
_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


class SentenceAssembler:
    """Accumulates LLM text deltas and emits complete sentences.

    Guards: common abbreviations don't terminate a sentence; <think> blocks
    from reasoning models are dropped entirely.
    """

    def __init__(self):
        self.buf = ""
        self._in_think = False
        self._in_action = False

    def add(self, delta: str) -> list[str]:
        if not delta:
            return []
        # drop reasoning-model think blocks
        if self._in_think:
            end = delta.find(_THINK_CLOSE)
            if end == -1:
                return []
            self._in_think = False
            delta = delta[end + len(_THINK_CLOSE):]
        while True:
            start = delta.find(_THINK_OPEN)
            if start == -1:
                break
            end = delta.find(_THINK_CLOSE, start)
            if end == -1:
                self._in_think = True
                delta = delta[:start]
                break
            delta = delta[:start] + delta[end + len(_THINK_CLOSE):]

        # drop embedded action tags like [ACTION:...] and all trailing parameters
        if self._in_action:
            # Action tags are at the end of responses. We drop until a newline if any.
            nl = delta.find("\n")
            if nl == -1:
                return []
            self._in_action = False
            delta = delta[nl + 1:]
            
        while True:
            m = re.search(r"\[(?:ACTION|action|TOOL|tool|EXEC|exec):", delta)
            if not m:
                break
            start = m.start()
            nl = delta.find("\n", m.end())
            if nl == -1:
                self._in_action = True
                delta = delta[:start]
                break
            delta = delta[:start] + delta[nl + 1:]

        self.buf += delta
        sentences: list[str] = []
        pos = 0
        while True:
            m = _SENTENCE_END.search(self.buf, pos)
            if not m:
                break
            before = self.buf[max(0, m.start() - 6):m.start() + 1].lower()
            if any(before.endswith(a + ".") for a in _ABBREVIATIONS):
                pos = m.end()
                continue
            s = self.buf[:m.end()].strip()
            self.buf = self.buf[m.end():]
            s = re.sub(r"\[(?:ACTION|action|TOOL|tool|EXEC|exec):.*", "", s).strip()
            if s:
                sentences.append(s)
            pos = 0
        return sentences

    def flush(self) -> str:
        rest = re.sub(r"\[(?:ACTION|action|TOOL|tool|EXEC|exec):.*", "", self.buf).strip()
        self.buf = ""
        return rest


async def stream_sentences(deltas):
    """Async generator: raw text deltas -> complete sentences."""
    asm = SentenceAssembler()
    async for d in deltas:
        for s in asm.add(d):
            yield s
    rest = asm.flush()
    if rest:
        yield rest


# ---------------------------------------------------------------------------
# Text sanitization (moved verbatim from server.synthesize_speech)

def sanitize_for_tts(text: str) -> str:
    clean = text
    clean = re.sub(r"\[(?:ACTION|action|TOOL|tool|EXEC|exec):.*", "", clean)
    clean = re.sub(r"https?://\S+", "", clean)  # never read raw URLs
    clean = re.sub(r"```[\s\S]*?```", "code implementation provided in chat", clean)
    if any("\u0900" <= c <= "\u097f" for c in clean):
        clean = clean.replace("गुरुत्वाकर्षण", "Gurutvaakarshan")
        clean = re.sub(r"[\u0900-\u097F]+", "", clean)
    
    # Normalize decimals and temperatures to prevent phonemizer word count mismatches
    clean = re.sub(r"(\d+)\.(\d+)\s*°?C", r"\1 point \2 degrees Celsius", clean)
    clean = re.sub(r"(\d+)\.(\d+)\s*°?F", r"\1 point \2 degrees Fahrenheit", clean)
    clean = re.sub(r"(\d+)\.(\d+)", r"\1 point \2", clean)
    clean = clean.replace("°C", " degrees Celsius").replace("°F", " degrees Fahrenheit").replace("%", " percent")
    
    clean = re.sub(r"\|+", " ", clean)
    clean = re.sub(r"[\*\_~`#\[\]\(\)]", " ", clean)
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean or "Task complete, sir."


# ---------------------------------------------------------------------------
# Circuit breaker

class EngineBreaker:
    """Trips open after N consecutive failures; stays open for the process life."""

    def __init__(self, name: str, threshold: int = BREAKER_THRESHOLD):
        self.name = name
        self.threshold = threshold
        self.failures = 0
        self.state = "ok"  # ok | open
        self.last_error: Optional[str] = None
        self.calls = 0

    def allows(self) -> bool:
        return self.state != "open"

    def record_success(self) -> None:
        if self.failures:
            self.failures = 0
            if self.state == "open":
                self.state = "ok"

    def record_failure(self, err: Exception) -> None:
        self.failures += 1
        self.last_error = str(err)[:200]
        if self.failures >= self.threshold and self.state != "open":
            self.state = "open"
            log.error("TTS engine %s breaker OPEN after %d failures: %s",
                      self.name, self.failures, self.last_error)

    def status(self) -> dict:
        return {"state": self.state, "failures": self.failures,
                "calls": self.calls, "last_error": self.last_error}


# ---------------------------------------------------------------------------
# WAV helper

def float_to_wav(audio, sample_rate: int) -> bytes:
    """float32 [-1,1] mono -> 16-bit PCM WAV bytes."""
    import numpy as np

    pcm = np.clip(audio, -1.0, 1.0)
    pcm = (pcm * 32767).astype("int16")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Engines

class KokoroEngine:
    """Kokoro-82M fp16 via onnxruntime (CPU). Lazy-load, thread-serialized."""

    name = "kokoro"

    def __init__(self):
        self._model = None
        self._load_failed = False
        self._lock = threading.Lock()
        self.breaker = EngineBreaker(self.name)

    def available(self) -> bool:
        return KOKORO_MODEL.exists() and KOKORO_VOICES.exists()

    def _load(self) -> None:
        with self._lock:
            if self._model is not None or self._load_failed:
                return
            try:
                import numpy as np
                import onnxruntime as ort
                from kokoro_onnx import Kokoro

                ort.set_default_logger_severity(3)  # suppress constant-fold spam

                class _SpeedFloatSession:
                    """kokoro-onnx 0.4.7 sends speed as int32; v1.1 exports want float."""

                    def __init__(self, inner):
                        self._inner = inner

                    def __getattr__(self, item):
                        return getattr(self._inner, item)

                    def run(self, output_names, input_feed, *a, **kw):
                        if input_feed and "speed" in input_feed:
                            input_feed["speed"] = np.asarray(
                                input_feed["speed"], dtype=np.float32)
                        return self._inner.run(output_names, input_feed, *a, **kw)

                    @property
                    def _model_path(self):
                        return self._inner._model_path

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 4
                opts.inter_op_num_threads = 1
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

                raw = ort.InferenceSession(
                    str(KOKORO_MODEL), sess_options=opts, providers=["CPUExecutionProvider"])
                self._model = Kokoro.from_session(
                    _SpeedFloatSession(raw), str(KOKORO_VOICES))
                log.info("Kokoro engine loaded (%s, voice=%s)", KOKORO_MODEL.name, TTS_VOICE)
            except Exception as e:
                self._load_failed = True
                log.error("Kokoro init failed (say remains available): %s", e)

    def preload(self) -> None:
        self._load()

    def synthesize(self, text: str) -> Optional[bytes]:
        if not self.available() or self._load_failed or not self.breaker.allows():
            return None
        self._load()
        if self._model is None:
            return None
        with self._lock:
            try:
                t0 = time.time()
                audio, sr = self._model.create(
                    text, voice=TTS_VOICE, speed=TTS_SPEED, lang="en-us")
                wav = float_to_wav(audio, sr)
                self.breaker.calls += 1
                self.breaker.record_success()
                log.info("kokoro: %.2fs audio in %.0fms (rtf %.2f)",
                         len(audio) / sr, (time.time() - t0) * 1000,
                         (time.time() - t0) / max(len(audio) / sr, 1e-6))
                return wav
            except Exception as e:
                self.breaker.calls += 1
                self.breaker.record_failure(e)
                return None

    def health(self) -> dict:
        return {"available": self.available(), "loaded": self._model is not None,
                "voice": TTS_VOICE, **self.breaker.status()}


class SayEngine:
    """macOS `say` via subprocess — fast, always-present tier-2."""

    name = "say"

    def __init__(self):
        self.breaker = EngineBreaker(self.name)

    def available(self) -> bool:
        return True

    def synthesize(self, text: str) -> Optional[bytes]:
        if not self.breaker.allows():
            return None
        tmp_path = ""
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = tmp.name
            proc = subprocess.run(
                ["say", text, "-o", tmp_path, "--data-format=LEI16@44100"],
                capture_output=True, timeout=30,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"say failed: {proc.stderr.decode()[:200]}")
            data = Path(tmp_path).read_bytes()
            if not data:
                raise RuntimeError("say produced empty output")
            self.breaker.calls += 1
            self.breaker.record_success()
            return data
        except Exception as e:
            self.breaker.calls += 1
            self.breaker.record_failure(e)
            return None
        finally:
            if tmp_path:
                try:
                    Path(tmp_path).unlink()
                except Exception:
                    pass

    def health(self) -> dict:
        return {"available": True, "voice": SAY_VOICE, **self.breaker.status()}


# ---------------------------------------------------------------------------
# Dispatcher

_kokoro: Optional[KokoroEngine] = None
_say: Optional[SayEngine] = None


def _engines() -> tuple["KokoroEngine", "SayEngine"]:
    global _kokoro, _say
    if _say is None:
        _say = SayEngine()
    if _kokoro is None:
        _kokoro = KokoroEngine()
    return _kokoro, _say


def engine_order() -> list:
    kokoro, say = _engines()
    if TTS_ENGINE == "say":
        return [say]
    if TTS_ENGINE == "kokoro":
        return [kokoro, say]
    return [kokoro, say] if kokoro.available() else [say]


async def synthesize(text: str) -> tuple[Optional[bytes], str]:
    """Synthesize through the engine chain. Returns (wav_bytes|None, engine).

    Consults the phrase cache first (Phase 2.3); fresh engine results for
    short phrases are stored for next time.
    """
    cached = cache_get(text)
    if cached:
        return cached, "cache"

    last_err = ""
    for eng in engine_order():
        try:
            data = await asyncio.to_thread(eng.synthesize, text)
        except Exception as e:
            last_err = str(e)
            data = None
        if data:
            # cache short formulaic phrases only
            if len(text) <= 64:
                cache_put(text, data, eng.name)
            return data, eng.name
        if not eng.breaker.allows() or last_err:
            log.warning("engine %s unavailable (%s)", eng.name, last_err or eng.breaker.last_error)
    return None, "none"


async def warmup() -> None:
    """Preload Kokoro in the background so first use isn't slowed."""
    kokoro, _ = _engines()
    if kokoro.available() and TTS_ENGINE != "say":
        try:
            await asyncio.to_thread(kokoro.preload)
            log.info("Kokoro warmup complete")
        except Exception as e:
            log.warning("Kokoro warmup error (non-fatal): %s", e)


def health() -> dict:
    kokoro, say = _engines()
    return {"engine_flag": TTS_ENGINE, "kokoro": kokoro.health(), "say": say.health()}


# ---------------------------------------------------------------------------
# Phrase cache (Phase 2.3) — formulaic acks play with ~0 ms TTFB

from db import get_connection  # noqa: E402

_CACHE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS tts_cache (
    phrase TEXT PRIMARY KEY,
    audio BLOB NOT NULL,
    engine TEXT NOT NULL,
    hits INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL
)
"""

PHRASE_CACHE_LIMIT = int(os.getenv("TTS_CACHE_LIMIT", "64"))


def cache_get(text: str) -> Optional[bytes]:
    key = text.strip().lower()
    if not key:
        return None
    try:
        conn = get_connection()
        try:
            _ensure_cache_table(conn)
            row = conn.execute(
                "SELECT audio FROM tts_cache WHERE phrase = ?", (key,)).fetchone()
            if row:
                conn.execute(
                    "UPDATE tts_cache SET hits = hits + 1 WHERE phrase = ?", (key,))
                conn.commit()
                return bytes(row["audio"])
        finally:
            conn.close()
    except Exception as e:
        log.debug(f"tts_cache get: {e}")
    return None


def cache_put(text: str, audio: bytes, engine: str) -> None:
    key = text.strip().lower()
    if not key or not audio:
        return
    try:
        conn = get_connection()
        try:
            _ensure_cache_table(conn)
            conn.execute(
                """
                INSERT INTO tts_cache (phrase, audio, engine, hits, created_at)
                VALUES (?, ?, ?, 0, ?)
                ON CONFLICT(phrase) DO UPDATE SET
                    audio = excluded.audio, engine = excluded.engine,
                    created_at = excluded.created_at
                """,
                (key, audio, engine, time.time()),
            )
            # Keep the cache small: drop the least-recently-hit entries
            conn.execute(
                """
                DELETE FROM tts_cache WHERE phrase IN (
                    SELECT phrase FROM tts_cache ORDER BY hits ASC, created_at ASC
                    LIMIT ?
                )
                """,
                (max(0, _cache_count(conn) - PHRASE_CACHE_LIMIT),),
            )
            conn.commit()
        finally:
            conn.close()
    except Exception as e:
        log.debug(f"tts_cache put: {e}")


def _ensure_cache_table(conn) -> None:
    conn.execute(_CACHE_TABLE_SQL)
    conn.commit()


def _cache_count(conn) -> int:
    return conn.execute("SELECT COUNT(*) AS n FROM tts_cache").fetchone()["n"]


def preseed_cache(phrases: Optional[list[str]] = None) -> int:
    """Synthesize + store canned butler phrases. Called at server startup."""
    if phrases is None:
        phrases = [
            "Right away, sir.",
            "I'm listening, sir.",
            "Standing by, sir.",
            "At your service, sir.",
            "Very good, sir.",
            "Done, sir.",
            "Good morning, sir.",
            "Good afternoon, sir.",
            "Good evening, sir.",
            "I beg your pardon, sir?",
            "Something went wrong, sir.",
            "Task complete, sir.",
        ]
    kokoro, _ = _engines()
    if not kokoro.available() or TTS_ENGINE == "say":
        return 0
    n = 0
    for p in phrases:
        if cache_get(p) is not None:
            continue
        try:
            data = kokoro.synthesize(p)
            if data:
                cache_put(p, data, "kokoro")
                n += 1
        except Exception:
            continue
    if n:
        log.info(f"tts_cache preseeded {n} phrases")
    return n


# ---------------------------------------------------------------------------
# Spotify ducking (Phase 2.3) — lower music while FixO speaks

_DUCK_STATE = {"ducked": False, "volume": 70}


async def duck_spotify() -> None:
    """Lower Spotify volume (if running) so speech is clearly audible."""
    if os.getenv("TTS_DUCKING", "true").lower() not in ("1", "true", "yes"):
        return
    if _DUCK_STATE["ducked"]:
        return
    try:
        from applescript import run_applescript
        ok, out, _ = await run_applescript(
            """
            tell application "System Events"
                if exists (processes where name is "Spotify") then
                    tell application "Spotify"
                        set {oldVol} to sound volume
                        set sound volume to (oldVol div 4)
                    end tell
                    return (oldVol as text)
                end if
            end tell
            return ""
            """,
            timeout=3.0, bridge_name="spotify_duck", quiet=True,
        )
        if ok and out.strip().isdigit():
            _DUCK_STATE["ducked"] = True
            _DUCK_STATE["volume"] = int(out.strip())
            log.info(f"Spotify ducked (was {_DUCK_STATE['volume']}%)")
    except Exception as e:
        log.debug(f"duck_spotify: {e}")


async def unduck_spotify() -> None:
    """Restore Spotify volume after speech finishes."""
    if not _DUCK_STATE["ducked"]:
        return
    try:
        from applescript import run_applescript
        ok, _, _ = await run_applescript(
            f'tell application "Spotify" to set sound volume to {_DUCK_STATE["volume"]}',
            timeout=3.0, bridge_name="spotify_duck", quiet=True,
        )
        if ok:
            _DUCK_STATE["ducked"] = False
            log.info("Spotify volume restored")
    except Exception as e:
        log.debug(f"unduck_spotify: {e}")
