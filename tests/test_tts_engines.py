"""Phase 2.1 tests — TTS engine layer: dispatch, circuit breakers, failover."""

import asyncio
import shutil
import struct

import pytest

import tts


# ---------------------------------------------------------------------------
# Helpers / fakes

def _wav_bytes(seconds: float = 0.5, rate: int = 24000) -> bytes:
    n = int(seconds * rate)
    return b"RIFF" + struct.pack("<I", 36 + n * 2) + b"WAVE" + b"\x00" * (n * 2)


class FakeEngine:
    def __init__(self, name: str, data: bytes | None = _wav_bytes(), fail_times: int = 0):
        self.name = name
        self.data = data
        self.fail_times = fail_times
        self.calls = 0
        self.breaker = tts.EngineBreaker(name)

    def available(self) -> bool:
        return True

    def synthesize(self, text: str):
        self.calls += 1
        if self.calls <= self.fail_times:
            self.breaker.record_failure(RuntimeError(f"fail #{self.calls}"))
            return None
        self.breaker.record_success()
        return self.data

    def health(self):
        return self.breaker.status()


# ---------------------------------------------------------------------------
# Circuit breaker

def test_breaker_trips_after_threshold():
    b = tts.EngineBreaker("x", threshold=3)
    for i in range(3):
        b.record_failure(RuntimeError(f"e{i}"))
    assert b.state == "open" and not b.allows()
    b.record_success()  # success resets even when open
    assert b.state == "ok" and b.allows()


def test_breaker_stays_ok_below_threshold():
    b = tts.EngineBreaker("x", threshold=3)
    b.record_failure(RuntimeError("one"))
    b.record_failure(RuntimeError("two"))
    assert b.allows() and b.state == "ok"


# ---------------------------------------------------------------------------
# Dispatcher

def test_dispatcher_uses_first_working_engine(monkeypatch):
    kokoro = FakeEngine("kokoro")
    say = FakeEngine("say")
    monkeypatch.setattr(tts, "_kokoro", kokoro)
    monkeypatch.setattr(tts, "_say", say)
    monkeypatch.setattr(tts, "TTS_ENGINE", "auto")
    monkeypatch.setattr(tts, "cache_get", lambda text: None)
    monkeypatch.setattr(tts, "cache_put", lambda *a, **k: None)

    data, engine = asyncio.run(tts.synthesize("hello"))
    assert engine == "kokoro" and data == kokoro.data
    assert kokoro.calls == 1 and say.calls == 0


def test_dispatcher_falls_back_to_say(monkeypatch):
    kokoro = FakeEngine("kokoro", fail_times=3)  # trips breaker
    say = FakeEngine("say")
    monkeypatch.setattr(tts, "_kokoro", kokoro)
    monkeypatch.setattr(tts, "_say", say)
    monkeypatch.setattr(tts, "TTS_ENGINE", "auto")
    monkeypatch.setattr(tts, "cache_get", lambda text: None)
    monkeypatch.setattr(tts, "cache_put", lambda *a, **k: None)

    data, engine = asyncio.run(tts.synthesize("hello"))
    assert engine == "say" and data == say.data


def test_dispatcher_say_only_flag(monkeypatch):
    kokoro = FakeEngine("kokoro")
    say = FakeEngine("say")
    monkeypatch.setattr(tts, "_kokoro", kokoro)
    monkeypatch.setattr(tts, "_say", say)
    monkeypatch.setattr(tts, "TTS_ENGINE", "say")
    monkeypatch.setattr(tts, "cache_get", lambda text: None)
    monkeypatch.setattr(tts, "cache_put", lambda *a, **k: None)

    data, engine = asyncio.run(tts.synthesize("hello"))
    assert engine == "say" and kokoro.calls == 0


def test_dispatcher_returns_none_when_all_fail(monkeypatch):
    kokoro = FakeEngine("kokoro", fail_times=3)
    say = FakeEngine("say", fail_times=3)
    monkeypatch.setattr(tts, "_kokoro", kokoro)
    monkeypatch.setattr(tts, "_say", say)
    monkeypatch.setattr(tts, "TTS_ENGINE", "auto")
    monkeypatch.setattr(tts, "cache_get", lambda text: None)

    data, engine = asyncio.run(tts.synthesize("hello"))
    assert data is None and engine == "none"


def test_engine_order_respects_availability(monkeypatch):
    kokoro = FakeEngine("kokoro")
    say = FakeEngine("say")
    monkeypatch.setattr(tts, "_kokoro", kokoro)
    monkeypatch.setattr(tts, "_say", say)
    monkeypatch.setattr(tts, "TTS_ENGINE", "auto")
    monkeypatch.setattr(kokoro, "available", lambda: False)
    assert [e.name for e in tts.engine_order()] == ["say"]


# ---------------------------------------------------------------------------
# Real engines (hardware-gated)

pytestmark_kokoro = pytest.mark.skipif(
    not tts.KokoroEngine().available(), reason="Kokoro model files missing")


@pytest.mark.skipif(not shutil.which("say"), reason="say not available")
def test_say_engine_real():
    eng = tts.SayEngine()
    data = eng.synthesize("Testing, one two.")
    assert data and data[:4] == b"RIFF"
    assert eng.breaker.state == "ok"


@pytest.mark.skipif(not tts.KokoroEngine().available(), reason="Kokoro model files missing")
def test_kokoro_engine_real():
    eng = tts.KokoroEngine()
    data = eng.synthesize("Right away, sir.")
    assert data and data[:4] == b"RIFF"
    assert eng.breaker.state == "ok"
    h = eng.health()
    assert h["loaded"] and h["voice"]


def test_float_to_wav_shape():
    import numpy as np
    audio = np.zeros(24000, dtype="float32")  # 1 second @ 24 kHz
    data = tts.float_to_wav(audio, 24000)
    assert data[:4] == b"RIFF" and len(data) == 44 + 24000 * 2


def test_sanitize_for_tts():
    assert tts.sanitize_for_tts("see https://x.com/y now") == "see now"
    assert tts.sanitize_for_tts("```code```") == "code implementation provided in chat"
    assert tts.sanitize_for_tts("") == "Task complete, sir."
    assert "**bold** text" in tts.sanitize_for_tts("**bold** text") or \
        "bold" in tts.sanitize_for_tts("**bold** text")


# ---------------------------------------------------------------------------
# Phase 2.3 — phrase cache

def test_cache_roundtrip(tmp_path, monkeypatch):
    import db
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "t.db")
    monkeypatch.setattr(tts, "cache_get", tts.cache_get)  # keep refs stable
    tts.cache_put("Right away, sir.", b"RIFFxxxx", "kokoro")
    got = tts.cache_get("right away, SIR. ")  # case/whitespace-insensitive key
    assert got == b"RIFFxxxx"
    assert tts.cache_get("never cached") is None


def test_dispatcher_serves_cache_first(monkeypatch):
    kokoro = FakeEngine("kokoro")
    say = FakeEngine("say")
    monkeypatch.setattr(tts, "_kokoro", kokoro)
    monkeypatch.setattr(tts, "_say", say)
    monkeypatch.setattr(tts, "TTS_ENGINE", "auto")
    monkeypatch.setattr(tts, "cache_get", lambda text: b"CACHED" if text.strip().lower() == "done, sir." else None)

    data, engine = asyncio.run(tts.synthesize("Done, sir."))
    assert engine == "cache" and data == b"CACHED"
    assert kokoro.calls == 0 and say.calls == 0


def test_dispatcher_caches_short_results(monkeypatch):
    kokoro = FakeEngine("kokoro")
    monkeypatch.setattr(tts, "_kokoro", kokoro)
    monkeypatch.setattr(tts, "_say", FakeEngine("say"))
    monkeypatch.setattr(tts, "TTS_ENGINE", "auto")
    stored = {}
    monkeypatch.setattr(tts, "cache_get", lambda text: None)
    monkeypatch.setattr(tts, "cache_put", lambda text, audio, eng: stored.__setitem__(text, (audio, eng)))

    data, engine = asyncio.run(tts.synthesize("Short one."))
    assert engine == "kokoro" and "Short one." in stored
    # long text must NOT be cached
    asyncio.run(tts.synthesize("A very long reply " * 20))
    assert not any(k.startswith("A very long") for k in stored)


def test_duck_state_guard():
    # without Spotify running these are safe no-ops
    asyncio.run(tts.duck_spotify())
    asyncio.run(tts.unduck_spotify())
    assert tts._DUCK_STATE["ducked"] is False
