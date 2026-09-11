"""Phase 4.0 tests — custom hey_fixo wake-word engine + provisional wake.

Detector unit tests run against the real trained model when present
(data/models/wakeword/hey_fixo_v0.1.onnx); the WS test uses fakes.
"""

import asyncio
import subprocess
import threading
import time
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import stt

MODEL_PATH = stt.WAKE_MODEL_DIR / "hey_fixo_v0.1.onnx"
VAD_PATH = stt.VAD_MODEL_PATH
needs_model = pytest.mark.skipif(not MODEL_PATH.exists(), reason="wake model not trained")
needs_vad = pytest.mark.skipif(not VAD_PATH.exists(), reason="silero vad model not downloaded")


def _say_wav(text: str, out: Path) -> bytes:
    res = subprocess.run(
        ["say", "-v", "Daniel", "-o", str(out), "--data-format=LEI16@16000", text],
        capture_output=True, text=True,
    )
    assert res.returncode == 0 and out.exists()
    with wave.open(str(out), "rb") as w:
        return w.readframes(w.getnframes())


def _feed_bytes(det: stt.WakeWordDetector, pcm: bytes) -> bool:
    fired = False
    for i in range(0, len(pcm), 1280):
        if det.feed(pcm[i:i + 1280]):
            fired = True
    return fired


# ---------------------------------------------------------------------------
# Pure units (no model needed)

def test_strip_wake_phrase():
    import server
    assert server.strip_wake_phrase("Hey Fixo, open terminal") == "open terminal"
    assert server.strip_wake_phrase("Hey Fixo") == ""
    assert server.strip_wake_phrase("hey fixo what time is it") == "what time is it"
    assert server.strip_wake_phrase("Hey, Fisica, play jazz") == "play jazz"
    assert server.strip_wake_phrase("tell jarvis to stop") == ""
    assert server.strip_wake_phrase("wake up fixo and check mail") == "and check mail"
    assert server.strip_wake_phrase("fixer open spotify") == "open spotify"
    assert server.strip_wake_phrase("") == ""


def test_detector_missing_model_raises():
    with pytest.raises(FileNotFoundError):
        stt.WakeWordDetector(model="does_not_exist.onnx")


# ---------------------------------------------------------------------------
# Silero VAD (Phase 4.3d)

def test_vad_missing_model_raises():
    with pytest.raises(FileNotFoundError):
        stt.SileroVad(model_path="/nonexistent/silero.onnx")


@needs_vad
def test_vad_speech_opens_gate(tmp_path):
    res = subprocess.run(
        ["say", "-v", "Daniel", "-o", str(tmp_path / "s.wav"),
         "--data-format=LEI16@16000", "Open the terminal and check my calendar"],
        capture_output=True)
    assert res.returncode == 0
    with wave.open(str(tmp_path / "s.wav"), "rb") as w:
        pcm = w.readframes(w.getnframes())
    v = stt.SileroVad()
    fired = False
    for i in range(0, len(pcm), 1280):
        if v.feed(pcm[i:i + 1280]):
            fired = True
            break
    assert fired and v.speaking


@needs_vad
def test_vad_silence_keeps_gate_closed():
    v = stt.SileroVad()
    fired = False
    for _ in range(60):  # ~2.4 s of silence
        if v.feed(b"\x00" * 1280):
            fired = True
    assert not fired and not v.speaking


@needs_vad
def test_vad_reset_clears_state():
    v = stt.SileroVad()
    v.feed(b"\x00" * 1280)
    v.reset()
    assert v.speaking is False and v.health()["loaded"] is True


# ---------------------------------------------------------------------------
# Real-model detector tests

@needs_model
def test_detector_fires_on_hey_fixo(tmp_path):
    pcm = _say_wav("Hey Fixo, open the terminal", tmp_path / "wake.wav")
    d = stt.WakeWordDetector()
    assert d.health()["loaded"] is False
    assert _feed_bytes(d, pcm) is True
    assert d.health()["loaded"] is True
    assert d.health()["hits"] == 1


@needs_model
def test_detector_silent_on_silence_and_jarvis(tmp_path):
    d = stt.WakeWordDetector()
    assert _feed_bytes(d, b"\x00" * 16000 * 2) is False
    pcm = _say_wav("Hey Jarvis, open the terminal", tmp_path / "jarvis.wav")
    d.reset()
    assert _feed_bytes(d, pcm) is False
    assert d.health()["hits"] == 0


@needs_model
def test_detector_refractory_single_event(tmp_path):
    """One utterance yields exactly one event (no double-fire)."""
    pcm = _say_wav("Hey Fixo", tmp_path / "wake2.wav")
    d = stt.WakeWordDetector(debounce=2)
    fires = 0
    for i in range(0, len(pcm), 1280):
        if d.feed(pcm[i:i + 1280]):
            fires += 1
    # trailing silence must not re-fire either
    for _ in range(30):
        if d.feed(b"\x00" * 1280):
            fires += 1
    assert fires == 1, f"expected exactly 1 event, got {fires}"


# ---------------------------------------------------------------------------
# WS integration: provisional wake routes the trailing command

@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr("server.USE_NATIVE_STT", True)
    from server import app

    with TestClient(app) as c:
        yield c


def test_provisional_wake_routes_remainder(client, monkeypatch):
    """Asleep + wake-detector hit + 'Hey Fixo, go to sleep' ->
    wake(voice_fast) + remainder executed (status sleeping)."""
    wake_utterance = {
        "type": "utterance_end",
        "text": "Hey Fixo, go to sleep",
        "avg_conf": 0.97,
        "min_conf": 0.9,
        "words": [
            {"text": "Hey Fixo,", "conf": 0.97, "t": 0.0, "dur": 0.6, "alts": []},
            {"text": " go to sleep", "conf": 0.97, "t": 0.6, "dur": 0.8, "alts": []},
        ],
    }

    class FakeDaemon:
        state = "running"

        def __init__(self, *a, **kw):
            pass

        async def start(self):
            return {"type": "ready", "locale": "en_GB"}

        async def feed(self, pcm):
            return

        def events(self):
            return self._gen()

        async def _gen(self):
            await asyncio.sleep(1.0)  # let the sleep message register first
            yield wake_utterance
            await asyncio.sleep(60)

        async def stop(self):
            return

        def health(self):
            return {"state": "running"}

    fed = {"n": 0}

    class FakeWakeDetector:
        model_path = Path("hey_fixo_v0.1.onnx")

        def __init__(self, *a, **kw):
            pass

        def feed(self, pcm):
            fed["n"] += 1
            return True  # fire on audio while asleep

        def reset(self):
            pass

        def health(self):
            return {"hits": 1}

    monkeypatch.setattr("stt.EarDaemon", FakeDaemon)
    monkeypatch.setattr("server.stt.WakeWordDetector", FakeWakeDetector)

    import server as _srv
    _srv._activity_feed.clear()

    with client.websocket_connect("/ws/voice") as ws:
        events: list[dict] = []
        stop = threading.Event()

        def drain():
            while not stop.is_set():
                try:
                    events.append(ws.receive_json())
                except Exception:
                    return

        t = threading.Thread(target=drain, daemon=True)
        t.start()

        ws.send_json({"type": "sleep"})
        time.sleep(0.5)
        ws.send_bytes(b"\x00" * 1280)  # any audio triggers the fake detector

        deadline = time.time() + 30
        woke_fast = False
        slept_again = False
        while time.time() < deadline and not (woke_fast and slept_again):
            for e in events:
                if e.get("type") == "status" and e.get("state") == "listening":
                    pass  # wake handler ran; source proven via activity feed
                if e.get("type") == "status" and e.get("state") == "sleeping":
                    slept_again = True
            if any(a.get("title") == "Wake word (fast)" for a in _srv._activity_feed):
                woke_fast = True
            time.sleep(0.2)
        stop.set()
        assert fed["n"] >= 1, "wake detector was never fed audio"
        assert woke_fast, f"no fast wake in activity: {[a.get('title') for a in _srv._activity_feed[:8]]}"
        assert slept_again, f"remainder 'go to sleep' not executed: {[e.get('type') for e in events]}"


def test_wake_gate_preroll_power_gating(client, monkeypatch):
    """GAP A: while asleep+gated, STT stays cold; a detector hit flushes the
    preroll into STT, and the captured wake utterance then wakes FixO."""
    import asyncio
    import server as _srv

    stt_feed = {"n": 0}
    wake_utt = {
        "type": "utterance_end", "text": "Hey Fixo",
        "avg_conf": 0.97, "min_conf": 0.9,
        "words": [{"text": "Hey Fixo", "conf": 0.97, "t": 0.0, "dur": 0.6, "alts": []}],
    }

    class FakeDaemon:
        state = "running"

        def __init__(self, *a, **k):
            pass

        async def start(self):
            return {"type": "ready", "locale": "en_GB"}

        async def feed(self, pcm):
            stt_feed["n"] += 1

        def events(self):
            return self._gen()

        async def _gen(self):
            # only emits once STT has been armed (preroll flushed)
            while stt_feed["n"] == 0:
                await asyncio.sleep(0.05)
            yield wake_utt
            await asyncio.sleep(60)

        async def stop(self):
            return

        def health(self):
            return {"state": "running"}

    det = {"n": 0}

    class FakeWake:
        model_path = Path("hey_fixo_v0.1.onnx")
        threshold = 0.5
        debounce = 2

        def __init__(self, *a, **k):
            pass

        def feed(self, pcm):
            det["n"] += 1
            return det["n"] >= 3  # fire on the 3rd frame

        def reset(self):
            pass

        def health(self):
            return {"hits": 1}

    monkeypatch.setattr("stt.EarDaemon", FakeDaemon)
    monkeypatch.setattr("server.stt.WakeWordDetector", FakeWake)
    monkeypatch.setattr("server.FIXO_WAKE_GATE_STT", True)
    monkeypatch.setattr("server.WAKE_ENGINE", True)

    with client.websocket_connect("/ws/voice") as ws:
        events: list[dict] = []
        stop = threading.Event()

        def drain():
            while not stop.is_set():
                try:
                    events.append(ws.receive_json())
                except Exception:
                    return

        threading.Thread(target=drain, daemon=True).start()
        ws.send_json({"type": "sleep"})
        time.sleep(0.6)
        stt_feed["n"] = 0  # ignore any pre-sleep feeds

        # two frames: detector not fired -> STT must stay cold
        ws.send_bytes(b"\x00" * 1280)
        ws.send_bytes(b"\x00" * 1280)
        time.sleep(0.5)
        cold = stt_feed["n"]

        # third frame: detector fires -> preroll flushed into STT
        ws.send_bytes(b"\x00" * 1280)

        deadline = time.time() + 20
        woke = False
        while time.time() < deadline and not woke:
            woke = any(e.get("type") == "status" and e.get("state") == "listening"
                       for e in events)
            time.sleep(0.2)
        stop.set()

        assert cold == 0, f"STT fed while gated cold: {cold}"
        assert stt_feed["n"] > 0, "preroll not flushed after detector fire"
        assert woke, f"no wake after preroll flush: {[e.get('type') for e in events]}"
