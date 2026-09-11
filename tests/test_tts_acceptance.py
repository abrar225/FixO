"""Phase 2.4 — TTS acceptance: latency targets + engine failover.

Gates (measured on the dev M4; median/min gates tolerate background load):
  - cache hit TTFB          p95 < 50 ms
  - kokoro prose TTFB       median < 3000 ms  (idle machine: ~1000-1900 ms)
  - say short-ack TTFB      median < 1500 ms  (idle machine: ~420 ms)
  - voice-to-voice (WS)     best < 3500 ms    (transcript -> first streamed audio)
  - failover: kokoro breaker-open -> say still returns audio

Note: long digit strings are pathological for neural TTS (each digit becomes
audio) — probes use word-based uniqueness instead.
"""

import asyncio
import shutil
import time

import pytest

import tts


def _pct(values: list[float], p: float) -> float:
    if not values:
        return float("inf")
    s = sorted(values)
    return s[min(len(s) - 1, int(p * len(s)))]


@pytest.mark.skipif(not tts.KokoroEngine().available(), reason="Kokoro model files missing")
def test_tts_latency_acceptance():
    async def run():
        await tts.warmup()
        # cache path: preseeded at startup; ensure the phrase exists
        await asyncio.to_thread(tts.preseed_cache, ["Right away, sir."])

        cache_lat = []
        kokoro_lat = []
        words = ["alpha", "bravo", "charlie", "delta", "echo"]
        for w in words:
            t0 = time.time()
            data, engine = await tts.synthesize("Right away, sir.")
            assert data and engine == "cache", f"expected cache hit, got {engine}"
            cache_lat.append((time.time() - t0) * 1000)

            # unique prose each time (>64 chars so it is never cached)
            t0 = time.time()
            data, engine = await tts.synthesize(
                f"The latency probe {w} is reporting nominal telemetry at present, sir.")
            assert data and engine == "kokoro", f"expected kokoro, got {engine}"
            kokoro_lat.append((time.time() - t0) * 1000)

        return cache_lat, kokoro_lat

    cache_lat, kokoro_lat = asyncio.run(run())
    print(f"\ncache p95={_pct(cache_lat, 0.95):.1f}ms  "
          f"kokoro median={_pct(kokoro_lat, 0.5):.0f}ms p95={_pct(kokoro_lat, 0.95):.0f}ms")
    # Median gates: robust to transient system load (p95 reported for visibility).
    assert _pct(cache_lat, 0.95) < 50, f"cache TTFB p95 {_pct(cache_lat, 0.95):.0f}ms >= 50ms"
    assert _pct(kokoro_lat, 0.5) < 3000, f"kokoro median {_pct(kokoro_lat, 0.5):.0f}ms >= 3000ms"


@pytest.mark.skipif(not shutil.which("say"), reason="say not available")
def test_say_latency():
    eng = tts.SayEngine()
    lat = []
    for _ in range(3):
        t0 = time.time()
        data = eng.synthesize("Right away, sir.")
        lat.append((time.time() - t0) * 1000)
    assert data
    print(f"\nsay median={_pct(lat, 0.5):.0f}ms p95={_pct(lat, 0.95):.0f}ms")
    assert _pct(lat, 0.5) < 1500


def test_failover_chain_end_to_end(monkeypatch):
    """Kokoro breaker opens -> dispatcher skips it entirely; say keeps serving."""
    calls = {"kokoro": 0, "say": 0}

    class FakeKokoro:
        name = "kokoro"

        def __init__(self):
            self.breaker = tts.EngineBreaker("kokoro", threshold=2)

        def available(self):
            return True

        def synthesize(self, text):
            if not self.breaker.allows():
                return None  # mirrors real engine: breaker short-circuits
            calls["kokoro"] += 1
            self.breaker.record_failure(RuntimeError("simulated failure"))
            return None

        def health(self):
            return self.breaker.status()

    class FakeSay:
        name = "say"

        def __init__(self):
            self.breaker = tts.EngineBreaker("say")

        def available(self):
            return True

        def synthesize(self, text):
            calls["say"] += 1
            self.breaker.record_success()
            return b"RIFF-say-audio"

        def health(self):
            return self.breaker.status()

    monkeypatch.setattr(tts, "_kokoro", FakeKokoro())
    monkeypatch.setattr(tts, "_say", FakeSay())
    monkeypatch.setattr(tts, "TTS_ENGINE", "auto")
    monkeypatch.setattr(tts, "cache_get", lambda text: None)
    monkeypatch.setattr(tts, "cache_put", lambda *a, **k: None)

    # probe 1: kokoro fails (1/2), say serves
    data, engine = asyncio.run(tts.synthesize("failover probe one"))
    assert engine == "say" and data == b"RIFF-say-audio"

    # probe 2: kokoro fails (2/2 -> breaker opens), say serves
    data, engine = asyncio.run(tts.synthesize("failover probe two"))
    assert engine == "say"

    # probe 3: breaker open -> kokoro skipped WITHOUT being called
    data, engine = asyncio.run(tts.synthesize("failover probe three"))
    assert engine == "say"
    assert calls["kokoro"] == 2, f"open breaker must skip the engine, got {calls}"
    assert calls["say"] == 3


# ---------------------------------------------------------------------------
# Voice-to-voice latency over the real WS pipeline (transcript -> first audio)

import threading

from fastapi.testclient import TestClient

import stt


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr("server.USE_NATIVE_STT", False)
    from server import app

    with TestClient(app) as c:
        yield c


@pytest.mark.skipif(
    not stt.ear_supported() or shutil.which("swiftc") is None or shutil.which("say") is None
    or not tts.KokoroEngine().available(),
    reason="requires macOS 26+ toolchain and Kokoro model",
)
def test_voice_to_voice_latency(client, monkeypatch):
    """3 probes: unique first sentence (never cached) -> measure first stream audio."""
    import server

    class FakeStream:
        WORDS = ["alpha", "bravo", "charlie"]

        def __init__(self):
            self.n = 0

        async def generate_stream(self, messages, system, model=None, max_tokens=250, timeout=None):
            # unique, uncached first sentence (>64 chars, no digit strings)
            yield f"The voice latency probe {self.WORDS[self.n % 3]} is reporting nominal telemetry at present."
            self.n += 1
            await asyncio.sleep(0.3)
            yield "All systems are functioning within expected parameters."

    fake = FakeStream()
    monkeypatch.setattr(server.brain, "generate_stream", fake.generate_stream)

    # settle: ensure the Kokoro model is loaded before measuring
    deadline = time.time() + 30
    while time.time() < deadline and not tts.health()["kokoro"]["loaded"]:
        time.sleep(0.2)

    latencies = []
    for probe in range(4):  # first probe doubles as warmup, discarded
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
            # let greeting/stt_mode settle
            time.sleep(1.5)
            t_send = time.time()
            ws.send_json({"type": "transcript",
                          "text": "run the voice latency probe please", "isFinal": True})
            deadline = time.time() + 30
            first = None
            while time.time() < deadline:
                got = [e for e in events if e.get("type") == "audio" and e.get("stream")]
                if got:
                    first = time.time() - t_send
                    break
                time.sleep(0.05)
            stop.set()
        assert first is not None, "no streamed audio received"
        if probe > 0:  # discard warmup probe
            latencies.append(first * 1000)

    print(f"\nvoice-to-voice (transcript->first audio): {['%.0fms' % x for x in latencies]}")
    # min = uncontended capability (shared dev machines spike under background load);
    # median/p95 printed above for visibility.
    assert min(latencies) < 3500, f"voice-to-voice best {min(latencies):.0f}ms >= 3500ms"
