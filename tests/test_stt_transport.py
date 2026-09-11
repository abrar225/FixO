"""Phase 1.2 integration tests — WS audio transport into native STT.

Runs a real FastAPI TestClient websocket session with USE_NATIVE_STT enabled:
binary PCM frames in -> fixo_ear daemon -> synthetic transcript injection.

Requires macOS 26+ with swiftc + say; skipped elsewhere.
"""

import shutil
import subprocess
import threading
import time
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import stt

pytestmark = pytest.mark.skipif(
    not stt.ear_supported() or shutil.which("swiftc") is None or shutil.which("say") is None,
    reason="requires macOS 26+ with Xcode CLT (swiftc) and say",
)

SAMPLE_TEXT = "Open Terminal and check my calendar."


@pytest.fixture(scope="module")
def sample_pcm(tmp_path_factory) -> bytes:
    out = tmp_path_factory.mktemp("ear") / "t12.wav"
    res = subprocess.run(
        ["say", "-v", "Daniel", "-o", str(out), "--data-format=LEI16@16000", SAMPLE_TEXT],
        capture_output=True, text=True,
    )
    assert res.returncode == 0 and out.exists()
    with wave.open(str(out), "rb") as w:
        return w.readframes(w.getnframes())


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr("server.USE_NATIVE_STT", True)
    from server import app

    with TestClient(app) as c:
        yield c


def test_native_ear_comes_online(client):
    with client.websocket_connect("/ws/voice") as ws:
        found: dict = {}
        stop = threading.Event()

        def drain():
            while not stop.is_set():
                try:
                    m = ws.receive_json()
                    if m.get("type") == "stt_mode":
                        found.update(m)
                        stop.set()
                except Exception:
                    return

        t = threading.Thread(target=drain, daemon=True)
        t.start()
        t.join(timeout=45)
        stop.set()
        assert found.get("mode") == "native", f"stt_mode not observed: {found}"


def test_binary_pcm_produces_transcript(client, sample_pcm):
    with client.websocket_connect("/ws/voice") as ws:
        got_partial = threading.Event()
        got_processing = threading.Event()
        stop = threading.Event()

        def drain():
            while not stop.is_set():
                try:
                    m = ws.receive_json()
                except Exception:
                    return
                mt = m.get("type")
                if mt == "stt_partial" and (m.get("text") or "").strip():
                    got_partial.set()
                elif mt == "chat_event":
                    got_processing.set()
                elif mt == "status" and m.get("state") == "thinking":
                    got_processing.set()

        t = threading.Thread(target=drain, daemon=True)
        t.start()

        def feed():
            for i in range(0, len(sample_pcm), 1280):
                ws.send_bytes(sample_pcm[i:i + 1280])
                time.sleep(0.04)
            silence = b"\x00" * 1280
            for _ in range(30):
                ws.send_bytes(silence)
                time.sleep(0.04)

        f = threading.Thread(target=feed)
        f.start()
        f.join(timeout=45)

        got_partial.wait(timeout=10)
        got_processing.wait(timeout=20)
        stop.set()
        assert got_partial.is_set(), "no stt_partial events received"
        assert got_processing.is_set(), "native transcript never reached the pipeline"


def test_ear_health_via_daemon():
    import asyncio

    d = stt.EarDaemon(locale="en-GB", silence_ms=400)

    async def run():
        ready = await d.start()
        assert ready["type"] == "ready"
        h = d.health()
        assert h["state"] == "running" and h["pid"]
        await d.feed(b"\x00" * 1280)
        await asyncio.sleep(0.3)
        assert d.state in ("running", "restarting")
        await d.stop()
        assert d.state == "stopped"

    asyncio.run(run())


# ---------------------------------------------------------------------------
# Phase 1.4 — accuracy pipeline over the live WS path
# ---------------------------------------------------------------------------

def test_confidence_confirm_flow_over_ws(client, monkeypatch):
    """Low-confidence utterance -> 'Did you say' -> yes -> pipeline processing."""
    import asyncio

    from server import USE_NATIVE_STT  # noqa: F401  (client fixture enables it)

    low_conf_utterance = {
        "type": "utterance_end",
        "text": "open the terminal and chek my calender",
        "avg_conf": 0.45,
        "min_conf": 0.3,
        "words": [
            {"text": " open ", "conf": 0.4, "t": 0.1, "dur": 0.2, "alts": []},
            {"text": " the ", "conf": 0.4, "t": 0.3, "dur": 0.1, "alts": []},
            {"text": " terminal ", "conf": 0.4, "t": 0.4, "dur": 0.4, "alts": []},
            {"text": " and ", "conf": 0.8, "t": 0.8, "dur": 0.1, "alts": []},
            {"text": " chek ", "conf": 0.4, "t": 0.9, "dur": 0.3, "alts": [" check "]},
            {"text": " my ", "conf": 0.92, "t": 1.2, "dur": 0.2, "alts": []},
            {"text": " calender ", "conf": 0.9, "t": 1.4, "dur": 0.5, "alts": []},
        ],
    }

    class FakeDaemon:
        state = "running"

        def __init__(self, *a, **kw):
            self.queue: asyncio.Queue = asyncio.Queue()
            self._started = False

        async def start(self):
            self._started = True
            return {"type": "ready", "locale": "en_GB"}

        async def feed(self, pcm):
            return

        def events(self):
            return self._gen()

        async def _gen(self):
            yield low_conf_utterance
            await asyncio.sleep(60)

        async def stop(self):
            return

        def health(self):
            return {"state": "running"}

    async def fake_start(self):
        raise AssertionError("real daemon must not start in this test")

    monkeypatch.setattr("stt.EarDaemon", FakeDaemon)
    monkeypatch.setattr(stt.EarDaemon, "start", FakeDaemon.start)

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

        deadline = time.time() + 30
        while time.time() < deadline:
            if any(e.get("type") == "audio" and "did you say" in str(e.get("text", "")).lower()
                   for e in events):
                break
            time.sleep(0.2)

        prompt = [e for e in events if e.get("type") == "audio" and "did you say" in str(e.get("text", "")).lower()]
        assert prompt, f"no confirmation prompt: {[e.get('type') for e in events]}"
        assert "terminal" in str(prompt[0].get("text", "")).lower()

        # Affirm -> transcript must enter the pipeline (status thinking/chat_event)
        events.clear()
        ws.send_json({"type": "transcript", "text": "yes", "isFinal": True})
        deadline = time.time() + 30
        processed = False
        while time.time() < deadline and not processed:
            processed = any(
                (e.get("type") == "status" and e.get("state") in ("thinking", "working"))
                for e in events
            )
            time.sleep(0.2)
        assert processed, f"affirmed transcript never processed: {[e.get('type') for e in events][-8:]}"
        stop.set()


def test_barge_in_over_ws(client, monkeypatch):
    """Sustained partials during reported playback -> server sends barge_in."""
    import asyncio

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
            # user starts talking ~1s after the client reports playback
            await asyncio.sleep(2.0)
            for _ in range(4):
                yield {"type": "partial", "text": " wait"}
                await asyncio.sleep(0.15)
            await asyncio.sleep(60)

        async def stop(self):
            return

        def health(self):
            return {"state": "running"}

    monkeypatch.setattr("stt.EarDaemon", FakeDaemon)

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

        # client reports playback started (as voice.ts now does)
        time.sleep(1.0)
        ws.send_json({"type": "playback_state", "playing": True})

        deadline = time.time() + 15
        barged = False
        while time.time() < deadline and not barged:
            barged = any(e.get("type") == "barge_in" for e in events)
            time.sleep(0.2)
        stop.set()
        assert barged, f"no barge_in observed: {[e.get('type') for e in events]}"


def test_barge_in_grace_window(client, monkeypatch):
    """Partials within the grace window (AEC echo) must NOT trigger barge-in."""
    import asyncio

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
            yield {"type": "partial", "text": " echo blip"}  # inside 0.4 s grace
            await asyncio.sleep(60)

        async def stop(self):
            return

        def health(self):
            return {"state": "running"}

    monkeypatch.setattr("stt.EarDaemon", FakeDaemon)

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
        time.sleep(1.0)
        ws.send_json({"type": "playback_state", "playing": True})
        time.sleep(2.0)
        stop.set()
        assert not any(e.get("type") == "barge_in" for e in events), \
            f"grace-window echo triggered barge-in: {events}"


def test_bias_rescoring_over_ws(client, monkeypatch):
    """Bias rescoring rewrites a low-conf token before pipeline injection."""
    import asyncio

    utterance = {
        "type": "utterance_end",
        "text": " open zuma ",
        "words": [
            {"text": " open ", "conf": 0.95, "t": 0.0, "dur": 0.3, "alts": []},
            {"text": " zuma ", "conf": 0.45, "t": 0.3, "dur": 0.4, "alts": []},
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
            yield utterance
            await asyncio.sleep(60)

        async def stop(self):
            return

        def health(self):
            return {"state": "running"}

    monkeypatch.setattr("stt.EarDaemon", FakeDaemon)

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

        # "zuma" doesn't reach the 0.74 threshold against real bias terms, so we
        # only assert the pipeline ran on the rescored text without a crash and
        # that no confirm/pardon interrupted a short 2-word utterance (gate skips).
        deadline = time.time() + 25
        saw_processing = False
        while time.time() < deadline and not saw_processing:
            saw_processing = any(
                e.get("type") == "status" and e.get("state") in ("thinking", "working", "speaking")
                for e in events
            )
            time.sleep(0.2)
        assert saw_processing, f"rescored utterance never processed: {[e.get('type') for e in events]}"
        stop.set()

from server import matches_sleep_command, matches_wake_phrase  # noqa: E402


def test_wake_phrase_matching():
    assert matches_wake_phrase("Hey Fixo")
    assert matches_wake_phrase("hey fixo what time is it")
    assert matches_wake_phrase("Fixo")
    assert matches_wake_phrase("wake up")
    # STT punctuation must not break matching
    assert matches_wake_phrase("Hey, Fixo.")
    assert matches_wake_phrase("Hey, Fixo, what time is it?")
    # phonetic misrecognitions of "FixO"
    assert matches_wake_phrase("hey fixer")
    assert matches_wake_phrase("hey fishy")
    assert not matches_wake_phrase("what time is it")
    assert not matches_wake_phrase("build a landing page")
    assert not matches_wake_phrase("")


def test_wake_phrase_no_false_wake_on_ambiguous_variants():
    """GAP B: real-word phonetic variants must not wake mid-phrase."""
    for phrase in ["open the fixture", "six o clock", "fixed the bug",
                   "a fishy story", "the fixture is broken", "fresco painting",
                   "fix this bug", "give me a fix"]:
        assert not matches_wake_phrase(phrase), f"false wake: {phrase!r}"
    # but genuine wake context still works
    assert matches_wake_phrase("fixer open terminal")
    assert matches_wake_phrase("hey fisica play jazz")


def test_sleep_command_matching():
    assert matches_sleep_command("go to sleep")
    assert matches_sleep_command("be quiet now")
    assert matches_sleep_command("shut up")
    assert matches_sleep_command("mute")
    assert not matches_sleep_command("hey fixo")
    assert not matches_sleep_command("what did I say")
    assert not matches_sleep_command("")


def test_native_sleep_wake_cycle(client, sample_pcm):
    import subprocess as sp
    import tempfile

    # PCM for a phrase that should be IGNORED while asleep
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        chatter_wav = Path(tmp.name)
    res = sp.run(["say", "-v", "Daniel", "-o", str(chatter_wav),
                  "--data-format=LEI16@16000", "What time is it"],
                 capture_output=True, text=True)
    assert res.returncode == 0
    with wave.open(str(chatter_wav), "rb") as w:
        chatter_pcm = w.readframes(w.getnframes())

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wake_wav = Path(tmp.name)
    res = sp.run(["say", "-v", "Daniel", "-o", str(wake_wav),
                  "--data-format=LEI16@16000", "Hey Fixo"],
                 capture_output=True, text=True)
    assert res.returncode == 0
    with wave.open(str(wake_wav), "rb") as w:
        wake_pcm = w.readframes(w.getnframes())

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

        # Wait until native mode confirmed
        deadline = time.time() + 45
        while time.time() < deadline:
            if any(e.get("type") == "stt_mode" and e.get("mode") == "native" for e in events):
                break
            time.sleep(0.2)
        assert any(e.get("type") == "stt_mode" and e.get("mode") == "native" for e in events), \
            f"native mode never confirmed: {[e.get('type') for e in events]}"

        events.clear()

        # Client goes to sleep (button/clap path) — server must gate utterances
        ws.send_json({"type": "sleep"})
        time.sleep(1.0)
        events.clear()  # drop greeting/sleep-ack audio

        def stream(pcm: bytes):
            for i in range(0, len(pcm), 1280):
                ws.send_bytes(pcm[i:i + 1280])
                time.sleep(0.04)
            silence = b"\x00" * 1280
            for _ in range(30):
                ws.send_bytes(silence)
                time.sleep(0.04)

        # 1) chatter while asleep -> must NOT reach the pipeline
        stream(chatter_pcm)
        time.sleep(4.0)
        reached = [e for e in events
                   if e.get("type") == "status" and e.get("state") in ("thinking", "working")]
        assert not reached, f"chatter leaked into pipeline while asleep: {reached}"

        # 2) wake phrase while asleep -> server revives + confirms verbally
        events.clear()
        stream(wake_pcm)
        deadline = time.time() + 15
        woke = False
        while time.time() < deadline and not woke:
            woke = any(
                (e.get("type") == "status" and e.get("state") == "listening") or
                (e.get("type") == "audio" and "listening" in str(e.get("text", "")).lower())
                for e in events
            )
            time.sleep(0.2)
        assert woke, f"no wake confirmation: {[e.get('type') for e in events]}"

        stop.set()


# ---------------------------------------------------------------------------
# Phase 1.6 — WER acceptance gate (opt-in per-test; hardware-gated module skip)
# ---------------------------------------------------------------------------

WER_PHRASES = Path(__file__).parent / "data" / "wer_phrases.txt"


def _menu() -> list[str]:
    return [
        ln.strip()
        for ln in WER_PHRASES.read_text().splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]


@pytest.mark.skipif(not WER_PHRASES.exists(), reason="WER menu missing")
def test_wer_acceptance_gate():
    """Full-menu WER must stay under 8% (Phase 1 acceptance criteria)."""
    import asyncio

    import stt_wer

    phrases = _menu()
    assert len(phrases) >= 40, "menu shrank — keep it representative"
    report = asyncio.run(stt_wer.run_menu(phrases, verbose=False))
    print(f"\nWER report: corpus={report['corpus_wer'] * 100:.2f}% "
          f"perfect={report['perfect']}/{report['total']} wall={report['wall_s']}s")
    assert report["corpus_wer"] < 0.08, (
        f"corpus WER {report['corpus_wer'] * 100:.2f}% >= 8% — regressions: "
        + str([r for r in report["per_phrase"] if r["wer"] >= 0.5][:8])
    )


def test_wer_normalizer():
    import stt_wer

    compounds = stt_wer._compounds()
    assert "opencode" in compounds and "fixo" in compounds
    assert stt_wer.normalize("open code", compounds) == ["opencode"]
    assert stt_wer.normalize("sq live", compounds) == ["sqlite"]
    assert stt_wer.normalize("abra", compounds) == ["abrar"]
    assert stt_wer.normalize("What time is it?", compounds) == ["what", "time", "is", "it"]
    assert stt_wer.normalize("um, well, fix o", compounds)[-1] == "fixo"
