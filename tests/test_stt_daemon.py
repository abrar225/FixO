"""Phase 1.1 tests — fixo_ear SpeechAnalyzer daemon + stt.py wrapper.

Skipped automatically on non-macOS or pre-Tahoe hosts (SpeechAnalyzer needs macOS 26+).
"""

import asyncio
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import pytest

import stt

pytestmark = pytest.mark.skipif(
    not stt.ear_supported() or shutil.which("swiftc") is None or shutil.which("say") is None,
    reason="requires macOS 26+ with Xcode CLT (swiftc) and say",
)

SAMPLE_TEXT = "Open Terminal and check my calendar."


@pytest.fixture(scope="module")
def sample_wav(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("ear") / "sample16k.wav"
    res = subprocess.run(
        ["say", "-v", "Daniel", "-o", str(out), "--data-format=LEI16@16000", SAMPLE_TEXT],
        capture_output=True, text=True,
    )
    assert res.returncode == 0 and out.exists(), f"say failed: {res.stderr}"
    return out


@pytest.fixture(scope="module")
def sample_pcm(sample_wav) -> bytes:
    with wave.open(str(sample_wav), "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2
        return w.readframes(w.getnframes())


def test_ensure_binary_builds_or_reuses():
    binary = stt.ensure_binary()
    assert binary.exists() and binary.stat().st_size > 10_000


@pytest.mark.asyncio
async def test_stable_flush_segments_on_short_gap(tmp_path):
    """Phase 4.1: two punctuated sentences with a 400 ms gap must produce two
    utterance_ends, the first via early 'stable' flush (old code merged them —
    the 600 ms silence window outlasted the gap)."""
    def say_to(text: str, out: Path) -> bytes:
        res = subprocess.run(
            ["say", "-v", "Daniel", "-o", str(out), "--data-format=LEI16@16000", text],
            capture_output=True, text=True)
        assert res.returncode == 0, f"say failed: {res.stderr}"
        with wave.open(str(out), "rb") as w:
            return w.readframes(w.getnframes())

    a = say_to("Open the terminal.", tmp_path / "a.wav")
    b = say_to("What time is it.", tmp_path / "b.wav")
    pcm = a + b"\x00" * int(16000 * 0.4) * 2 + b
    collected: list[dict] = []
    daemon = stt.EarDaemon(locale="en-GB", silence_ms=600)

    async def pump():
        async for evt in daemon.events():
            collected.append(evt)

    try:
        await asyncio.wait_for(daemon.start(), timeout=60)
        pump_task = asyncio.create_task(pump())
        for i in range(0, len(pcm), stt.EAR_CHUNK_BYTES):
            await daemon.feed(pcm[i:i + stt.EAR_CHUNK_BYTES])
            await asyncio.sleep(0.04)
        # Generous trailing silence: the analyzer needs continued audio flow
        # to finalize tail words (real mic input never stops; tests must not).
        for _ in range(60):
            await daemon.feed(b"\x00" * stt.EAR_CHUNK_BYTES)
            await asyncio.sleep(0.04)
        deadline = asyncio.get_event_loop().time() + 8.0
        while asyncio.get_event_loop().time() < deadline:
            if sum(1 for e in collected if e.get("type") == "utterance_end") >= 2:
                break
            await asyncio.sleep(0.2)
        pump_task.cancel()
        ends = [e for e in collected if e.get("type") == "utterance_end"]
        assert len(ends) >= 2, f"gap not segmented: {[e.get('text') for e in ends]}"
        assert ends[0]["reason"] == "stable", f"first flush should be early: {ends[0]}"
    finally:
        await daemon.stop()


@pytest.mark.asyncio
async def test_file_mode_event_stream(sample_wav):
    events = await stt.transcribe_file(sample_wav, timeout_s=90)
    types = [e.get("type") for e in events]
    assert "ready" in types
    words = [e for e in events if e.get("type") == "word"]
    assert len(words) >= 3, f"expected word finals, got {types}"
    for w in words:
        assert w["conf"] is None or 0.0 <= w["conf"] <= 1.0
    ends = [e for e in events if e.get("type") == "utterance_end"]
    assert ends, "no utterance_end"
    text = ends[-1]["text"].lower()
    assert "terminal" in text and "calendar" in text, f"bad transcript: {text}"
    assert 0.0 <= ends[-1]["avg_conf"] <= 1.0


@pytest.mark.asyncio
async def test_stream_daemon_realtime(sample_pcm):
    daemon = stt.EarDaemon(locale="en-GB", silence_ms=600)
    collected: list[dict] = []

    async def pump():
        async for evt in daemon.events():
            collected.append(evt)

    try:
        ready = await asyncio.wait_for(daemon.start(), timeout=60)
        assert ready["type"] == "ready"
        assert daemon.state == "running"
        pump_task = asyncio.create_task(pump())

        for i in range(0, len(sample_pcm), stt.EAR_CHUNK_BYTES):
            await daemon.feed(sample_pcm[i:i + stt.EAR_CHUNK_BYTES])
            await asyncio.sleep(0.04)  # ~realtime pacing

        # The mic never stops: feed 1.2 s of trailing silence so the analyzer
        # can finalize the last words and the silence heuristic can fire.
        silence = b"\x00" * stt.EAR_CHUNK_BYTES
        for _ in range(30):
            await daemon.feed(silence)
            await asyncio.sleep(0.04)

        # silence heuristic should close the utterance shortly after speech ends
        deadline = asyncio.get_event_loop().time() + 4.0
        while asyncio.get_event_loop().time() < deadline:
            if any(e.get("type") == "utterance_end" for e in collected):
                break
            await asyncio.sleep(0.2)

        pump_task.cancel()
        ends = [e for e in collected if e.get("type") == "utterance_end"]
        words = [e for e in collected if e.get("type") == "word"]
        assert words, f"no word events: {collected[:5]}"
        assert ends, f"no utterance_end from silence heuristic: {[e.get('type') for e in collected]}"
        assert "terminal" in ends[-1]["text"].lower()
        # Phase 4.1: punctuated utterances flush early ("stable"), hesitant
        # speech falls back to the full silence window — both are timer closes
        assert ends[-1]["reason"] in ("silence", "stable")
        assert daemon.health()["state"] == "running"
    finally:
        await daemon.stop()
    assert daemon.state == "stopped"


@pytest.mark.asyncio
async def test_daemon_rejects_double_start(sample_pcm):
    daemon = stt.EarDaemon()
    try:
        await daemon.start()
        with pytest.raises(RuntimeError):
            await daemon.start()
    finally:
        await daemon.stop()
