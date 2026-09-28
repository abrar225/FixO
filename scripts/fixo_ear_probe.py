#!/usr/bin/env python3
"""
End-to-end ear probe: FixO's own synthesized voice, streamed in as microphone
PCM, answered by the running daemon.

No human, no cloud, no GPU theater — the phrases are Tier-0 globe commands, so a
reply proves the whole chain: microphone frames -> streaming STT -> intent ->
viewport -> honest spoken answer.

FixO must be running on :8340 (./start.sh). For the globe to actually move, have
a viewport attached: the native window, or the browser tab with the globe open.
Without one the run still passes, and FixO says so honestly instead of pretending.

    .venv/bin/python scripts/fixo_ear_probe.py
    .venv/bin/python scripts/fixo_ear_probe.py "zoom in"
"""
import asyncio
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import websockets

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.audio.tts_worker import _synthesize_blocking  # noqa: E402

WS_URL = os.environ.get("FIXO_WS", "ws://127.0.0.1:8340/ws/voice")
FRAME = 3200  # 100 ms of 16 kHz mono s16le
DEFAULT_PHRASES = ["show the globe", "switch to thermal", "what am I looking at"]


def to_pcm16(text: str) -> bytes:
    """Synthesize a phrase, then resample to the 16 kHz s16le the ear expects."""
    with tempfile.TemporaryDirectory() as tmp:
        wav, raw = Path(tmp) / "say.wav", Path(tmp) / "say.raw"
        wav.write_bytes(_synthesize_blocking(text, "bm_george", 1.0))
        subprocess.run(
            ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(wav), str(raw)],
            check=True,
        )
        return raw.read_bytes()


async def speak(ws, pcm: bytes) -> None:
    for i in range(0, len(pcm), FRAME):
        await ws.send(pcm[i:i + FRAME])
        await asyncio.sleep(0.02)
    for _ in range(25):  # trailing silence so the utterance closes
        await ws.send(b"\x00" * FRAME)
        await asyncio.sleep(0.02)


async def one_phrase(pcm: bytes) -> tuple[list, int]:
    got: list = []
    async with websockets.connect(WS_URL, max_size=None) as ws:

        async def loop():
            async for raw in ws:
                try:
                    got.append(json.loads(raw))
                except (json.JSONDecodeError, TypeError):
                    pass

        pump = asyncio.create_task(loop())
        await asyncio.sleep(0.6)
        await speak(ws, pcm)
        for _ in range(60):
            if any(m.get("type") == "chat_event" for m in got):
                break
            await asyncio.sleep(0.5)
        for _ in range(40):
            if any(m.get("type") == "audio" for m in got):
                break
            await asyncio.sleep(0.5)
        pump.cancel()

    replies = [m.get("text") for m in got if m.get("type") == "chat_event"]
    spoken = [m for m in got if m.get("type") == "audio"]
    return replies, len(spoken)


async def main():
    phrases = sys.argv[1:] or DEFAULT_PHRASES
    checks = []
    for phrase in phrases:
        replies, audio = await one_phrase(to_pcm16(phrase))
        answered = bool(replies) and audio > 0
        checks.append(answered)
        print(f"{'PASS' if answered else 'FAIL'}  spoke {phrase!r}")
        print(f"        FixO: {replies[-1] if replies else '(no answer)'}")
        if audio:
            print(f"        {audio} audio frame(s) returned")

    print()
    passed = sum(checks)
    print(f"{passed}/{len(checks)} spoken commands answered")
    return 0 if passed == len(checks) else 1


sys.exit(asyncio.run(main()))
