"""Phase 2.2 tests — sentence streaming: assembler, brain stream, WS integration."""

import asyncio
import shutil
import threading
import time

import pytest
from fastapi.testclient import TestClient

import tts
import stt

pytestmark = pytest.mark.skipif(
    not stt.ear_supported() or shutil.which("swiftc") is None or shutil.which("say") is None,
    reason="streaming WS tests piggyback on the Phase 1 hardware gates",
)


# ---------------------------------------------------------------------------
# SentenceAssembler

def test_assembler_basic_sentences():
    asm = tts.SentenceAssembler()
    out = []
    for d in ["Right away", ", sir. I", "'ll check the calendar now."]:
        out.extend(asm.add(d))
    rest = asm.flush()
    if rest:
        out.append(rest)
    assert out == ["Right away, sir.", "I'll check the calendar now."]


def test_assembler_abbreviations():
    asm = tts.SentenceAssembler()
    emitted = asm.add("Dr. Smith arrives at five.")
    emitted += [asm.flush()]
    joined = " ".join(x for x in emitted if x)
    assert "Dr. Smith arrives at five." in joined
    # the abbreviation itself never triggered a premature split
    assert not any(x.strip() == "Dr." for x in emitted)


def test_assembler_drops_think_blocks():
    asm = tts.SentenceAssembler()
    out = asm.add("<think>internal reasoning here")
    assert out == []
    out += asm.add(" more reasoning</think>Right away, sir.")
    out += [asm.flush()]
    joined = " ".join(x for x in out if x)
    assert "internal" not in joined and "Right away, sir." in joined


def test_assembler_think_block_closed_same_delta():
    asm = tts.SentenceAssembler()
    out = asm.add("<think>hidden</think>Very good, sir.")
    out += [asm.flush()]
    joined = " ".join(x for x in out if x)
    assert "hidden" not in joined and "Very good, sir." in joined


def test_stream_sentences_async():
    async def deltas():
        for d in ["First one. Second", " one. Tail"]:
            yield d

    async def run():
        return [s async for s in tts.stream_sentences(deltas())]

    out = asyncio.run(run())
    assert out == ["First one.", "Second one.", "Tail"]


# ---------------------------------------------------------------------------
# WS integration: streaming chat path emits seq-ordered audio + stream_end
# ---------------------------------------------------------------------------

@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr("server.USE_NATIVE_STT", True)
    from server import app

    with TestClient(app) as c:
        yield c


def test_streamed_chat_over_ws(client, monkeypatch):
    """Streaming brain produces 3 sentences -> seq-ordered audio chunks + stream_end."""
    import server

    class FakeStream:
        async def generate_stream(self, messages, system, model=None, max_tokens=250, timeout=None):
            for s in ["Right away, sir.", "The calendar shows two meetings.", "Shall I prepare the brief?"]:
                await asyncio.sleep(0.05)
                yield s

    monkeypatch.setattr(server.brain, "generate_stream", FakeStream().generate_stream)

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

        ws.send_json({"type": "transcript", "text": "tell me something interesting about the moon", "isFinal": True})

        deadline = time.time() + 60
        while time.time() < deadline:
            if any(e.get("type") == "stream_end" for e in events):
                break
            time.sleep(0.2)
        stop.set()

        audio_chunks = [e for e in events if e.get("type") == "audio" and e.get("stream")]
        seqs = [c.get("seq") for c in audio_chunks]
        assert seqs == sorted(seqs) and len(seqs) >= 2, f"bad stream: {seqs}"
        assert seqs[0] == 0, "stream must start at seq 0"
        assert any(e.get("type") == "stream_end" for e in events), "stream_end missing"
        # speaking status must have been sent
        assert any(e.get("type") == "status" and e.get("state") == "speaking" for e in events)
