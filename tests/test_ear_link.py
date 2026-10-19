"""
Ear tests.

The microphone path is where FixO either hears you or does not, and every
failure mode here is silent: a dropped preroll loses the first words of a
command, and a gate that never opens means STT runs on nothing forever. So the
tests drive the raw-frame accounting directly, with the subprocess stubbed.
"""

from __future__ import annotations

import asyncio

import pytest

import ear_link
from ear_link import EarLink


class FakeDaemon:
    def __init__(self, events=None):
        self.state = "running"
        self.fed = []
        self._events = events or []
        self.stopped = False

    async def start(self):
        return {"type": "ready"}

    async def feed(self, pcm):
        self.fed.append(pcm)

    async def stop(self):
        self.stopped = True

    def health(self):
        return {"state": self.state}

    async def events(self):
        for evt in self._events:
            yield evt
        await asyncio.sleep(3600)  # then block, like the real pump


class FakeWake:
    """Fires on the frame b'\x01' so tests control exactly when a hit happens."""

    def __init__(self):
        self.seen = []

    def feed(self, pcm):
        self.seen.append(pcm)
        return pcm == b"\x01"


class FakeVad:
    def __init__(self):
        self.seen = []

    def feed(self, pcm):
        self.seen.append(pcm)
        return pcm == b"\x02"


@pytest.fixture
def stub(monkeypatch):
    """Wire the ear to fakes; returns the stubs so a test can inspect them."""
    daemon, wake, vad = FakeDaemon(), FakeWake(), FakeVad()
    monkeypatch.setattr(ear_link.stt, "ear_supported", lambda: True)
    monkeypatch.setattr(ear_link.stt, "EarDaemon", lambda **kw: daemon)
    monkeypatch.setattr(ear_link.stt, "WakeWordDetector", lambda: wake)
    monkeypatch.setattr(ear_link.stt, "SileroVad", lambda: vad)
    daemon_stub = daemon
    return type("S", (), {"daemon": daemon_stub, "wake": wake, "vad": vad})


def _drain(ear, seconds=0.2):
    async def run():
        await asyncio.sleep(seconds)

    asyncio.run(run())


def test_without_the_ear_binary_the_link_stays_quiet(monkeypatch):
    monkeypatch.setattr(ear_link.stt, "ear_supported", lambda: False)
    ear = EarLink(on_transcript=lambda t: None)
    assert asyncio.run(ear.start()) is False
    # Feeding must not raise: the caller has no idea the model is missing.
    asyncio.run(ear.feed(b"\x00" * 3200))


def test_frames_reach_stt_when_not_gated(stub):
    ear = EarLink(gate_stt_on_wake=False)
    assert asyncio.run(ear.start()) is True
    asyncio.run(ear.feed(b"a" * 10))
    asyncio.run(ear.feed(b"b" * 10))
    assert stub.daemon.fed == [b"a" * 10, b"b" * 10]
    asyncio.run(ear.stop())


def test_a_wake_hit_flushes_the_preroll_in_order(stub):
    """
    The words immediately before "hey fixo" are the beginning of the command. If
    the gate drops them, FixO hears "zoom in" as "in".
    """
    ear = EarLink(gate_stt_on_wake=True)
    asyncio.run(ear.start())

    asyncio.run(ear.feed(b"one"))
    asyncio.run(ear.feed(b"two"))
    assert stub.daemon.fed == [], "cold ear must not run STT on the whole room"

    asyncio.run(ear.feed(b"\x01"))  # the wake detector fires
    assert stub.daemon.fed == [b"one", b"two"], "preroll must be flushed, oldest first"

    asyncio.run(ear.feed(b"three"))
    assert stub.daemon.fed[-1] == b"three", "and the ear stays hot for the command"
    asyncio.run(ear.stop())


def test_preroll_is_bounded(stub):
    ear = EarLink(gate_stt_on_wake=True)
    asyncio.run(ear.start())
    for _ in range(4000):
        asyncio.run(ear.feed(b"x" * 4000))
    assert ear._preroll_bytes <= ear_link.PREROLL_BYTES + 8000
    asyncio.run(ear.stop())


def test_utterance_end_becomes_one_transcript(stub):
    stub.daemon._events = [
        {"type": "ready"},
        {"type": "partial", "text": "switch"},
        {"type": "partial", "text": "switch to thermal"},
        {"type": "utterance_end", "text": "switch to thermal"},
        {"type": "utterance_end", "text": "   "},
    ]
    heard = []

    async def on_transcript(text):
        heard.append(text)

    async def run():
        ear = EarLink(on_transcript=on_transcript)
        await ear.start()
        await asyncio.sleep(0.3)
        await ear.stop()
        return heard

    transcripts = asyncio.run(run())
    assert transcripts == ["switch to thermal"], "partials are not utterances"
    assert stub.daemon.stopped is True


def test_speech_onset_is_reported_for_barge_in(stub):
    onset = []

    async def on_onset():
        onset.append(1)

    ear = EarLink(on_speech_onset=on_onset)
    asyncio.run(ear.start())
    asyncio.run(ear.feed(b"quiet"))
    asyncio.run(ear.feed(b"\x02"))
    assert onset == [1]
    asyncio.run(ear.stop())


def test_a_wake_gate_without_a_wake_engine_does_not_go_deaf(monkeypatch):
    """
    Gating STT on a wake word that cannot be detected is not caution, it is a
    microphone that never opens. If the model is missing, listen to everything.
    """
    daemon = FakeDaemon()
    monkeypatch.setattr(ear_link.stt, "ear_supported", lambda: True)
    monkeypatch.setattr(ear_link.stt, "EarDaemon", lambda **kw: daemon)

    def no_model():
        raise RuntimeError("no hey_fixo model on disk")

    monkeypatch.setattr(ear_link.stt, "WakeWordDetector", no_model)
    monkeypatch.setattr(ear_link.stt, "SileroVad", lambda: FakeVad())

    ear = EarLink(gate_stt_on_wake=True)
    assert asyncio.run(ear.start()) is True
    assert ear.gate_stt_on_wake is False
    asyncio.run(ear.feed(b"audio"))
    assert daemon.fed == [b"audio"], "the ear must stay hot without a wake engine"
    asyncio.run(ear.stop())


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def advance(self, seconds):
        self.t += seconds


def test_fixo_does_not_interrupt_himself():
    """
    A microphone next to a speaker hears the speaker. The grace window is what
    keeps FixO's own voice from cutting him off.
    """
    from ear_link import BargeGate

    clock = Clock()
    gate = BargeGate(grace_s=0.4, clock=clock)
    gate.note_playback_start()

    clock.advance(0.1)
    assert gate.note_onset() is False, "echo inside the grace window"

    clock.advance(0.5)
    assert gate.note_onset() is True, "speech after the grace window interrupts"


def test_one_utterance_interrupts_once():
    """
    The VAD reports an onset per speech episode, not per frame. Repeating the
    interrupt for every frame would spam the client while it is already stopping.
    """
    from ear_link import BargeGate

    clock = Clock()
    gate = BargeGate(grace_s=0.4, clock=clock)
    gate.note_playback_start()
    clock.advance(1.0)
    assert gate.note_onset() is True
    assert gate.note_onset() is False, "already barged in"


def test_the_gate_is_quiet_when_nothing_is_playing():
    from ear_link import BargeGate

    gate = BargeGate(clock=Clock())
    for _ in range(5):
        assert gate.note_onset() is False


def test_a_new_utterance_gets_its_own_grace_window():
    from ear_link import BargeGate

    clock = Clock()
    gate = BargeGate(grace_s=0.4, clock=clock)
    gate.note_playback_start()
    clock.advance(10)
    gate.note_playback_stop()
    assert gate.note_onset() is False, "stopped playback cannot be barged into"

    gate.note_playback_start()
    clock.advance(0.1)
    assert gate.note_onset() is False, "and the next sentence gets its own grace"


def test_bare_wake_utterance_keeps_ear_open_and_strips_prefix(stub):
    """
    Saying 'Hey, fix off.' alone must wake FixO and keep the ear hot rather than
    sending 'Hey, fix off.' to the LLM as a command.
    """
    stub.daemon._events = [
        {"type": "ready"},
        {"type": "utterance_end", "text": "Hey, fix off."},
        {"type": "utterance_end", "text": "Hey, fix off, zoom to Tokyo"},
    ]
    heard = []
    woke = []

    async def on_transcript(text):
        heard.append(text)

    async def on_wake():
        woke.append(1)

    async def run():
        ear = EarLink(on_transcript=on_transcript, on_wake=on_wake)
        await ear.start()
        await asyncio.sleep(0.3)
        await ear.stop()

    asyncio.run(run())
    assert woke == [1], "bare wake phrase must trigger on_wake"
    assert heard == ["zoom to Tokyo"], f"expected cleaned command, got {heard}"

