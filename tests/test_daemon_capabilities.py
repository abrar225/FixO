"""
The native daemon, end to end, with the model and the capabilities stubbed.

What this guards: a spoken sentence reaching the daemon, the model asking for an
action, and that action actually being executed and spoken back. The brain is a
stub so the test does not need a GPU, a cloud key, or ten seconds; the capability
modules are stubbed so nothing actually launches.
"""

from __future__ import annotations

import sys

import pytest
from fastapi.testclient import TestClient

import app.main as m


class StubBrain:
    def __init__(self, reply: str):
        self.reply = reply
        self.prompts = []

    def select_model(self):
        return "stub"

    async def stream_chat(self, messages=None, on_sentence_chunk=None, **kwargs):
        self.prompts.append(messages)
        return self.reply


@pytest.fixture
def daemon(monkeypatch):
    """A running /ws/voice session with no cloud, no TTS and no launched apps."""
    import sys

    class Actions:
        async def open_macos_app(self, name):
            return {"confirmation": f"Opening {name}, sir."}

        async def close_macos_app(self, name):
            return {"confirmation": f"Closed {name}, sir."}

    class Memory:
        kept = []

        def remember(self, content, mem_type="fact", source="", importance=5):
            Memory.kept.append(content)
            return 1

    # Stubbed so a test never writes into the real database.
    monkeypatch.setitem(sys.modules, "actions", Actions())
    monkeypatch.setitem(sys.modules, "memory", Memory())

    async def no_speech(text, *a, **kw):
        return b""

    monkeypatch.setattr(m, "synthesize_speech", no_speech)
    return m


def speak(client, monkeypatch, reply, said):
    """Send one utterance to the daemon and return what it said back."""
    brain = StubBrain(reply)
    monkeypatch.setattr(m, "brain", brain)
    with client.websocket_connect("/ws/voice") as ws:
        # The endpoint greets every connection with stt_mode + idle; consuming
        # those first is what stops the loop below from ending before the
        # transcript is even looked at.
        for _ in range(2):
            ws.receive_json()
        ws.send_json({"type": "transcript", "text": said, "isFinal": True})
        got = []
        for _ in range(30):
            try:
                msg = ws.receive_json()
            except Exception:
                break
            if msg.get("type") == "chat_event":
                got.append(msg.get("text", ""))
            if msg.get("type") == "status" and msg.get("state") == "idle":
                break
    return brain, got


def test_an_action_the_model_asked_for_actually_runs(monkeypatch, daemon):
    client = TestClient(m.app)
    _, got = speak(client, monkeypatch, "Right away. [ACTION:OPEN_APP] Notes", "open notes")
    assert any("Opening Notes, sir." in t for t in got), got

def test_the_model_is_told_only_what_the_daemon_can_do(monkeypatch, daemon):
    client = TestClient(m.app)
    brain, _ = speak(client, monkeypatch, "Understood.", "what can you do")
    system = brain.prompts[0][0]["content"]
    assert "[ACTION:CHECK_CALENDAR]" in system      # a real capability, offered
    assert "[ACTION:WEATHER]" not in system         # not wired, so not advertised
    assert "GEOSPATIAL ENGINE" in system            # the globe is still in there

def test_tags_never_reach_the_users_eyes_or_ears(monkeypatch, daemon):
    client = TestClient(m.app)
    _, got = speak(client, monkeypatch, "Noted. [ACTION:REMEMBER] ships on Friday",
                   "remember we ship friday")
    assert all("[ACTION" not in t for t in got), got
    assert any("Noted" in t for t in got), got
    assert sys.modules["memory"].kept == ["ships on Friday"]

def test_a_capability_that_is_not_wired_says_so_out_loud(monkeypatch, daemon):
    client = TestClient(m.app)
    _, got = speak(client, monkeypatch, "One moment. [ACTION:WEATHER] tomorrow", "weather tomorrow")
    assert any("not wired" in t.lower() for t in got), got
