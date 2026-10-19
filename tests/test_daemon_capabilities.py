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

# What the daemon recorded about the turn under test. The daemon fixture
# redirects record_turn here so no test ever writes into data/jarvis.db.
captured_turns: list[dict] = []


class StubBrain:
    def __init__(self, reply: str, mode: str = ""):
        self.reply = reply
        self.prompts = []
        # The daemon's local-tier guardrails read this. Empty means "cloud", the
        # path every existing capability test wants.
        if mode:
            self.mode = mode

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

    # Telemetry is captured rather than written, for the same reason — and so a
    # test can assert on what the daemon recorded about its own turn.
    captured_turns.clear()

    def capture(**fields):
        captured_turns.append(fields)

    monkeypatch.setattr(m, "record_turn", capture)

    async def no_speech(text, *a, **kw):
        return b""

    monkeypatch.setattr(m, "synthesize_speech", no_speech)
    return m


def speak(client, monkeypatch, reply, said, mode=""):
    """Send one utterance to the daemon and return what it said back."""
    brain = StubBrain(reply, mode=mode)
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

def test_typed_chat_uses_the_same_turn(monkeypatch, daemon):
    client = TestClient(m.app)
    brain = StubBrain("The desk is clear, sir.")
    monkeypatch.setattr(m, "brain", brain)
    resp = client.post("/api/chat", json={"text": "hello there"})
    assert resp.status_code == 200
    body = resp.json()
    assert "sir" in body["reply"].lower()
    assert brain.prompts


def test_the_model_is_told_only_what_the_daemon_can_do(monkeypatch, daemon):
    client = TestClient(m.app)
    brain, _ = speak(client, monkeypatch, "Understood.", "what can you do")
    system = brain.prompts[0][0]["content"]
    assert "[ACTION:CHECK_CALENDAR]" in system      # a real capability, offered
    assert "[ACTION:RESEARCH]" in system
    assert "[ACTION:BUILD]" in system
    assert "[ACTION:WATCH_PRICE]" in system
    assert "[ACTION:BROWSER_NAVIGATE]" in system
    assert "[ACTION:BROWSER_CLICK]" in system
    assert "[ACTION:EXECUTE_TASK]" in system
    assert "[ACTION:SHOW_ERRORS]" in system
    assert "[ACTION:SCREEN_GUIDE]" in system
    assert "[ACTION:SCREEN_POINT]" in system
    assert "[ACTION:SCREEN_CLICK]" in system
    assert "[ACTION:SCREEN_TYPE]" in system
    assert "GEOSPATIAL ENGINE" in system            # the globe is still in there

def test_tags_never_reach_the_users_eyes_or_ears(monkeypatch, daemon):
    client = TestClient(m.app)
    _, got = speak(client, monkeypatch, "Noted. [ACTION:REMEMBER] ships on Friday",
                   "remember we ship friday")
    assert all("[ACTION" not in t for t in got), got
    assert any("Noted" in t for t in got), got
    assert sys.modules["memory"].kept == ["ships on Friday"]

def test_a_build_tag_starts_the_coding_session(monkeypatch, daemon, tmp_path):
    """The tag reaches the work handler. Nothing here starts a real engine."""
    import dispatch_registry
    import work_mode
    import fixo_actions

    desktop = tmp_path / "Desktop"
    desktop.mkdir()
    monkeypatch.setattr(fixo_actions, "_desktop_dir", lambda: desktop)
    monkeypatch.setattr(work_mode, "SESSION_FILE", tmp_path / "session.json")
    monkeypatch.setattr(work_mode, "select_default_engine", lambda: "opencode")
    monkeypatch.setattr(dispatch_registry, "DB_PATH", tmp_path / "dispatch.db")
    work_mode.reset_voice_session()

    async def fake_launch(self, prompt):
        return {"success": True, "confirmation": "Opened."}

    monkeypatch.setattr(work_mode.WorkSession, "launch_terminal", fake_launch)
    client = TestClient(m.app)
    _, got = speak(client, monkeypatch, "One moment. [ACTION:BUILD] pebble", "build the pebble app")
    assert any("OpenCode" in t and "pebble" in t for t in got), got
    assert (desktop / "pebble").is_dir()


def test_the_daemon_records_what_it_did(monkeypatch, daemon):
    """
    The native daemon used to persist nothing, so 'why did it say that' had no
    answer. One row per turn, with the tier, the action and the outcome.
    """
    client = TestClient(m.app)
    speak(client, monkeypatch, "Right away. [ACTION:OPEN_APP] Notes", "open notes")

    assert len(captured_turns) == 1, captured_turns
    turn = captured_turns[0]
    assert turn["utterance"] == "open notes"
    assert turn["outcome"] == "executed_ok"
    assert turn["total_ms"] > 0


def test_local_tier_cannot_launch_things_for_a_conversation_question(monkeypatch, daemon):
    """
    Measured live: llama3.1:8b replied to "tell me about the sea" with an
    OPEN_TERMINAL action, and the firewall answered "I cannot execute that
    command without verbal confirmation". A fallback that invents actions must
    not get to run them.
    """
    captured_turns.clear()
    client = TestClient(m.app)
    _, got = speak(client, monkeypatch,
                   "The sea is vast, sir. [ACTION:OPEN_TERMINAL] ls",
                   "tell me about the sea", mode="local")

    assert any("vast" in t for t in got), got
    assert captured_turns[0]["action"] == "", captured_turns
    assert "Terminal" not in " ".join(got)


def test_local_tier_refuses_to_read_out_an_invented_result(monkeypatch, daemon):
    """The fallback answered a calendar request with a schedule it never fetched."""
    captured_turns.clear()
    client = TestClient(m.app)
    _, got = speak(client, monkeypatch,
                   "You have two meetings at 2pm, sir.",
                   "what is on my calendar", mode="local")

    assert any("without inventing" in t for t in got), got
    assert captured_turns[0]["outcome"] == "refused"


def test_a_spurious_action_tag_is_dropped_on_the_cloud_tier_too(monkeypatch, daemon):
    """
    Measured live with the free Groq pool as primary: "tell me about the moon"
    came back with [ACTION:REMEMBER] and FixO filed a memory instead of
    answering. Guarding only the local tier left the common path wide open.
    """
    captured_turns.clear()
    client = TestClient(m.app)
    _, got = speak(client, monkeypatch,
                   "The moon is drifting away, sir. [ACTION:REMEMBER] the moon",
                   "tell me about the moon", mode="cloud")

    assert captured_turns[0]["action"] == "", captured_turns
    assert any("drifting" in t for t in got), got
