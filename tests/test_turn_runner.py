"""
One spoken turn: the model asks, the runner does, and a short cloud loop may
ask again. These tests stub the brain and the capability modules so a turn
never touches the network, the screen, or data/jarvis.db.
"""

from __future__ import annotations

import asyncio
import sqlite3
import time

import pytest

import fixo_actions
from app.core.turn_runner import FOLLOWUP_SYSTEM, TurnIO, TurnRunner
from fixo_actions import ActionResult


class _Message:
    def __init__(self, content: str):
        self.content = content


class _Choice:
    def __init__(self, content: str):
        self.message = _Message(content)


class _Response:
    def __init__(self, content: str):
        self.choices = [_Choice(content)]


class ScriptedBrain:
    """Not a HybridBrain, so a fast system command still takes the model path."""

    def __init__(self, reply: str, followups: list[str] | None = None, mode: str = "cloud"):
        self.reply = reply
        self.followups = list(followups or [])
        self.mode = mode
        self.last_connect_ms = 12.0
        self.last_model_used = "stub-model"
        self.prompts: list = []
        self.generate_calls: list[dict] = []
        self.speculative: list = []

    async def stream_chat(
        self,
        messages=None,
        on_token=None,
        on_speculative_action="missing",
        on_sentence_chunk=None,
        **kwargs,
    ):
        self.prompts.append(messages)
        self.speculative.append(on_speculative_action)
        if on_token:
            on_token("x")
        return self.reply

    async def generate(self, messages, system="", max_tokens=120, timeout=6.0, **kwargs):
        self.generate_calls.append({
            "messages": messages,
            "system": system,
            "max_tokens": max_tokens,
            "timeout": timeout,
        })
        content = self.followups.pop(0) if self.followups else "DONE"
        return _Response(content)


class CollectingIO:
    def __init__(self):
        self.spoken: list[str] = []
        self.chats: list[str] = []
        self.cards: list[str] = []
        self.gev: list[tuple] = []
        self.gev_tags: list[str] = []
        self.played = 0
        self.cancelled = 0

    async def speak(self, text: str) -> None:
        self.spoken.append(text)

    async def send_chat(self, text: str) -> None:
        self.chats.append(text)

    async def send_card(self, text: str) -> None:
        self.cards.append(text)

    async def set_status(self, state: str) -> None:
        return None

    async def set_glow(self, active: bool) -> None:
        return None

    def schedule_sentence(self, sentence: str):
        return sentence

    async def play_sentences(self, tasks) -> None:
        self.played += 1

    async def cancel_sentences(self, tasks) -> None:
        self.cancelled += 1

    async def dispatch_gev(self, action: str, target: str):
        self.gev.append((action, target))
        return True, f"Opening the globe, sir."

    async def run_gev_tags(self, text: str):
        self.gev_tags.append(text)
        return []


@pytest.fixture(autouse=True)
def isolated_goals(monkeypatch, tmp_path):
    """Goal rows and turn memories must not land in the live assistant database."""
    import memory
    import app.db.connection as connection

    db_path = tmp_path / "voice.db"
    monkeypatch.setattr(connection, "DB_PATH", db_path)
    monkeypatch.setattr(memory, "DB_PATH", db_path)


@pytest.fixture
def ran(monkeypatch):
    """Replace the capability dispatcher. The test records the tags, nothing launches."""
    calls: list[dict] = []

    async def fake_run(action, ctx=None):
        calls.append(dict(action))
        name = action.get("action", "")
        target = action.get("target") or ""
        line = f"ran {name} {target}".strip()
        return ActionResult(text=line)

    monkeypatch.setattr("app.core.turn_runner.run_action", fake_run)
    import memory
    monkeypatch.setattr(memory, "build_memory_context", lambda text: "")
    return calls


def drive(brain, said: str, io: CollectingIO | None = None):
    io = io or CollectingIO()
    result = asyncio.run(TurnRunner().run(
        raw_utterance=said,
        user_text=said,
        history=[],
        brain=brain,
        io=io,
        t0=time.monotonic(),
    ))
    return result, io


def test_one_tag_runs_once_and_is_not_spoken(ran):
    brain = ScriptedBrain(
        "Right away. [ACTION:OPEN_APP] Notes",
        followups=["DONE"],
    )
    result, io = drive(brain, "open notes")

    assert [c["action"] for c in ran] == ["open_app"]
    assert result.actions == ["open_app"]
    assert all("[ACTION" not in line for line in io.spoken)
    assert any("ran open_app Notes" == line for line in io.spoken)
    assert brain.speculative == [None]
    assert len(brain.generate_calls) == 1
    assert brain.generate_calls[0]["system"] == FOLLOWUP_SYSTEM
    assert brain.generate_calls[0]["max_tokens"] == 120
    assert brain.generate_calls[0]["timeout"] == 6.0
    assert result.outcome == "executed_ok"
    assert result.rounds == 1


def test_two_tags_in_one_reply_run_in_order(ran):
    brain = ScriptedBrain(
        "[ACTION:OPEN_APP] Notes\n[ACTION:CHECK_TASKS]",
        followups=["DONE"],
    )
    result, io = drive(brain, "open notes and list my tasks")

    assert [c["action"] for c in ran] == ["open_app", "check_tasks"]
    assert result.actions == ["open_app", "check_tasks"]
    assert io.spoken[0].startswith("ran open_app")
    assert io.spoken[1].startswith("ran check_tasks")
    assert all("[ACTION" not in line for line in io.spoken)


def test_cloud_followup_sees_the_first_result_then_stops_on_done(ran):
    brain = ScriptedBrain(
        "[ACTION:DESCRIBE_SCREEN] the desktop",
        followups=["[ACTION:FLIGHTS] Dubai", "DONE"],
    )
    result, io = drive(brain, "read the screen and book the cheapest flight")

    assert result.actions == ["describe_screen", "flights"]
    assert [c["action"] for c in ran] == ["describe_screen", "flights"]
    first = brain.generate_calls[0]["messages"][0]["content"]
    assert "ran describe_screen the desktop" in first
    assert "User asked: read the screen and book the cheapest flight" in first
    assert len(brain.generate_calls) == 2
    assert io.spoken == [
        "ran describe_screen the desktop",
        "ran flights Dubai",
    ]


def test_a_repeated_followup_of_the_same_target_is_dropped(ran):
    brain = ScriptedBrain(
        "[ACTION:DESCRIBE_SCREEN] the desktop",
        followups=["[ACTION:DESCRIBE_SCREEN] the desktop", "DONE"],
    )
    result, _io = drive(brain, "read the screen")

    assert [c["action"] for c in ran] == ["describe_screen"]
    assert result.actions == ["describe_screen"]
    # The duplicate is the whole follow-up, so the loop stops without a second call.
    assert len(brain.generate_calls) == 1


def test_the_local_model_runs_the_action_and_does_not_get_a_followup(ran):
    brain = ScriptedBrain(
        "[ACTION:OPEN_APP] Notes",
        followups=["[ACTION:FLIGHTS] Dubai"],
        mode="local",
    )
    result, io = drive(brain, "open notes")

    assert result.actions == ["open_app"]
    assert result.tier == "local"
    assert brain.generate_calls == []
    assert result.rounds == 0
    assert "STRICT" in brain.prompts[0][0]["content"]
    assert any("Notes" in line for line in io.spoken)


def test_yes_with_nothing_pending_is_ordinary_chat(ran):
    brain = ScriptedBrain("Yes, sir.", followups=["[ACTION:OPEN_APP] Notes"])
    result, io = drive(brain, "yes")

    assert result.actions == []
    assert ran == []
    assert io.chats == ["Yes, sir."]
    assert io.spoken == []
    assert brain.generate_calls == []
    assert result.outcome == "answered"


def test_a_followup_that_raises_keeps_the_action_already_spoken(ran):
    brain = ScriptedBrain("[ACTION:OPEN_APP] Notes")

    async def boom(messages, system="", max_tokens=120, timeout=6.0, **kwargs):
        raise RuntimeError("gateway down")

    brain.generate = boom
    result, io = drive(brain, "open notes")

    assert result.actions == ["open_app"]
    assert result.outcome == "executed_ok"
    assert io.spoken == ["ran open_app Notes"]
    assert result.rounds == 0


def test_a_brain_without_generate_still_runs_the_action(ran, monkeypatch):
    class Quiet:
        mode = "cloud"
        last_connect_ms = 0.0
        last_model_used = ""

        async def stream_chat(self, messages=None, on_token=None,
                               on_speculative_action=None, on_sentence_chunk=None, **kwargs):
            return "[ACTION:OPEN_APP] Notes"

    result, io = drive(Quiet(), "open notes")
    assert result.actions == ["open_app"]
    assert io.spoken == ["ran open_app Notes"]


def test_a_failed_action_is_not_retried_and_a_different_one_still_runs(monkeypatch):
    """The loop may ask for a different step. It may not repeat the call that just failed."""
    calls: list[str] = []

    async def fake_run(action, ctx=None):
        calls.append(action["action"])
        if action["action"] == "describe_screen":
            return ActionResult(text="That did not work, sir: no display")
        return ActionResult(text=f"ran {action['action']}")

    monkeypatch.setattr("app.core.turn_runner.run_action", fake_run)
    import memory
    monkeypatch.setattr(memory, "build_memory_context", lambda text: "")

    brain = ScriptedBrain(
        "[ACTION:DESCRIBE_SCREEN] the desktop",
        followups=[
            "[ACTION:DESCRIBE_SCREEN] the desktop\n[ACTION:FLIGHTS] Dubai",
            "DONE",
        ],
    )
    result, io = drive(brain, "read the screen and then book a flight")

    assert calls == ["describe_screen", "flights"]
    assert result.actions == ["describe_screen", "flights"]
    assert any("did not work" in line for line in io.spoken)
    assert any(line == "ran flights" for line in io.spoken)


def test_an_obvious_globe_command_skips_the_model(ran):
    brain = ScriptedBrain("this must not be asked")
    result, io = drive(brain, "show me the globe")

    assert brain.prompts == []
    assert brain.generate_calls == []
    assert io.gev[0][0] == "gev_view"
    assert result.tier == "gev"
    assert result.actions == ["gev_view"]
    assert result.rounds == 0
    assert "globe" in io.spoken[0].lower()


def test_local_invented_result_is_refused_and_not_continued(ran):
    brain = ScriptedBrain(
        "You have two meetings at 2pm, sir.",
        followups=["[ACTION:CHECK_CALENDAR]"],
        mode="local",
    )
    result, io = drive(brain, "what is on my calendar")

    assert ran == []
    assert result.outcome == "refused"
    assert result.actions == []
    assert any("without inventing" in line for line in io.spoken)
    assert brain.generate_calls == []


def _stored(mem_type: str | None = None) -> list[dict]:
    import memory

    memory.init_db()
    rows = memory.get_recent_memories(50)
    if mem_type is None:
        return rows
    return [row for row in rows if row.get("type") == mem_type]


def test_an_explicit_remember_is_stored_without_calling_the_model(ran):
    """The cue is a rule. The unused extractor's model branch must stay unused."""
    import inspect

    from app.core import turn_runner as runner_mod

    assert "extract_memories" not in inspect.getsource(runner_mod)
    brain = ScriptedBrain("Of course, sir.")
    drive(brain, "remember that I prefer morning meetings")

    assert brain.generate_calls == []
    facts = _stored("fact")
    assert len(facts) == 1
    assert facts[0]["importance"] == 8
    assert "prefer morning meetings" in facts[0]["content"].lower()
    assert _stored("outcome") == []


def test_a_real_action_is_remembered_and_a_refusal_is_not(monkeypatch):
    import memory

    async def fake_run(action, ctx=None):
        return ActionResult(text="One event: Standup at 09:30.")

    monkeypatch.setattr("app.core.turn_runner.run_action", fake_run)
    monkeypatch.setattr(memory, "build_memory_context", lambda text: "")

    refused = ScriptedBrain(
        "You have two meetings at 2pm, sir.",
        mode="local",
    )
    drive(refused, "what is on my calendar")
    assert _stored("outcome") == []

    brain = ScriptedBrain("[ACTION:CHECK_CALENDAR]", followups=["DONE"])
    drive(brain, "what is on my calendar")
    outcomes = _stored("outcome")
    assert len(outcomes) == 1
    assert outcomes[0]["importance"] == 6
    assert "check_calendar" in outcomes[0]["content"]
    assert "Standup" in outcomes[0]["content"]
    assert outcomes[0]["content"].startswith("Asked: what is on my calendar.")


def test_a_correction_is_stored_as_the_users_sentence():
    brain = ScriptedBrain("Noted, sir.")
    drive(brain, "that's wrong, I meant Delhi")

    corrections = _stored("correction")
    assert len(corrections) == 1
    assert corrections[0]["content"] == "that's wrong, I meant Delhi"
    assert corrections[0]["importance"] == 8
    assert _stored("outcome") == []
    assert brain.generate_calls == []


def test_the_next_turn_sees_the_outcome_without_a_search_index(monkeypatch):
    """The latest outcome is read from the row, then placed in the next prompt."""
    import memory

    async def fake_run(action, ctx=None):
        return ActionResult(text="IndiGo to Delhi, sir.")

    monkeypatch.setattr("app.core.turn_runner.run_action", fake_run)
    drive(ScriptedBrain("[ACTION:FLIGHTS] Delhi", followups=["DONE"]), "find flights to Delhi")

    context = memory.build_memory_context("book the Delhi one")
    assert "LATEST OUTCOME:" in context
    assert "Delhi" in context
    assert "flights" in context

    # An unrelated sentence must not be handed that outcome just because it is newest.
    assert memory.latest_outcome_for("hello there") == ""

    later = ScriptedBrain("The Delhi one is still open, sir.")
    drive(later, "book the Delhi one")
    system = later.prompts[0][0]["content"]
    assert "LATEST OUTCOME:" in system
    assert "IndiGo to Delhi" in system


def test_plain_chat_does_not_fill_memory():
    brain = ScriptedBrain("Hello, sir.")
    for _ in range(10):
        drive(brain, "hello")
        drive(brain, "thanks")
    assert _stored() == []


@pytest.fixture
def work_sandbox(monkeypatch, tmp_path):
    """A Desktop, a dispatch file, and a launch that never starts a real engine."""
    import dispatch_registry
    import work_mode

    desktop = tmp_path / "Desktop"
    desktop.mkdir()
    launched: list[str] = []

    async def fake_launch(self, prompt):
        launched.append(prompt)
        return {"success": True, "confirmation": "Opened."}

    monkeypatch.setattr(fixo_actions, "_desktop_dir", lambda: desktop)
    monkeypatch.setattr(work_mode, "SESSION_FILE", tmp_path / "session.json")
    monkeypatch.setattr(work_mode, "select_default_engine", lambda: "opencode")
    monkeypatch.setattr(dispatch_registry, "DB_PATH", tmp_path / "dispatch.db")
    monkeypatch.setattr(work_mode.WorkSession, "launch_terminal", fake_launch)
    work_mode.reset_voice_session()
    return {"desktop": desktop, "launched": launched}


def test_build_creates_the_folder_and_names_the_engine(work_sandbox):
    brain = ScriptedBrain(
        "[ACTION:BUILD] a notes app called pebble",
        followups=["DONE"],
    )
    result, io = drive(brain, "build a notes app called pebble")

    folder = work_sandbox["desktop"] / "pebble"
    assert folder.is_dir()
    assert result.actions == ["build"]
    spoken = " ".join(io.spoken)
    assert "OpenCode is on it, in pebble on the Desktop, sir." == spoken or (
        "OpenCode" in spoken and "pebble" in spoken and "Desktop" in spoken
    )
    assert work_sandbox["launched"]
    assert "pebble" in work_sandbox["launched"][0] or "notes app" in work_sandbox["launched"][0]
    from dispatch_registry import DispatchRegistry
    row = DispatchRegistry().get_most_recent()
    assert row is not None
    assert row["status"] == "building"
    assert row["project_name"] == "pebble"


def test_a_missing_engine_leaves_no_folder(work_sandbox, monkeypatch):
    import work_mode

    monkeypatch.setattr(work_mode, "select_default_engine", lambda: None)
    result, io = drive(
        ScriptedBrain("[ACTION:BUILD] a notes app called pebble", followups=["DONE"]),
        "build a notes app called pebble",
    )
    assert not (work_sandbox["desktop"] / "pebble").exists()
    assert work_sandbox["launched"] == []
    assert "No coding engine is installed, sir." in " ".join(io.spoken)
    assert "on it" not in " ".join(io.spoken).lower()
    from dispatch_registry import DispatchRegistry
    assert DispatchRegistry().get_active() == []
    assert result.actions == ["build"]


def test_a_failed_launch_is_not_announced_as_started(work_sandbox, monkeypatch):
    import work_mode
    from dispatch_registry import DispatchRegistry

    async def failed(self, prompt):
        work_sandbox["launched"].append(prompt)
        return {"success": False, "confirmation": "Terminal would not open, sir."}

    monkeypatch.setattr(work_mode.WorkSession, "launch_terminal", failed)
    _result, io = drive(
        ScriptedBrain("[ACTION:BUILD] a notes app called pebble", followups=["DONE"]),
        "build a notes app called pebble",
    )
    spoken = " ".join(io.spoken)
    assert "Terminal would not open, sir." in spoken
    assert "on it" not in spoken.lower()
    assert DispatchRegistry().get_most_recent()["status"] == "failed"


def test_an_existing_path_is_used_instead_of_a_new_desktop_folder(work_sandbox, tmp_path):
    existing = tmp_path / "client-app"
    existing.mkdir()
    _result, io = drive(
        ScriptedBrain(f"[ACTION:BUILD] build the api in {existing}", followups=["DONE"]),
        f"build the api in {existing}",
    )
    assert list(work_sandbox["desktop"].iterdir()) == []
    assert existing.is_dir()
    assert "client-app" in " ".join(io.spoken)
    assert "on the Desktop" not in " ".join(io.spoken)


def test_a_followup_stays_in_the_open_session_and_a_clock_question_does_not(work_sandbox):
    drive(
        ScriptedBrain("[ACTION:BUILD] a notes app called pebble", followups=["DONE"]),
        "build a notes app called pebble",
    )
    assert (work_sandbox["desktop"] / "pebble").is_dir()
    first_launches = len(work_sandbox["launched"])

    brain = ScriptedBrain("This must not be asked, sir.")
    result, io = drive(brain, "add a dark mode")
    assert brain.prompts == []
    assert result.actions == ["prompt_project"]
    assert len(work_sandbox["launched"]) == first_launches + 1
    assert "add a dark mode" in work_sandbox["launched"][-1]
    assert list(work_sandbox["desktop"].iterdir()) == [work_sandbox["desktop"] / "pebble"]
    assert "taking that on" in " ".join(io.spoken)

    clock = ScriptedBrain("Four o'clock, sir.")
    before = len(work_sandbox["launched"])
    drive(clock, "what time is it")
    assert len(work_sandbox["launched"]) == before
    assert clock.prompts


def test_agy_followup_stays_in_the_same_folder(work_sandbox, monkeypatch):
    import work_mode

    monkeypatch.setattr(
        work_mode,
        "available_coding_engines",
        lambda: {"opencode": True, "antigravity": True, "grok": False, "ollama": True},
    )
    drive(
        ScriptedBrain("[ACTION:BUILD] a notes app called pebble", followups=["DONE"]),
        "build a notes app called pebble",
    )
    before = list(work_sandbox["desktop"].iterdir())
    brain = ScriptedBrain("This must not be asked, sir.")
    result, io = drive(brain, "add dark mode using agy")

    assert brain.prompts == []
    assert result.actions == ["prompt_project"]
    session = work_mode.get_voice_session()
    assert session.engine_name == "antigravity"
    assert session.project_name == "pebble"
    assert list(work_sandbox["desktop"].iterdir()) == before
    assert "Antigravity is taking that on, in pebble, sir." in " ".join(io.spoken)


def test_an_empty_build_asks_instead_of_launching(work_sandbox):
    _result, io = drive(ScriptedBrain("[ACTION:BUILD]", followups=["DONE"]), "build")
    assert work_sandbox["launched"] == []
    assert list(work_sandbox["desktop"].iterdir()) == []
    assert "What should I build, sir?" in " ".join(io.spoken)


# ── the eight handlers phase 1 wires ─────────────────────────────────────────


def test_firecrawl_without_a_key_does_not_open_http(monkeypatch):
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    import httpx

    class Boom:
        def __init__(self, *args, **kwargs):
            raise AssertionError("httpx must not be constructed without a key")

        async def __aenter__(self):
            raise AssertionError("httpx must not be constructed without a key")

    monkeypatch.setattr(httpx, "AsyncClient", Boom)
    result = asyncio.run(fixo_actions.run(
        {"action": "firecrawl", "target": "https://example.com|||what is this"},
    ))
    assert "not configured" in result.text.lower()
    assert result.deferred is None


def test_show_recent_says_when_nothing_is_on_record(monkeypatch):
    import dispatch_registry

    monkeypatch.setattr(
        dispatch_registry.DispatchRegistry, "get_recent", lambda self, limit=5: [],
    )
    result = asyncio.run(fixo_actions.run({"action": "show_recent", "target": ""}))
    assert result.text == "No recent builds on record, sir."


def test_watch_says_when_nothing_is_building(monkeypatch):
    import dispatch_registry

    monkeypatch.setattr(
        dispatch_registry.DispatchRegistry, "get_active", lambda self: [],
    )
    result = asyncio.run(fixo_actions.run({"action": "watch", "target": ""}))
    assert result.text == "Nothing is building, sir."


def test_inspect_tab_says_when_no_browser_tab_is_open(monkeypatch):
    import browser_vision

    async def no_tab(browser="Google Chrome", max_length=1500):
        return "No active browser tab found, sir."

    monkeypatch.setattr(browser_vision, "extract_active_webpage_summary", no_tab)
    result = asyncio.run(fixo_actions.run({"action": "inspect_tab", "target": ""}))
    assert result.text == "I cannot see a browser tab, sir."


def test_screen_speaks_the_screenshot_confirmation(monkeypatch):
    import screen

    asked: list[str] = []

    async def shot(filename=""):
        asked.append(filename)
        return {"success": True, "confirmation": "Saved screenshot to your Desktop as desk.png, sir."}

    monkeypatch.setattr(screen, "save_screenshot_to_desktop", shot)
    result = asyncio.run(fixo_actions.run({"action": "screen", "target": "desk"}))
    assert asked == ["desk"]
    assert result.text == "Saved screenshot to your Desktop as desk.png, sir."


def test_check_usage_with_nothing_on_file_says_so(monkeypatch):
    import db
    import pathlib

    class _Rows:
        def fetchall(self):
            return []

    class _Conn:
        def execute(self, *args, **kwargs):
            return _Rows()

        def close(self):
            return None

    monkeypatch.setattr(db, "get_connection", lambda: _Conn())
    original = pathlib.Path.exists

    def hidden_log(self):
        if self.name == "usage_log.jsonl":
            return False
        return original(self)

    monkeypatch.setattr(pathlib.Path, "exists", hidden_log)
    result = asyncio.run(fixo_actions.run({"action": "check_usage", "target": ""}))
    assert result.text == "I have no usage on record, sir."


def test_check_usage_survives_a_missing_patterns_table(monkeypatch):
    import db
    import pathlib

    class _Conn:
        def execute(self, *args, **kwargs):
            raise sqlite3.OperationalError("no such table: usage_patterns")

        def close(self):
            return None

    monkeypatch.setattr(db, "get_connection", lambda: _Conn())
    original = pathlib.Path.exists

    def hidden_log(self):
        if self.name == "usage_log.jsonl":
            return False
        return original(self)

    monkeypatch.setattr(pathlib.Path, "exists", hidden_log)
    result = asyncio.run(fixo_actions.run({"action": "check_usage", "target": ""}))
    assert result.text == "I have no usage on record, sir."


def test_show_research_says_when_the_file_is_empty(monkeypatch):
    import memory

    monkeypatch.setattr(memory, "memories_of_type", lambda mem_type, limit=3: [])
    result = asyncio.run(fixo_actions.run({"action": "show_research", "target": ""}))
    assert result.text == "I have no recent research on file, sir."


def test_store_research_keeps_a_real_snippet_and_skips_misses(monkeypatch):
    import memory

    kept: list[tuple] = []

    def remember(content, mem_type="fact", source="", importance=5):
        kept.append((content, mem_type, source, importance))
        return 1

    monkeypatch.setattr(memory, "remember", remember)

    fixo_actions._store_research("GitHub profile @abrar (https://github.com/abrar)")
    fixo_actions._store_research(
        "I searched public repositories for 'zep', sir, but found no exact match."
    )
    fixo_actions._store_research("I could not reach the live news feed at the moment, sir.")
    fixo_actions._store_research("")
    fixo_actions._store_research("x" * 500)

    assert len(kept) == 2
    content, mem_type, source, importance = kept[0]
    assert mem_type == "research"
    assert source == "lookup"
    assert importance == 5
    assert content.startswith("GitHub profile @abrar")
    assert len(kept[1][0]) == 400


def test_research_then_a_note_hands_the_snippet_across(monkeypatch):
    """The note is written from the lookup that just ran, once that sentence is in view."""
    snippet = "MLX runs array code on Apple silicon"
    calls: list[dict] = []

    async def fake_run(action, ctx=None):
        calls.append(dict(action))
        name = action.get("action")
        if name in {"research", "lookup"}:
            return ActionResult(text=snippet)
        if name == "create_note":
            return ActionResult(text="Saved to Notes, sir.")
        return ActionResult(text=f"ran {name}")

    monkeypatch.setattr("app.core.turn_runner.run_action", fake_run)
    said = "research laya-mlx and make a note of it"
    assert fixo_actions.sentence_has_two_jobs(said)

    class HandoffBrain(ScriptedBrain):
        def __init__(self):
            super().__init__("[ACTION:RESEARCH] laya-mlx")

        async def generate(self, messages, system="", max_tokens=120, timeout=6.0, **kwargs):
            body = messages[0]["content"]
            if snippet in body:
                self.followups = [f"[ACTION:CREATE_NOTE] laya-mlx ||| {snippet}", "DONE"]
            else:
                self.followups = ["[ACTION:CREATE_NOTE] invented phrase about quantum foam", "DONE"]
            return await ScriptedBrain.generate(
                self, messages, system=system, max_tokens=max_tokens, timeout=timeout, **kwargs,
            )

    brain = HandoffBrain()
    result, io = drive(brain, said)

    assert result.actions == ["research", "create_note"]
    assert calls[0]["action"] == "research"
    assert calls[0]["target"] == "laya-mlx"
    note = next(call for call in calls if call["action"] == "create_note")
    assert snippet in note["target"]
    assert "quantum foam" not in note["target"]
    assert snippet in brain.generate_calls[0]["messages"][0]["content"]
    assert "Results so far:" in brain.generate_calls[0]["messages"][0]["content"]
    assert "Saved to Notes, sir." in " ".join(io.spoken)
    assert all("[ACTION" not in line for line in io.spoken)
