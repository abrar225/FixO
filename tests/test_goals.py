"""
A goal that survives the utterance, and the fast path stepping aside when one
sentence asks for two kinds of work.

The database is a temp file. The stale planner tables are created on purpose
so a stray read or write would show up as a changed row.
"""

from __future__ import annotations

import asyncio
import inspect
import time

import pytest

import fixo_actions
from app.core.hybrid_brain import HybridBrain
from app.core.turn_runner import TurnRunner
from app.db.connection import get_connection
from fixo_actions import ActionResult
from tests.test_turn_runner import CollectingIO, ScriptedBrain, drive


@pytest.fixture(autouse=True)
def isolated_goals(monkeypatch, tmp_path):
    import memory
    import app.db.connection as connection

    db_path = tmp_path / "voice.db"
    monkeypatch.setattr(connection, "DB_PATH", db_path)
    monkeypatch.setattr(memory, "DB_PATH", db_path)
    conn = get_connection()
    conn.execute("CREATE TABLE plans (id INTEGER PRIMARY KEY, title TEXT)")
    conn.execute("CREATE TABLE plan_tasks (id INTEGER PRIMARY KEY, plan_id INTEGER, title TEXT)")
    conn.execute("INSERT INTO plans (title) VALUES ('stale')")
    conn.execute("INSERT INTO plan_tasks (plan_id, title) VALUES (1, 'stale task')")
    conn.commit()
    conn.close()


def _plans_unchanged() -> None:
    conn = get_connection()
    plans = conn.execute("SELECT COUNT(*) AS n FROM plans").fetchone()["n"]
    tasks = conn.execute("SELECT COUNT(*) AS n FROM plan_tasks").fetchone()["n"]
    conn.close()
    assert plans == 1
    assert tasks == 1


class PathBrain(HybridBrain):
    """A real HybridBrain so the fast path is allowed, with the network replaced."""

    def __init__(self, reply: str = "", followups: list[str] | None = None):
        super().__init__()
        self.reply = reply
        self.followups = list(followups or ["DONE"])
        self.prompts: list = []

    async def stream_chat(self, messages=None, on_token=None, on_speculative_action=None,
                           on_sentence_chunk=None, **kwargs):
        self.prompts.append(messages)
        if on_token:
            on_token("x")
        return self.reply

    async def generate(self, messages, system="", max_tokens=120, timeout=6.0, **kwargs):
        content = self.followups.pop(0) if self.followups else "DONE"
        return type("R", (), {"choices": [type("C", (), {"message": type("M", (), {"content": content})()})()]})()


def _drive(brain, said: str, io: CollectingIO | None = None):
    return drive(brain, said, io)


def test_the_goal_module_never_names_the_old_planner_tables():
    source = inspect.getsource(__import__("app.core.goals", fromlist=["goals"]))
    assert "plan_tasks" not in source
    assert "plans" not in source


def test_one_clause_and_the_overhead_phrase_are_not_two_jobs():
    assert fixo_actions.sentence_has_two_jobs("open Safari") is False
    assert fixo_actions.sentence_has_two_jobs("open Safari and Chrome") is False
    assert fixo_actions.sentence_has_two_jobs("Rain, the traffic overhead.") is False
    assert fixo_actions.sentence_has_two_jobs("Frame the traffic overhead.") is False
    assert fixo_actions.sentence_has_two_jobs(
        "read the screen and book the cheapest flight from Bombay to Delhi"
    ) is True


def test_a_compound_sentence_skips_the_fast_path_and_records_both_steps(monkeypatch):
    phrase = "read the screen and book the cheapest flight from Bombay to Delhi"
    # This is the bug: the first regex used to be the whole turn.
    assert fixo_actions.fast_intent(phrase)["action"] == "describe_screen"

    ran: list[dict] = []

    async def fake_run(action, ctx=None):
        ran.append(dict(action))
        return ActionResult(text=f"ran {action['action']}")

    monkeypatch.setattr("app.core.turn_runner.run_action", fake_run)
    brain = PathBrain(
        "[ACTION:DESCRIBE_SCREEN] the desktop\n[ACTION:FLIGHTS] Bombay to Delhi",
        followups=["DONE"],
    )
    result, _io = _drive(brain, phrase)

    assert brain.prompts, "the fast path swallowed the second job"
    assert [step["action"] for step in ran] == ["describe_screen", "flights"]
    assert result.actions == ["describe_screen", "flights"]

    from app.core import goals
    goal = goals.goal_by_id(result.goal_id)
    assert goal is not None
    assert goal["status"] == "done"
    steps = goals.steps_of(result.goal_id)
    assert [step["action"] for step in steps] == ["describe_screen", "flights"]
    assert all(step["status"] == "done" for step in steps)
    _plans_unchanged()


def test_open_safari_stays_on_the_fast_path_and_creates_no_goal(monkeypatch):
    ran: list[dict] = []

    async def fake_run(action, ctx=None):
        ran.append(dict(action))
        return ActionResult(text="Opening Safari, sir.")

    monkeypatch.setattr("app.core.turn_runner.run_action", fake_run)
    brain = PathBrain("this must not be asked")
    result, io = _drive(brain, "open Safari")

    assert brain.prompts == []
    assert ran == [{"action": "open_app", "target": "safari"}]
    assert result.tier == "fast_intent"
    assert result.goal_id in (None, 0)
    assert io.spoken == ["Opening Safari, sir."]

    from app.core import goals
    goals.ensure_table()
    assert goals.active_goal() is None
    conn = get_connection()
    count = conn.execute("SELECT COUNT(*) AS n FROM voice_goals").fetchone()["n"]
    conn.close()
    assert count == 0
    _plans_unchanged()


def test_rain_overhead_is_the_globe_frame_and_not_weather(monkeypatch):
    weather_calls: list[str] = []

    async def boom(action, ctx=None):
        weather_calls.append(action["action"])
        return ActionResult(text="should not run")

    monkeypatch.setattr("app.core.turn_runner.run_action", boom)
    brain = PathBrain("this must not be asked")
    result, io = _drive(brain, "Rain, the traffic overhead.")

    assert brain.prompts == []
    assert weather_calls == []
    assert result.tier == "gev"
    assert result.actions == ["frame_overhead"]
    assert io.gev[0][0] == "frame_overhead"
    assert "weather" not in " ".join(io.spoken).lower()


def test_flights_ask_for_cities_and_the_next_utterance_searches_them(monkeypatch):
    from flights import search_flights as real_search

    asked: list[tuple[str, str]] = []

    async def search(origin, destination, date_str="Upcoming"):
        asked.append((origin, destination))
        return {"speech": f"Two nonstops from {origin} to {destination}, sir.", "markdown_card": ""}

    monkeypatch.setattr("flights.search_flights", search)
    assert real_search is not search

    brain = PathBrain("this must not be asked")
    first, io = _drive(brain, "book a flight")

    assert asked == []
    assert io.spoken == ["Which cities, sir?"]
    assert brain.prompts == []

    from app.core import goals
    waiting = goals.goal_by_id(first.goal_id)
    assert waiting is not None
    assert waiting["status"] == "waiting_slot"

    second, later = _drive(brain, "Bombay to Delhi")
    assert asked == [("Bombay", "Delhi")]
    assert all("himmatnagar" not in part.lower() for part in asked[0])
    assert any("Bombay" in line and "Delhi" in line for line in later.spoken)
    done = goals.goal_by_id(second.goal_id)
    assert done["status"] == "done"
    _plans_unchanged()


def test_yes_with_no_open_goal_does_not_run_a_leftover_action(monkeypatch):
    from app.core import goals

    gid = goals.start_goal("already finished", summary="already finished", status="done")
    goals.add_step(gid, "delete_event", "standup", "done", "Deleted standup, sir.")
    ran: list[dict] = []

    async def fake_run(action, ctx=None):
        ran.append(dict(action))
        return ActionResult(text="should not run")

    monkeypatch.setattr("app.core.turn_runner.run_action", fake_run)
    brain = ScriptedBrain("Yes, sir.")
    result, io = _drive(brain, "yes")

    assert ran == []
    assert result.actions == []
    assert io.chats == ["Yes, sir."]
    _plans_unchanged()


def test_a_goal_older_than_fifteen_minutes_is_abandoned(monkeypatch):
    from app.core import goals

    gid = goals.start_goal("finish the notes", summary="finish the notes", status="active")
    goals.add_step(gid, "read_note", "shopping", "pending", "")
    conn = get_connection()
    conn.execute(
        "UPDATE voice_goals SET updated_at = ? WHERE id = ?",
        (time.time() - goals.GOAL_TTL_S - 60, gid),
    )
    conn.commit()
    conn.close()

    ran: list[str] = []

    async def fake_run(action, ctx=None):
        ran.append(action["action"])
        return ActionResult(text="ran it")

    monkeypatch.setattr("app.core.turn_runner.run_action", fake_run)
    brain = ScriptedBrain("Carrying on is just chat, sir.")
    result, io = _drive(brain, "do the rest")

    assert ran == []
    assert result.actions == []
    assert io.chats == ["Carrying on is just chat, sir."]
    assert goals.goal_by_id(gid)["status"] == "abandoned"
    _plans_unchanged()


def test_a_delete_question_expires_in_a_minute_and_other_goals_keep_fifteen():
    """Yes a minute later must not still be armed. An ordinary goal at that age still is."""
    from app.core import goals

    gid = goals.set_pending(
        status="waiting_confirm",
        action="delete_event",
        target="standup",
        utterance="delete the standup",
        summary="Delete standup",
    )
    conn = get_connection()
    conn.execute(
        "UPDATE voice_goals SET updated_at = ? WHERE id = ?",
        (time.time() - goals.CONFIRM_TTL_S - 1, gid),
    )
    conn.commit()
    conn.close()

    assert goals.resume_utterance("yes") is None
    assert goals.goal_by_id(gid)["status"] == "abandoned"

    live = goals.start_goal("finish the notes", summary="finish the notes", status="active")
    goals.add_step(live, "read_note", "shopping", "pending", "")
    conn = get_connection()
    conn.execute(
        "UPDATE voice_goals SET updated_at = ? WHERE id = ?",
        (time.time() - goals.CONFIRM_TTL_S - 1, live),
    )
    conn.commit()
    conn.close()

    assert goals.active_goal()["id"] == live
    assert goals.resume_utterance("do the rest")["action"] == "read_note"
    _plans_unchanged()


def test_the_second_one_uses_the_numbered_line(monkeypatch):
    from app.core import goals

    gid = goals.start_goal("pick a flight", summary="pick a flight", status="active")
    goals.add_step(
        gid, "flights", "Bombay to Delhi", "done",
        "1. Emirates EK 539 ₹18,450\n2. IndiGo 6E 1485 ₹13,200",
    )
    goals.add_step(gid, "browse", "", "pending", "")

    ran: list[dict] = []

    async def fake_run(action, ctx=None):
        ran.append(dict(action))
        return ActionResult(text=f"Opening {action.get('target')}, sir.")

    monkeypatch.setattr("app.core.turn_runner.run_action", fake_run)
    result, io = _drive(ScriptedBrain("unused"), "the second one")

    assert ran == [{"action": "browse", "target": "IndiGo 6E 1485 ₹13,200"}]
    assert result.tier == "goal"
    assert any("IndiGo 6E 1485" in line for line in io.spoken)
    assert goals.goal_by_id(gid)["status"] == "done"
    _plans_unchanged()


def test_an_open_goal_is_one_line_in_the_prompt(monkeypatch):
    from app.core import goals

    gid = goals.start_goal("book the flight", summary="book the flight", status="active")
    goals.add_step(gid, "describe_screen", "", "done", "A desktop, sir.")
    goals.add_step(gid, "flights", "", "pending", "")
    # This sentence is chat. Pinning the fast path shut keeps a loaded
    # on-device router from turning it into an action before the prompt is built.
    monkeypatch.setattr("app.core.turn_runner.system_fast_intent", lambda text: None)

    brain = PathBrain("Nothing further, sir.")
    _drive(brain, "what should we do about that")
    system = brain.prompts[0][0]["content"]
    assert "ACTIVE GOAL: book the flight." in system
    assert "Steps done: describe_screen." in system
    assert "Pending: flights." in system


def test_do_the_rest_runs_only_the_next_pending_step(monkeypatch):
    from app.core import goals

    gid = goals.start_goal("two left", summary="two left", status="active")
    goals.add_step(gid, "read_note", "shopping", "pending", "")
    goals.add_step(gid, "check_mail", "", "pending", "")
    ran: list[str] = []

    async def fake_run(action, ctx=None):
        ran.append(action["action"])
        return ActionResult(text=f"ran {action['action']}")

    monkeypatch.setattr("app.core.turn_runner.run_action", fake_run)
    result, _io = _drive(ScriptedBrain("unused"), "do the rest")

    assert ran == ["read_note"]
    assert result.actions == ["read_note"]
    assert goals.goal_by_id(gid)["status"] == "active"
    pending = [step["action"] for step in goals.steps_of(gid) if step["status"] == "pending"]
    assert pending == ["check_mail"]
    _plans_unchanged()


def test_no_while_a_slot_is_open_leaves_it():
    from app.core import goals

    gid = goals.set_pending(status="waiting_slot", action="flights", utterance="book a flight")
    result = asyncio.run(TurnRunner().run(
        raw_utterance="no",
        user_text="no",
        history=[],
        brain=ScriptedBrain("unused"),
        io=CollectingIO(),
        t0=time.monotonic(),
    ))
    assert result.reply == "Leaving that, sir."
    assert goals.goal_by_id(gid)["status"] == "abandoned"
    _plans_unchanged()
