"""
Capability dispatcher tests.

The failure these guard against is a specific one this project keeps hitting:
an action that did not happen being announced as though it did. So most of these
assert on what gets *said*, with the capability modules stubbed — the modules
themselves are already tested where they live.
"""

from __future__ import annotations

import asyncio

import pytest

import fixo_actions
from fixo_actions import Context, run


@pytest.fixture
def calls(monkeypatch):
    """Stub every capability module the dispatcher reaches into."""
    seen: dict = {}

    class Memory:
        def remember(self, content, mem_type="fact", source="", importance=5):
            seen["remember"] = (content, mem_type, source, importance)
            return 42

        def create_task(self, title, description="", priority="medium",
                        due_date="", due_time=""):
            seen["create_task"] = (title, due_date, due_time)
            return 7

        def complete_task(self, task_id):
            seen["complete_task"] = task_id

        def search_tasks(self, q):
            return [{"id": 7, "title": f"Buy {q}"}] if q else []

        def get_open_tasks(self, project=None):
            return seen.get("open_tasks", [{"id": 7, "title": "Buy milk"}])

    class Actions:
        async def open_macos_app(self, name):
            seen["open"] = name
            return {"confirmation": f"Opening {name}, sir."}

        async def close_macos_app(self, name):
            seen["close"] = name
            return {"confirmation": f"Closed {name}, sir."}

        async def control_spotify(self, command="play", query=""):
            seen["spotify"] = (command, query)
            return {"confirmation": "Playing it, sir."}

        async def execute_action(self, intent, projects=None):
            seen["execute"] = intent
            return {"confirmation": "Two nonstops, sir.", "markdown_card": "|a|\n|-|\n|b|"}

    class Calendar:
        open = True

        async def calendar_is_open(self):
            return self.open

        async def get_todays_events(self):
            return seen.get("events", [{"title": "Standup", "start": "09:30"}])

        def format_schedule_summary(self, events):
            return "One event: Standup at 09:30."

    class Mail:
        open = True

        async def mail_is_open(self):
            return self.open

        async def get_unread_messages(self, count=10):
            return seen.get("unread", [{"from": "bank"}] * 3)

        def format_unread_summary(self, msgs):
            return f"{len(msgs)} unread."

    class Notes:
        open = True

        async def notes_is_open(self):
            return self.open

        async def get_recent_notes(self, count=10, limit=None, quiet=False):
            return [{"title": "Shopping"}]

        async def read_note(self, title):
            return f"{title}: eggs, milk"

        async def create_apple_note(self, title, body, folder="Notes"):
            seen["note"] = (title, body)
            return True

    monkeypatch.setitem(__import__("sys").modules, "memory", Memory())
    monkeypatch.setitem(__import__("sys").modules, "actions", Actions())
    monkeypatch.setitem(__import__("sys").modules, "calendar_access", Calendar())
    monkeypatch.setitem(__import__("sys").modules, "mail_access", Mail())
    monkeypatch.setitem(__import__("sys").modules, "notes_access", Notes())
    return seen


def act(name, target=""):
    return asyncio.run(run({"action": name, "target": target}))


# ── honesty ──────────────────────────────────────────────────────────────────


def test_an_unwired_action_refuses_instead_of_performing():
    """
    The old chain had a branch for everything; the daemon has one for some. The
    dangerous version of "not implemented" is a confident "Right away, sir."
    """
    result = act("research", "quantum computing")
    assert "not wired" in result.text.lower()
    assert result.deferred is None


def test_an_unknown_action_is_not_guessed():
    assert "not something i know how to do" in act("make_tea").text.lower()


def test_a_broken_capability_reports_the_failure(calls, monkeypatch):
    import actions

    async def explode(name):
        raise RuntimeError("AppleScript timed out")

    monkeypatch.setattr(actions, "open_macos_app", explode)
    result = act("open_app", "Notes")
    assert "did not work" in result.text.lower()
    assert "AppleScript timed out" in result.text


def test_the_catalogue_only_offers_what_works():
    """
    Telling the model it can ask for weather is an invitation to promise it and
    then walk it back a second later.
    """
    catalogue = fixo_actions.capability_catalogue().upper()
    assert "[ACTION:CHECK_CALENDAR]" in catalogue
    assert "[ACTION:WEATHER]" in catalogue        # ported, so advertised
    assert "[ACTION:RESEARCH]" not in catalogue   # still not wired
    assert "[ACTION:FIRECRAWL]" not in catalogue


# ── what does work ───────────────────────────────────────────────────────────


def test_memory_keeps_the_fact_and_says_so(calls):
    result = act("remember", "the repo ships on Friday")
    assert calls["remember"][0] == "the repo ships on Friday"
    assert "noted" in result.text.lower()


def test_task_fields_split_on_the_bars(calls):
    act("add_task", "Buy milk ||| 2026-10-01 ||| 09:00")
    assert calls["create_task"] == ("Buy milk", "2026-10-01", "09:00")


def test_tasks_are_listed_with_a_card_for_the_screen(calls):
    calls["open_tasks"] = [{"id": i, "title": f"t{i}"} for i in range(12)]
    result = act("check_tasks")
    assert "12 open tasks" in result.text
    assert result.card.startswith("**Open tasks**")
    assert "…and 4 more" in result.card


def test_a_task_completes_by_id_or_by_search(calls):
    act("complete_task", "7")
    assert calls["complete_task"] == 7
    act("complete_task", "milk")
    assert calls["complete_task"] == 7


def test_applications_return_their_own_confirmation(calls):
    assert act("open_app", "Spotify").text == "Opening Spotify, sir."
    assert act("close_app", "Spotify").text == "Closed Spotify, sir."
    act("spotify", "play ||| Bohemian Rhapsody")
    assert calls["spotify"] == ("play", "Bohemian Rhapsody")


def test_flights_carry_their_card(calls):
    result = act("flights", "Dubai")
    assert result.card
    assert calls["execute"]["action"] == "flights"


# ── the slow ones ────────────────────────────────────────────────────────────


def test_a_lookup_answers_now_and_reports_later(calls):
    """
    A calendar read takes seconds. Making the user sit in silence to hear one
    sentence is worse than acknowledging, then reporting.
    """
    result = act("check_calendar")
    assert result.text == "Checking the calendar, sir."
    assert asyncio.run(result.deferred()) == "One event: Standup at 09:30."


def test_mail_reports_and_stays_read_only(calls):
    result = act("check_mail")
    assert asyncio.run(result.deferred()) == "3 unread."


def test_an_empty_inbox_is_not_reported_as_a_failure(calls):
    calls["unread"] = []
    assert "clear" in asyncio.run(act("check_mail").deferred()).lower()


@pytest.mark.parametrize("action,module_name,expect", [
    ("check_mail", "mail_access", "Mail is closed"),
    ("check_calendar", "calendar_access", "Calendar is closed"),
    ("read_note", "notes_access", "Notes is closed"),
])
def test_a_closed_app_says_closed_rather_than_empty(calls, action, module_name, expect):
    """
    "Nothing scheduled" and "I did not look, your calendar is shut" are different
    sentences. The first one is a lie if the app was never open — and FixO does
    not open these apps to look, so the second case is the common one.
    """
    import sys

    sys.modules[module_name].open = False
    out = asyncio.run(act(action).deferred())
    assert expect in out, out


def test_a_note_that_would_not_save_says_so(calls, monkeypatch):
    import notes_access

    async def refused(title, body, folder="Notes"):
        return False

    monkeypatch.setattr(notes_access, "create_apple_note", refused)
    out = asyncio.run(act("create_note", "Shopping ||| eggs").deferred())
    assert "would not accept" in out.lower()


# ── tags ─────────────────────────────────────────────────────────────────────


def test_tags_are_read_in_order_and_stripped_for_speech():
    text = "Yes sir. [ACTION:OPEN_APP] Notes [ACTION:CHECK_TASKS]"
    tags = fixo_actions.extract_tags(text)
    assert [t["action"] for t in tags] == ["open_app", "check_tasks"]
    assert tags[0]["target"] == "Notes"
    assert "[ACTION" not in fixo_actions.strip_tags(text)


def test_the_dispatcher_does_not_claim_the_globe():
    """gev_bridge owns geospatial actions; two dispatchers for one globe is drift."""
    assert not fixo_actions.is_handled("gev_fly")
    assert not any(k.startswith("gev_") for k in fixo_actions.HANDLERS)


def test_a_target_stops_at_the_next_tag():
    """
    A greedy target swallowed the second tag whole, so `[ACTION:A] x
    [ACTION:B]` quietly became one action whose target was "x [ACTION:B]" — a
    command that ran with brackets in it and looked like it had succeeded.
    """
    tags = fixo_actions.extract_tags("[ACTION:ADD_TASK] buy milk [ACTION:CHECK_TASKS]")
    assert [t["action"] for t in tags] == ["add_task", "check_tasks"]
    assert tags[0]["target"] == "buy milk"
    assert "[" not in tags[0]["target"]


def test_a_multiline_target_survives():
    tags = fixo_actions.extract_tags("[ACTION:CREATE_NOTE] Shopping ||| eggs\nmilk")
    assert tags[0]["target"] == "Shopping ||| eggs\nmilk"
