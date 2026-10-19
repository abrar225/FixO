"""
Capability dispatcher tests.

The failure these guard against is a specific one this project keeps hitting:
an action that did not happen being announced as though it did. So most of these
assert on what gets *said*, with the capability modules stubbed — the modules
themselves are already tested where they live.
"""

from __future__ import annotations

import asyncio
import json
import time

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
        launched = 0
        fail = False

        async def calendar_is_open(self):
            return self.open

        async def _launch_calendar(self, foreground=False):
            self.launched += 1
            self.open = True

        async def get_todays_events(self, allow_launch=False):
            if allow_launch and not self.open:
                self.launched += 1
                self.open = True
            if self.fail:
                raise RuntimeError("I could not read Calendar, sir.")
            if not self.open:
                return []
            return seen.get("events", [{"title": "Standup", "start": "09:30"}])

        def format_schedule_summary(self, events):
            return "One event: Standup at 09:30."

        def is_delete_calendar_intent(self, text):
            return False

        def extract_event_title_and_time(self, raw, explicit_time=""):
            return ("Standup", explicit_time or "09:30")

        async def create_calendar_event(self, title, time_str, description=""):
            seen["created"] = (title, time_str)
            return {"confirmation": f"Scheduled {title}, sir."}

        async def delete_calendar_event(self, target=""):
            seen["deleted"] = target
            return {"confirmation": f"Removed {target} from your calendar, sir."}

    class Mail:
        open = True
        launched = 0
        fail = False

        async def mail_is_open(self):
            return self.open

        async def get_unread_messages(self, count=10, allow_launch=False):
            if allow_launch and not self.open:
                self.launched += 1
                self.open = True
            if self.fail:
                raise RuntimeError("I could not read Mail, sir.")
            if not self.open:
                return []
            return seen.get("unread", [{"from": "bank"}] * 3)

        def format_unread_summary(self, msgs):
            return f"{len(msgs)} unread."

    class Notes:
        open = True
        launched = 0
        fail = False

        async def notes_is_open(self):
            return self.open

        async def get_recent_notes(self, count=10, limit=None, quiet=False, allow_launch=False):
            if allow_launch and not self.open:
                self.launched += 1
                self.open = True
            if self.fail:
                raise RuntimeError("I could not read Notes, sir.")
            if not self.open:
                return []
            return [{"title": "Shopping"}]

        async def read_note(self, title, allow_launch=False):
            if allow_launch and not self.open:
                self.launched += 1
                self.open = True
            if self.fail:
                raise RuntimeError("I could not read Notes, sir.")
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


@pytest.fixture(autouse=True)
def isolated_goals(monkeypatch, tmp_path):
    """A delete confirmation writes a goal. That row stays out of the live database."""
    import memory
    import app.db.connection as connection

    db_path = tmp_path / "voice.db"
    monkeypatch.setattr(connection, "DB_PATH", db_path)
    monkeypatch.setattr(memory, "DB_PATH", db_path)


def act(name, target=""):
    return asyncio.run(run({"action": name, "target": target}))


# ── honesty ──────────────────────────────────────────────────────────────────


def test_an_unwired_action_refuses_instead_of_performing():
    """
    Build is a real handler now. A name that still is not one must refuse,
    rather than answer as though the work had been done.
    """
    assert "build" in fixo_actions.HANDLERS
    assert "build" not in fixo_actions.UNWIRED
    assert "prompt_project" in fixo_actions.HANDLERS
    result = act("make_tea")
    assert "not something i know how to do" in result.text.lower()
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
    assert "[ACTION:RESEARCH]" in catalogue
    assert "[ACTION:FIRECRAWL]" in catalogue
    assert "[ACTION:BUILD]" in catalogue
    assert "[ACTION:PROMPT_PROJECT]" in catalogue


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


@pytest.mark.parametrize("action,module_name,opening,summary", [
    ("check_mail", "mail_access", "Opening Mail", "3 unread."),
    ("check_calendar", "calendar_access", "Opening Calendar", "Standup"),
    ("read_note", "notes_access", "Opening Notes", "Shopping"),
])
def test_a_voice_read_opens_a_closed_app_and_then_reads(calls, action, module_name, opening, summary):
    """The voice asked to read. Open the app, then say what is actually there."""
    import sys

    module = sys.modules[module_name]
    module.open = False
    out = asyncio.run(act(action).deferred())
    assert module.launched == 1
    assert opening in out, out
    assert summary in out, out
    assert "closed" not in out.lower(), out


def test_a_failed_read_is_not_an_empty_day(calls):
    import sys

    calendar = sys.modules["calendar_access"]
    calendar.open = False
    calendar.fail = True
    out = asyncio.run(act("check_calendar").deferred())
    assert "could not read" in out.lower(), out
    assert "nothing scheduled" not in out.lower()
    assert calendar.launched == 1


def test_an_open_calendar_is_not_announced_as_opening(calls):
    out = asyncio.run(act("check_calendar").deferred())
    assert out == "One event: Standup at 09:30."
    assert "Opening" not in out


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


def test_strip_tags_removes_trailing_target_arguments():
    raw = "Right away, sir. [ACTION:WHATSAPP] Abrar ||| Hello"
    assert fixo_actions.strip_tags(raw) == "Right away, sir."


def test_fast_intent_matches_common_system_commands():
    assert fixo_actions.fast_intent("Open the WhatsApp and search for Abraar.") == {
        "action": "whatsapp",
        "target": "Abrar",
    }
    assert fixo_actions.fast_intent("Can you see the screen?") == {
        "action": "describe_screen",
        "target": "Can you see the screen?",
    }
    assert fixo_actions.fast_intent("I just want you to give me the latest detail of the weather.") == {
        "action": "weather",
        "target": "",
    }


def test_calendar_subject_extraction_and_delete_polarity():
    import calendar_access
    import laya_router

    title, t_str = calendar_access.extract_event_title_and_time(
        "I want you to open calendar and schedule a new meeting for me, subject of the meeting is planning some new idea."
    )
    assert title == "Planning some new idea"
    assert t_str == ""

    # Delete/remove commands must route to delete_event, never schedule
    for phrase in (
        "I want you to delete that scheduled meeting.",
        "Remove that scheduled meeting from calendar.",
        "Delete that meeting, both that we have scheduled.",
    ):
        hit = fixo_actions.fast_intent(phrase)
        assert hit is not None and hit["action"] == "delete_event", f"Failed on {phrase!r}: {hit}"

    # Acoustic near-misses on short delete commands must be repaired, not dropped as babble
    ok1, c1 = laya_router.filter_and_disambiguate_sync("Believe that meeting.", avg_conf=0.60)
    assert ok1 and c1 == "Delete that meeting."
    ok2, c2 = laya_router.filter_and_disambiguate_sync("We need that scheduled meeting.", avg_conf=0.59)
    assert ok2 and c2 == "Delete that scheduled meeting."



def test_capability_words_come_from_the_action_vocabulary():
    """
    "research quantum" is a real capability request; a hand-written hint list
    missed it and silently dropped the model's correct [ACTION:RESEARCH].
    """
    from fixo_actions import _capability_words

    words = _capability_words()
    for w in ("research", "flights", "spotify", "dispatch", "browse"):
        assert w in words, w


def test_in_bracket_args_and_duplicate_browse_tags_are_deduplicated_and_bounded():
    """
    Issues #1 & #3: gpt-oss-120b emitted `[ACTION:BROWSE]` at both the start and
    end of a multi-line reply, or `[ ACTION:BROWSE query="latest world news" ]`
    with arguments inside brackets. Targets must stay single-line for non-multiline
    actions and duplicate tags must be deduplicated.
    """
    multi_browse = (
        "[ACTION:BROWSE] Bombay to Delhi best flights\n"
        "Here are a few highly-rated options for the route, sir.\n"
        "[ACTION:BROWSE] Bombay to Delhi best flights"
    )
    tags = fixo_actions.extract_tags(multi_browse)
    assert len(tags) == 1
    assert tags[0]["action"] == "browse"
    assert tags[0]["target"] == "Bombay to Delhi best flights"
    assert "Here are a few" not in tags[0]["target"]

    in_bracket = 'Right away, sir. [ ACTION:BROWSE query="latest world news" ]'
    tags2 = fixo_actions.extract_tags(in_bracket)
    assert len(tags2) == 1
    assert tags2[0]["action"] == "browse"
    assert tags2[0]["target"] == "latest world news"
    assert fixo_actions.strip_tags(in_bracket) == "Right away, sir."


def test_gev_contract_actions_survive_repair_tags_without_orphaning_args():
    """
    Issue #4: `_gev_contract` is a Contract dataclass, not a dict. `_action_vocabulary()`
    must include all 28 GEV contract actions so `repair_tags()` does not strip
    `[ACTION:ANALYST_QUERY]` and leave its `layers=[...]` arguments in speech.
    """
    raw = 'Hold a moment, sir. [ACTION:ANALYST_QUERY] layers=[{"id":"satellites"}] scope={"auto":true}'
    repaired = fixo_actions.repair_tags(raw)
    assert "[ACTION:ANALYST_QUERY]" in repaired
    stripped = fixo_actions.strip_tags(repaired)
    assert "layers=" not in stripped
    assert "scope=" not in stripped
    assert stripped == "Hold a moment, sir."


def test_tier0_fast_intent_routes_news_research_and_flights_and_guards_rain_overhead():
    """
    Issues #2, #3, #8, #9: live news, research/lookup, and flight searches route
    deterministically at Tier 0, while 'Rain, the traffic overhead' does NOT
    misfire the weather handler.
    """
    news_hit = fixo_actions.fast_intent("Give me some latest news around the world.")
    assert news_hit is not None and news_hit["action"] == "news"

    research_hit = fixo_actions.fast_intent("Research about me.")
    assert research_hit is not None and research_hit["action"] == "lookup"
    assert research_hit["target"].lower() in ("me", "about me")

    flight_hit = fixo_actions.fast_intent("Search the flights from Bombay to Delhi.")
    assert flight_hit is not None and flight_hit["action"] == "flights"
    assert "bombay" in flight_hit["target"].lower() and "delhi" in flight_hit["target"].lower()

    # Issue #9: STT mishearing "Frame" as "Rain" must not trigger weather
    assert fixo_actions.fast_intent("Rain, the traffic overhead.") is None


def test_wake_phonetics_and_tts_sanitizer_regressions():
    """
    Issues #8, #9, #10, #11, #12: wake-word phonetics ('Hey, you think so?'),
    'Rain, the traffic overhead' -> 'Frame the traffic overhead', polite 'Thank you.'
    floor, and TTS Unicode/spacing cleanup.
    """
    import ear_link
    import laya_router
    from app.audio.tts_worker import _sanitize_for_tts

    was_wake, rest = ear_link.clean_wake_transcript("Hey, you think so?")
    assert was_wake is True and rest == ""
    assert ear_link.is_bare_wake("Hey, you think so?")[0] is True

    _, cmd = ear_link.clean_wake_transcript("Quit fix or native.")
    assert cmd.lower() == "quit fixo native."
    assert laya_router.apply_domain_phonetics("Quit fix or native.") == "Quit FixO Native."

    ok_rain, repaired_rain = laya_router.filter_and_disambiguate_sync(
        "Rain, the traffic overhead.", avg_conf=0.65
    )
    assert ok_rain is True
    assert repaired_rain == "Frame the traffic overhead."

    # Issue #11: "Thank you." at avg_conf=0.25 must pass, while "If" at 0.30 is dropped
    ok_thanks, _ = laya_router.filter_and_disambiguate_sync("Thank you.", avg_conf=0.25)
    assert ok_thanks is True
    ok_if, _ = laya_router.filter_and_disambiguate_sync("If", avg_conf=0.35)
    assert ok_if is False

    # Issue #12 & #10: Unicode hyphens/narrow spaces and missing sentence spaces
    sanitized = _sanitize_for_tts(
        "IndiGo 6E\u2011101 (06:00\u202f\u2192\u202f08:15).Would you like me to book? [ ACTION:BROWSE query=\"test\" ]"
    )
    assert "\u2011" not in sanitized
    assert "\u202f" not in sanitized
    assert "\u2192" not in sanitized
    assert "ACTION" not in sanitized
    assert ". Would" in sanitized


# ── phase 3: open to read, confirm a delete ─────────────────────────────────


def test_a_default_calendar_read_does_not_launch(monkeypatch):
    """Non-voice callers keep the default. A shut Calendar stays shut."""
    import calendar_access

    launched: list[bool] = []

    async def shut():
        return False

    async def boom(foreground=False):
        launched.append(True)

    async def quiet_refresh():
        return None

    monkeypatch.setattr(calendar_access, "_is_calendar_running", shut)
    monkeypatch.setattr(calendar_access, "_launch_calendar", boom)
    monkeypatch.setattr(calendar_access, "refresh_cache", quiet_refresh)
    monkeypatch.setattr(calendar_access, "_event_cache", [])
    monkeypatch.setattr(calendar_access, "_cache_time", 0)

    events = asyncio.run(calendar_access.get_todays_events())
    assert events == []
    assert launched == []


def test_a_default_mail_read_does_not_launch(monkeypatch):
    import mail_access

    launched: list[bool] = []

    async def shut():
        return False

    async def boom():
        launched.append(True)

    monkeypatch.setattr(mail_access, "mail_is_open", shut)
    monkeypatch.setattr(mail_access, "_launch_mail", boom)

    assert asyncio.run(mail_access.get_unread_messages()) == []
    assert launched == []


def test_a_default_notes_read_does_not_launch(monkeypatch):
    import notes_access

    scripts: list[str] = []

    async def shut():
        return False

    async def script(*_args, **_kwargs):
        scripts.append("ran")
        return True, "Shopping|||body", ""

    monkeypatch.setattr(notes_access, "notes_is_open", shut)
    monkeypatch.setattr(notes_access, "run_applescript", script)

    assert asyncio.run(notes_access.get_recent_notes()) == []
    assert asyncio.run(notes_access.read_note("shopping")) is None
    assert scripts == []


def test_an_empty_day_after_a_real_read_says_nothing_scheduled(calls):
    calls["events"] = []
    out = asyncio.run(act("check_calendar").deferred())
    assert "nothing scheduled" in out.lower()
    assert "could not read" not in out.lower()
    assert "opening" not in out.lower()


def test_delete_asks_and_names_the_event_before_removing_it(calls):
    from app.core import goals

    result = act("delete_event", "delete the standup")
    assert "standup" in result.text.lower()
    assert "say yes" in result.text.lower()
    assert result.deferred is None
    assert "deleted" not in calls

    goal = goals.active_goal()
    assert goal is not None
    assert goal["status"] == "waiting_confirm"
    pending = json.loads(goal["pending_json"])
    assert pending == {"action": "delete_event", "target": "standup"}


def test_a_second_delete_phrase_replaces_the_pending_title(calls):
    from app.core import goals

    act("delete_event", "delete the standup")
    result = act("delete_event", "delete the lunch")
    assert "lunch" in result.text.lower()
    assert "deleted" not in calls
    pending = json.loads(goals.active_goal()["pending_json"])
    assert pending["target"] == "lunch"


def test_yes_deletes_the_event_that_was_just_named(calls):
    import sys

    from tests.test_turn_runner import ScriptedBrain, drive

    act("delete_event", "delete the standup")
    calendar = sys.modules["calendar_access"]
    deleted: list[str] = []

    async def once(target=""):
        deleted.append(target)
        return {"confirmation": f"Removed {target} from your calendar, sir."}

    calendar.delete_calendar_event = once
    result, io = drive(ScriptedBrain("This must not be the path, sir."), "yes")

    assert deleted == ["standup"]
    spoken = " ".join(io.spoken)
    assert "Removing" in spoken
    assert "Removed standup" in spoken
    assert result.tier == "goal"
    assert result.actions == ["delete_event"]


def test_no_leaves_the_event_where_it_is(calls):
    from app.core import goals
    from tests.test_turn_runner import ScriptedBrain, drive

    act("delete_event", "delete the standup")
    result, io = drive(ScriptedBrain("unused"), "no")

    assert "deleted" not in calls
    assert any("Leaving that, sir." == line for line in io.spoken)
    assert result.actions == []
    assert result.tier == "goal"
    assert goals.active_goal() is None


def test_yes_a_minute_later_does_not_delete(calls):
    from app.core import goals
    from app.db.connection import get_connection
    from tests.test_turn_runner import ScriptedBrain, drive

    act("delete_event", "delete the standup")
    goal = goals.active_goal()
    conn = get_connection()
    conn.execute(
        "UPDATE voice_goals SET updated_at = ? WHERE id = ?",
        (time.time() - 61, int(goal["id"])),
    )
    conn.commit()
    conn.close()

    result, io = drive(ScriptedBrain("Yes, sir."), "yes")

    assert "deleted" not in calls
    assert result.actions == []
    assert io.chats == ["Yes, sir."]
    assert goals.goal_by_id(int(goal["id"]))["status"] == "abandoned"
    assert goals.active_goal() is None


def test_close_safari_closes_immediately(calls):
    from app.core import goals
    from app.core.hybrid_brain import HybridBrain
    from tests.test_turn_runner import drive

    class FastBrain(HybridBrain):
        async def stream_chat(self, *args, **kwargs):
            raise AssertionError("close Safari is decided before the model")

        async def generate(self, *args, **kwargs):
            raise AssertionError("close Safari does not wait for a yes")

    result, io = drive(FastBrain(), "close Safari")
    assert calls["close"] == "safari"
    assert any("Closed safari" in line for line in io.spoken)
    assert "say yes" not in " ".join(io.spoken).lower()
    assert result.actions == ["close_app"]
    goal = goals.active_goal()
    assert goal is None or goal["status"] != "waiting_confirm"


def test_schedule_creates_the_event_immediately(calls):
    from app.core import goals

    result = act("schedule", "Standup ||| 09:30")
    assert result.deferred is not None
    spoken = asyncio.run(result.deferred())
    assert calls["created"] == ("Standup", "09:30")
    assert "Scheduled Standup" in spoken
    goal = goals.active_goal()
    assert goal is None or goal["status"] != "waiting_confirm"


def test_mail_access_has_no_send_function():
    import inspect

    import mail_access

    source = inspect.getsource(mail_access)
    assert "def send" not in source
    assert "async def send" not in source


# ── phase 6: research evidence, then the next action ────────────────────────


class _ModelMessage:
    def __init__(self, content: str):
        self.content = content


class _ModelChoice:
    def __init__(self, content: str):
        self.message = _ModelMessage(content)


class _ModelReply:
    def __init__(self, content: str):
        self.choices = [_ModelChoice(content)]


class _HTTPResponse:
    def __init__(self, status=200, payload=None, text="", content=None):
        self.status_code = status
        self._payload = {} if payload is None else payload
        self.text = text
        self.content = text.encode("utf-8") if content is None else content

    def json(self):
        return self._payload


class ScriptedHTTP:
    """Constructor-and-client stand-in. A missing route is a 404, never the network."""

    def __init__(self):
        self.calls: list[tuple] = []
        self.constructed: list[dict] = []
        self.routes: list[tuple] = []

    def add(self, method: str, url_part: str, response: _HTTPResponse) -> None:
        self.routes.append((method, url_part, response))

    def __call__(self, *args, **kwargs):
        self.constructed.append(kwargs)
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    def _reply(self, method: str, url: str) -> _HTTPResponse:
        for want_method, part, response in self.routes:
            if want_method == method and part in url:
                return response
        return _HTTPResponse(status=404, text="", payload={})

    async def get(self, url, params=None, headers=None, **kwargs):
        self.calls.append(("GET", url, params, headers))
        return self._reply("GET", url)

    async def post(self, url, json=None, headers=None, **kwargs):
        self.calls.append(("POST", url, json, headers))
        return self._reply("POST", url)


def _install_http(monkeypatch) -> ScriptedHTTP:
    import httpx

    client = ScriptedHTTP()
    monkeypatch.setattr(httpx, "AsyncClient", client)
    return client


class _EvidenceBrain:
    """Speaks a fetched fact. Invents a sentence only when that fact never arrived."""

    def __init__(self, fact: str):
        self.fact = fact
        self.seen: list[dict] = []

    async def generate(self, messages, system="", max_tokens=160, timeout=6.0, **kwargs):
        content = messages[0]["content"]
        self.seen.append({"content": content, "system": system, "max_tokens": max_tokens})
        if self.fact in content:
            return _ModelReply(f"{self.fact}, sir.")
        return _ModelReply("I invented a 40 billion parameter claim, sir.")


def _run_lookup(action: str, target: str, brain) -> str:
    ctx = Context(brain=brain, user_text=target)
    result = asyncio.run(run({"action": action, "target": target}, ctx))
    assert result.deferred is not None
    return asyncio.run(result.deferred())


def test_page_text_drops_scripts_and_stops_at_the_caps():
    raw = (
        "<script>secretInventedToken</script><style>.x{color:red}</style>"
        "<p>Laya keeps weights in unified memory.</p>"
        + (" filler" * 500)
        + " DROPME_PAST_CAP"
    )
    text = fixo_actions._visible_page_text(raw)
    assert "Laya keeps weights in unified memory" in text
    assert "secretInventedToken" not in text
    assert "color:red" not in text
    assert "DROPME_PAST_CAP" not in text
    assert len(text) <= fixo_actions._PAGE_TEXT_CAP

    blob = b"A" * 90_000 + b"DROPME_BYTE"

    class _Big:
        async def get(self, url, headers=None):
            return _HTTPResponse(status=200, text="", content=blob)

    got = asyncio.run(fixo_actions._fetch_page_text(_Big(), "https://example.com/big"))
    assert "DROPME_BYTE" not in got
    assert len(got) <= fixo_actions._PAGE_TEXT_CAP


def test_a_lookup_summarises_only_the_fetched_evidence(monkeypatch):
    """GitHub's short hit is read as a page. The summary may repeat that page and nothing else."""
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    http = _install_http(monkeypatch)
    page = "https://github.com/ml-explore/mlx"
    html = (
        "<html><script>secretInventedToken</script><style>.x{color:red}</style>"
        "<body><p>Laya keeps weights in unified memory.</p>"
        + (" filler" * 500)
        + " DROPME_PAST_CAP</body></html>"
    )
    http.add("GET", "search/repositories", _HTTPResponse(payload={
        "items": [{
            "full_name": "ml-explore/mlx",
            "description": "Array framework for Apple silicon",
            "html_url": page,
        }],
    }))
    http.add("GET", "api.duckduckgo.com", _HTTPResponse(payload={}))
    http.add("GET", page, _HTTPResponse(text=html))

    fact = "Laya keeps weights in unified memory"
    brain = _EvidenceBrain(fact)
    spoken = _run_lookup("lookup", "laya-mlx", brain)

    assert spoken == f"{fact}, sir."
    assert "40 billion" not in spoken
    prompt = brain.seen[0]["content"]
    assert "GitHub ml-explore/mlx: Array framework for Apple silicon" in prompt
    assert f"({page})" in prompt
    assert fact in prompt
    assert "secretInventedToken" not in prompt
    assert "DROPME_PAST_CAP" not in prompt
    assert "40 billion" not in prompt
    assert "ONLY the verified search results" in brain.seen[0]["system"]
    assert http.constructed[0]["timeout"] == 6.0
    page_gets = [call for call in http.calls if call[0] == "GET" and call[1] == page]
    assert page_gets
    assert page_gets[0][3]["User-Agent"] == "FixO/1.0"
    assert not any(call[0] == "POST" for call in http.calls)
    assert not any("wikipedia.org" in call[1] for call in http.calls)


def test_a_url_lookup_without_a_key_reads_the_page_itself(monkeypatch):
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    scraped: list[str] = []

    async def boom(url, prompt=""):
        scraped.append(url)
        raise AssertionError("firecrawl must stay unused when the key is absent")

    import actions

    monkeypatch.setattr(actions, "firecrawl_scrape", boom)
    http = _install_http(monkeypatch)
    url = "https://example.com/laya"
    http.add("GET", "search/repositories", _HTTPResponse(payload={"items": []}))
    http.add("GET", "api.duckduckgo.com", _HTTPResponse(payload={}))
    http.add("GET", url, _HTTPResponse(
        text="<html><body><p>The kernel is 4 megabytes.</p></body></html>",
    ))

    fact = "The kernel is 4 megabytes"
    brain = _EvidenceBrain(fact)
    spoken = _run_lookup("lookup", url, brain)

    assert spoken == f"{fact}, sir."
    assert "not configured" not in spoken.lower()
    assert fact in brain.seen[0]["content"]
    assert scraped == []
    assert any(call[0] == "GET" and call[1] == url for call in http.calls)
    assert not any(call[0] == "POST" for call in http.calls)


def test_a_url_lookup_with_a_key_uses_the_scrape_and_skips_the_plain_fetch(monkeypatch):
    monkeypatch.setenv("FIRECRAWL_API_KEY", "test-key")
    scraped: list[str] = []
    body = "The kernel is 4 megabytes. " * 50

    async def ok(url, prompt=""):
        scraped.append(url)
        return {"success": True, "confirmation": body}

    import actions

    monkeypatch.setattr(actions, "firecrawl_scrape", ok)
    http = _install_http(monkeypatch)
    url = "https://example.com/docs"
    http.add("GET", "search/repositories", _HTTPResponse(payload={"items": []}))
    http.add("GET", "api.duckduckgo.com", _HTTPResponse(payload={}))

    fact = "The kernel is 4 megabytes"
    brain = _EvidenceBrain(fact)
    spoken = _run_lookup("research", url, brain)

    assert spoken == f"{fact}, sir."
    assert "not configured" not in spoken.lower()
    assert scraped == [url]
    assert body.strip() in brain.seen[0]["content"]
    assert not any(call[0] == "GET" and call[1] == url for call in http.calls)


def test_an_empty_lookup_says_there_is_no_match_and_does_not_ask_the_model(monkeypatch):
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    http = _install_http(monkeypatch)

    class _Silent:
        def __init__(self):
            self.called = False

        async def generate(self, *args, **kwargs):
            self.called = True
            raise AssertionError("an empty lookup must not ask the model to invent a paragraph")

    brain = _Silent()
    spoken = _run_lookup("lookup", "zep-missing", brain)

    assert "no exact match" in spoken
    assert brain.called is False
    assert http.constructed
    assert http.constructed[0]["timeout"] == 6.0


def test_firecrawl_with_a_key_posts_the_scrape_and_speaks_the_page(monkeypatch):
    monkeypatch.setenv("FIRECRAWL_API_KEY", "test-key")
    http = _install_http(monkeypatch)
    http.add("POST", "api.firecrawl.dev/v1/scrape", _HTTPResponse(payload={
        "data": {
            "markdown": "The kernel is 4 megabytes.",
            "metadata": {"title": "Laya"},
        },
    }))

    result = act("firecrawl", "https://example.com/laya")

    assert result.deferred is None
    assert "The kernel is 4 megabytes." in result.text
    assert "Laya" in result.text
    assert len(http.calls) == 1
    method, url, payload, headers = http.calls[0]
    assert method == "POST"
    assert url == "https://api.firecrawl.dev/v1/scrape"
    assert payload["url"] == "https://example.com/laya"
    assert headers["Authorization"] == "Bearer test-key"
    assert http.constructed[0]["timeout"] == 20.0


def test_news_speaks_two_headlines_and_a_failed_feed_says_so(monkeypatch):
    http = _install_http(monkeypatch)
    rss = """<?xml version="1.0"?>
<rss><channel>
<item><title>Alpha lands - BBC News</title></item>
<item><title>Beta rises - Reuters</title></item>
<item><title>Gamma waits - AP</title></item>
<item><title>Delta ends - CNN</title></item>
</channel></rss>"""
    http.add("GET", "news.google.com", _HTTPResponse(text=rss))

    result = act("news", "")
    spoken = asyncio.run(result.deferred())

    assert spoken == "Here are the top live headlines, sir: Alpha lands; Beta rises."
    assert "Gamma waits" not in spoken
    assert "Delta ends" not in spoken

    down = _install_http(monkeypatch)
    missed = act("news", "markets")
    failed = asyncio.run(missed.deferred())
    assert failed == "I could not reach the live news feed at the moment, sir."
    hosts = [call[1] for call in down.calls if call[0] == "GET"]
    assert any("news.google.com" in url for url in hosts)
    assert any("feeds.bbci.co.uk" in url for url in hosts)


def test_from_bombay_to_delhi_searches_those_cities(monkeypatch):
    import actions
    import flights

    asked: list[tuple[str, str]] = []

    async def found(origin, destination, date_str="Upcoming"):
        asked.append((origin, destination))
        return {
            "speech": "One afternoon nonstop, sir.",
            "markdown_card": "",
            "flights": [],
            "flights_url": "",
        }

    monkeypatch.setattr(flights, "search_flights", found)
    result = asyncio.run(actions.execute_action({
        "action": "flights",
        "target": "from Bombay to Delhi",
    }))

    assert asked == [("Bombay", "Delhi")]
    assert result["confirmation"] == "One afternoon nonstop, sir."
    assert "Which cities" not in result["confirmation"]


def test_look_up_flights_asks_for_cities_and_a_subject_stays_research(monkeypatch):
    import actions
    import flights

    hit = fixo_actions.fast_intent("Look up flights.")
    assert hit == {"action": "flights", "target": ""}
    subject = fixo_actions.fast_intent("Look up laya-mlx.")
    assert subject is not None
    assert subject["action"] == "lookup"
    assert subject["target"] == "laya-mlx"

    async def boom(origin, destination, date_str="Upcoming"):
        raise AssertionError("a flight search needs both cities")

    monkeypatch.setattr(flights, "search_flights", boom)
    result = asyncio.run(actions.execute_action({"action": "flights", "target": ""}))
    assert result["needs_slot"] is True
    assert "Which cities" in result["confirmation"]

