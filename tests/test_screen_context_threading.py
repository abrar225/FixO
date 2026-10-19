"""A screen read in this turn is the context the next click uses."""

from __future__ import annotations

import pytest

from tests.test_turn_runner import ScriptedBrain, drive


@pytest.fixture(autouse=True)
def isolated_goals(monkeypatch, tmp_path):
    import memory
    import app.db.connection as connection

    db_path = tmp_path / "voice.db"
    monkeypatch.setattr(connection, "DB_PATH", db_path)
    monkeypatch.setattr(memory, "DB_PATH", db_path)


SCREEN = "The first result is GSMArena's iPhone 18 Pro Max page."


@pytest.fixture
def screen_and_click(monkeypatch):
    seen: dict = {}

    async def describe(brain, user_query=""):
        return SCREEN

    async def click(selector_or_text, context_text="", brain=None):
        seen["selector"] = selector_or_text
        seen["context"] = context_text
        return "Clicked 'GSMArena iPhone 18 Pro Max', sir."

    monkeypatch.setattr("screen.describe_screen", describe)
    monkeypatch.setattr("browser_agent.click_element", click)
    return seen


def test_step_context_populated(screen_and_click):
    brain = ScriptedBrain(
        "[ACTION:DESCRIBE_SCREEN] the desktop\n[ACTION:BROWSER_CLICK] first result",
        followups=["DONE"],
    )
    result, io = drive(brain, "read the screen and click the first result")
    assert result.actions == ["describe_screen", "browser_click"]
    assert SCREEN in screen_and_click["context"]
    assert any(SCREEN in line for line in io.spoken)


def test_browser_click_uses_screen_context(screen_and_click):
    brain = ScriptedBrain(
        "[ACTION:DESCRIBE_SCREEN] the desktop\n[ACTION:BROWSER_CLICK] first result",
        followups=["DONE"],
    )
    drive(brain, "read the screen and click the first result")
    assert screen_and_click["selector"] == "first result"
    assert screen_and_click["context"].startswith("Looking at the screen, sir.")
    assert SCREEN in screen_and_click["context"]


def test_followup_evidence_includes_step_context(screen_and_click):
    brain = ScriptedBrain(
        "[ACTION:DESCRIBE_SCREEN] the desktop",
        followups=["DONE"],
    )
    drive(brain, "read the screen and click the first result")
    evidence = brain.generate_calls[0]["messages"][0]["content"]
    assert SCREEN in evidence
    assert "User asked: read the screen and click the first result" in evidence
