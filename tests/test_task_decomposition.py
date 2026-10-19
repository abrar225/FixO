"""A purchase goes to the model, and a plan stops before the order is placed."""

from __future__ import annotations

import json

import pytest

import fixo_actions
from app.core.goals import active_goal
from tests.test_goals import PathBrain
from tests.test_turn_runner import ScriptedBrain, drive


@pytest.fixture(autouse=True)
def isolated_goals(monkeypatch, tmp_path):
    import memory
    import app.db.connection as connection

    db_path = tmp_path / "voice.db"
    monkeypatch.setattr(connection, "DB_PATH", db_path)
    monkeypatch.setattr(memory, "DB_PATH", db_path)


class PlannerBrain(ScriptedBrain):
    """The planner prompt gets a JSON plan. Later follow-ups get DONE."""

    def __init__(self, reply: str, plan: str):
        super().__init__(reply, followups=["DONE"])
        self.plan = plan

    async def generate(self, messages, system="", max_tokens=120, timeout=6.0, **kwargs):
        self.generate_calls.append({
            "messages": messages,
            "system": system,
            "max_tokens": max_tokens,
            "timeout": timeout,
        })
        lowered = (system or "").lower()
        if "task planner" in lowered or "json array" in lowered:
            return type(self)._response(self.plan)
        content = self.followups.pop(0) if self.followups else "DONE"
        return type(self)._response(content)

    @staticmethod
    def _response(content: str):
        message = type("M", (), {"content": content})()
        choice = type("C", (), {"message": message})()
        return type("R", (), {"choices": [choice]})()


def _stub_browser(monkeypatch):
    clicked: list[str] = []

    async def navigate(url):
        return f"Navigated to {url}, sir."

    async def extract_price(selector_hint=""):
        return "₹1,14,900"

    async def click(selector_or_text, context_text="", brain=None):
        clicked.append(selector_or_text)
        return f"Clicked {selector_or_text!r}, sir."

    monkeypatch.setattr("browser_agent.navigate", navigate)
    monkeypatch.setattr("browser_agent.extract_price", extract_price)
    monkeypatch.setattr("browser_agent.click_element", click)
    return clicked


def test_booking_a_flight_is_not_a_purchase():
    assert fixo_actions.asks_for_purchase("book a flight") is False
    assert fixo_actions.asks_for_purchase("buy this for me") is True


def test_transactional_verb_routes_to_model(monkeypatch):
    ran: list[dict] = []

    async def fake_run(action, ctx=None):
        ran.append(dict(action))
        return fixo_actions.ActionResult(text=f"ran {action['action']}")

    monkeypatch.setattr(
        "app.core.turn_runner.system_fast_intent",
        lambda text: {"action": "open_app", "target": "Safari"},
    )
    monkeypatch.setattr("app.core.turn_runner.run_action", fake_run)
    brain = PathBrain("I can look at that, sir.", followups=["DONE"])
    result, _io = drive(brain, "buy this for me")

    assert brain.prompts, "the fast path handled a purchase"
    assert ran == []
    assert result.actions == []


def test_execute_task_parses_plan(monkeypatch):
    clicked = _stub_browser(monkeypatch)
    plan = json.dumps([
        {"action": "BROWSER_NAVIGATE", "target": "https://example.com/iphone"},
        {"action": "BROWSER_PRICE", "target": ""},
    ])
    brain = PlannerBrain("[ACTION:EXECUTE_TASK] buy the iPhone", plan)
    result, io = drive(brain, "buy the iPhone for me")
    spoken = " ".join(io.spoken)

    assert result.actions == ["execute_task", "browser_navigate", "browser_price"]
    assert "https://example.com/iphone" in spoken
    assert "₹1,14,900" in spoken
    assert clicked == []
    assert any("task planner" in call["system"].lower() for call in brain.generate_calls)


def test_execute_task_stops_at_payment(monkeypatch):
    clicked = _stub_browser(monkeypatch)
    plan = json.dumps([
        {"action": "BROWSER_NAVIGATE", "target": "https://example.com/checkout"},
        {"action": "BROWSER_CLICK", "target": "Place order"},
    ])
    brain = PlannerBrain("[ACTION:EXECUTE_TASK] buy the iPhone", plan)
    result, io = drive(brain, "buy the iPhone for me")
    spoken = " ".join(io.spoken)

    assert "browser_click" not in result.actions
    assert clicked == []
    assert "I can get you to the checkout page, sir, but I will not place the order" in spoken
    goal = active_goal()
    assert goal is not None
    assert goal["status"] == "waiting_confirm"
    pending = json.loads(goal["pending_json"])
    assert pending["action"] == "browser_click"
    assert pending["target"] == "Place order"
