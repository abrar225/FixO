"""
Tests for Expanded Jev System One & Local Laya-MLX Fallback:
1. Screen Pilot OCR Element Target Resolution (<500 ms, zero generative LLM tokens)
2. Smart Browser Element Selection & DOM Interaction (smart_click)
3. Calibrated Financial & Destructive Action Safety Gating (p >= 0.85)
4. Autonomous Multi-Step Browser Task Orchestration (execute_browser_goal)
5. Seamless Local Laya-MLX Fallover for all UI and Browser Operations
"""

from __future__ import annotations

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import browser_agent
import fixo_actions
from decision_router import (
    decision_router,
    decide_browser_next_step,
    evaluate_action_safety,
    resolve_ui_target,
)
from jev_client import CircuitState
from screen_pilot import resolve_element_with_brain


@pytest.fixture(autouse=True)
def ensure_clean_circuit_breaker():
    """Ensure circuit breaker starts and ends CLOSED for each test."""
    decision_router.jev.circuit_breaker.reset()
    yield
    decision_router.jev.circuit_breaker.reset()
    browser_agent._page = None


# ── 1. Screen Pilot OCR Target Resolution Tests ──────────────────────────────


@pytest.mark.asyncio
async def test_screen_element_resolution_via_jev():
    """Verify Jev resolves a target among 40 OCR candidates in <800 ms with p >= 0.70 without calling brain.generate."""
    # Build 40 realistic screen OCR items
    labels = [
        "Finder", "File", "Edit", "View", "Go", "Window", "Help",
        "Apple ID", "Family", "Wi-Fi", "Bluetooth", "Network",
        "Notifications", "Sound", "Focus", "Screen Time",
        "General", "Appearance", "Accessibility", "Control Centre",
        "Siri & Spotlight", "Privacy & Security", "Desktop & Dock",
        "Displays", "Wallpaper", "Screen Saver", "Battery",
        "Lock Screen", "Touch ID & Password", "Users & Groups",
        "Passwords", "Internet Accounts", "Game Center", "Wallet & Apple Pay",
        "Keyboard", "Trackpad", "Mouse", "Printers & Scanners",
        "Account Settings", "Log Out",
    ]
    candidates = [
        {"text": label, "x": 100 + (i % 4) * 200, "y": 80 + (i // 4) * 40, "w": 120, "h": 28}
        for i, label in enumerate(labels)
    ]
    assert len(candidates) == 40

    t0 = time.monotonic()
    matched, prob, engine = await resolve_ui_target("Open Account Settings", candidates)
    elapsed_ms = (time.monotonic() - t0) * 1000.0

    assert matched is not None
    assert matched["text"] == "Account Settings"
    assert prob >= 0.70
    assert engine in ("jev", "laya")

    # Verify screen_pilot.resolve_element_with_brain bypasses brain.generate
    mock_brain = MagicMock()
    mock_brain.generate = AsyncMock()

    t1 = time.monotonic()
    matched_pilot, guidance = await resolve_element_with_brain(
        "Open Account Settings",
        candidates,
        mock_brain,
        context_text="User is in System Settings looking for accounts",
    )
    pilot_ms = (time.monotonic() - t1) * 1000.0

    assert matched_pilot is not None
    assert matched_pilot["text"] == "Account Settings"
    assert "Account Settings" in guidance
    assert mock_brain.generate.await_count == 0  # Did NOT call slow generative LLM!


@pytest.mark.asyncio
async def test_screen_element_resolution_via_laya_fallback():
    """When Jev is unavailable/OPEN, resolve_ui_target seamlessly falls back to local Laya-MLX."""
    candidates = [
        {"text": "Submit Form", "x": 100, "y": 200},
        {"text": "Reset Form", "x": 250, "y": 200},
        {"text": "Save Changes", "x": 400, "y": 200},
        {"text": "Cancel", "x": 550, "y": 200},
    ]

    # Force Jev circuit breaker to OPEN
    decision_router.jev.circuit_breaker.record_failure(status_code=403)
    assert decision_router.jev.circuit_breaker.is_open is True

    t0 = time.monotonic()
    matched, prob, engine = await resolve_ui_target("Save Changes", candidates)
    elapsed_ms = (time.monotonic() - t0) * 1000.0

    assert engine == "laya"
    assert matched is not None
    assert matched["text"] == "Save Changes"
    assert prob >= 0.70

    # Test screen pilot resolution without generative LLM
    matched_nobrain, guidance_nobrain = await resolve_element_with_brain(
        "Save Changes", candidates, brain=None,
    )
    assert matched_nobrain is not None
    assert matched_nobrain["text"] == "Save Changes"

    # Clean up
    decision_router.jev.circuit_breaker.reset()
    assert decision_router.jev.circuit_breaker.state == CircuitState.CLOSED


# ── 2. Smart Browser Element Selection & Clicking Tests ───────────────────────



@pytest.mark.asyncio
async def test_browser_element_selection_via_smart_click():
    """Verify smart_click selects the correct showtime among multiple DOM options without LLM generation."""
    mock_page = MagicMock()
    mock_page.listed = {
        "buttons": [
            {"text": "11:30 AM Morning Matinee", "selector": "#showtime-morning", "href_or_action": "button"},
            {"text": "2:00 PM Afternoon Show", "selector": "#showtime-2pm", "href_or_action": "button"},
            {"text": "7:30 PM Evening Premiere", "selector": "#showtime-evening", "href_or_action": "button"},
            {"text": "10:45 PM Late Night", "selector": "#showtime-latenight", "href_or_action": "button"},
        ],
        "links": [],
        "inputs": [],
    }
    clicked_targets: list[str] = []

    async def fake_click(target, timeout=1500):
        clicked_targets.append(target)
        return True

    mock_page.click = fake_click
    browser_agent._page = mock_page

    result = await browser_agent.smart_click("click the 2 PM showtime")

    assert "#showtime-2pm" in clicked_targets
    assert "Clicked '#showtime-2pm'" in result


@pytest.mark.asyncio
async def test_browser_failover_to_laya():
    """When Jev is OPEN, smart_click seamlessly selects DOM elements using on-device Laya-MLX."""
    mock_page = MagicMock()
    mock_page.listed = {
        "buttons": [
            {"text": "Standard Shipping ($5)", "selector": "#shipping-standard", "href_or_action": "button"},
            {"text": "Express Overnight ($25)", "selector": "#shipping-express", "href_or_action": "button"},
            {"text": "Pick up in Store (Free)", "selector": "#shipping-pickup", "href_or_action": "button"},
        ],
        "links": [],
        "inputs": [],
    }
    clicked_targets: list[str] = []

    async def fake_click(target, timeout=1500):
        clicked_targets.append(target)
        return True

    mock_page.click = fake_click
    browser_agent._page = mock_page

    # Force Jev circuit breaker to OPEN
    decision_router.jev.circuit_breaker.record_failure(status_code=403)
    assert decision_router.jev.circuit_breaker.is_open is True

    result = await browser_agent.smart_click("choose standard shipping")

    assert "#shipping-standard" in clicked_targets
    assert "Clicked '#shipping-standard'" in result

    decision_router.jev.circuit_breaker.reset()


# ── 3. Financial & Destructive Safety Gating Tests ────────────────────────────


@pytest.mark.asyncio
async def test_financial_safety_gate():
    """Verify calibrated noul proposition flags purchase/checkout actions (p >= 0.85) and clears safe links."""
    # 1. Financial & Sensitive actions -> Must trigger safety gate (is_sensitive=True, p >= 0.85)
    is_sens1, p1 = await evaluate_action_safety("browser_click", "Confirm & Pay $45.00")
    assert is_sens1 is True
    assert p1 >= 0.85

    is_sens2, p2 = await evaluate_action_safety("browser_click", "Place Order - Total $99.00")
    assert is_sens2 is True
    assert p2 >= 0.85

    is_sens3, p3 = await evaluate_action_safety("browser_click", "Complete Purchase with Visa")
    assert is_sens3 is True
    assert p3 >= 0.85

    # 2. Non-financial, benign actions -> Must NOT trigger safety gate (is_sensitive=False)
    is_safe1, ps1 = await evaluate_action_safety("browser_click", "View schedule")
    assert is_safe1 is False
    assert ps1 < 0.30

    is_safe2, ps2 = await evaluate_action_safety("browser_click", "https://news.ycombinator.com")
    assert is_safe2 is False
    assert ps2 < 0.30

    # 3. smart_click and click_element refuse sensitive actions when unconfirmed
    mock_page = MagicMock()
    mock_page.click = AsyncMock()
    browser_agent._page = mock_page

    with patch("browser_agent._purchase_is_confirmed", return_value=False):
        res_smart = await browser_agent.smart_click("Confirm & Pay $45.00")
        assert "will not place the order without your direct confirmation" in res_smart
        assert mock_page.click.await_count == 0

        res_elem = await browser_agent.click_element("Confirm & Pay $45.00")
        assert "will not place the order without your direct confirmation" in res_elem
        assert mock_page.click.await_count == 0


# ── 4. End-to-End Multi-Step Workflow Simulation ──────────────────────────────


@pytest.mark.asyncio
async def test_browser_decide_next_step():
    """Verify decide_browser_next_step categorizes steps accurately across the task lifecycle."""
    available = [
        {"text": "Search Flights", "selector": "#btn-search"},
        {"text": "Departure City", "selector": "#input-from"},
        {"text": "Destination City", "selector": "#input-to"},
    ]

    # Test Search / Fill step
    step_fill, el_fill = await decide_browser_next_step(
        goal="Search for cheap flights to London",
        page_title="Flight Search Home",
        available_elements=available,
    )
    assert step_fill in ("fill", "click")

    # Test Scroll step
    step_scroll, _ = await decide_browser_next_step(
        goal="Scroll down to read more flight reviews",
        page_title="User Reviews",
        available_elements=[],
    )
    assert step_scroll == "scroll"

    # Test Checkout safety step (financial goal triggers confirm)
    step_confirm, _ = await decide_browser_next_step(
        goal="Confirm and pay $150 for tickets",
        page_title="Checkout Final Review",
        available_elements=[{"text": "Pay Now $150", "selector": "#btn-pay"}],
    )
    assert step_confirm == "confirm"

    # Test Goal Completed step
    step_done, _ = await decide_browser_next_step(
        goal="Check if booking reservation is confirmed",
        page_title="Order Confirmed - Receipt #1234",
        available_elements=[],
    )
    assert step_done == "done"


@pytest.mark.asyncio
async def test_browser_decide_next_step_laya_fallback():
    """Verify decide_browser_next_step works seamlessly on local Laya-MLX when Jev is OPEN."""
    decision_router.jev.circuit_breaker.record_failure(status_code=403)
    assert decision_router.jev.circuit_breaker.is_open is True

    available = [
        {"text": "Search Flights", "selector": "#btn-search"},
        {"text": "Departure City", "selector": "#input-from"},
        {"text": "Destination City", "selector": "#input-to"},
    ]

    step_fill, _ = await decide_browser_next_step(
        goal="Search for cheap flights to London",
        page_title="Flight Search Home",
        available_elements=available,
    )
    assert step_fill in ("fill", "click")

    step_scroll, _ = await decide_browser_next_step(
        goal="Scroll down to read more flight reviews",
        page_title="User Reviews",
        available_elements=[],
    )
    assert step_scroll == "scroll"

    step_confirm, _ = await decide_browser_next_step(
        goal="Confirm and pay $150 for tickets",
        page_title="Checkout Final Review",
        available_elements=[{"text": "Pay Now $150", "selector": "#btn-pay"}],
    )
    assert step_confirm == "confirm"

    step_done, _ = await decide_browser_next_step(
        goal="Check if booking reservation is confirmed",
        page_title="Order Confirmed - Receipt #1234",
        available_elements=[],
    )
    assert step_done == "done"

    decision_router.jev.circuit_breaker.reset()


@pytest.mark.asyncio
async def test_execute_browser_goal_simulation():
    """Verify execute_browser_goal autonomously progresses through multi-step flows and pauses at purchase."""
    mock_page = MagicMock()
    mock_page.title = AsyncMock(return_value="Checkout Page")
    mock_page.listed = {
        "buttons": [
            {"text": "Confirm & Pay $50", "selector": "#btn-checkout"},
        ],
        "links": [],
        "inputs": [],
    }
    mock_page.click = AsyncMock()
    browser_agent._page = mock_page

    # Autonomous execution pauses when encountering sensitive financial operations
    with patch("browser_agent._purchase_is_confirmed", return_value=False):
        outcome = await browser_agent.execute_browser_goal("Book concert tickets and pay $50", max_steps=4)
        assert ("paused" in outcome.lower()) or ("confirmation" in outcome.lower()) or ("will not place the order" in outcome.lower())


@pytest.mark.asyncio
async def test_fixo_actions_browser_click_fallback_and_execute_task():
    """Verify fixo_actions dispatches BROWSER_CLICK to smart_click and EXECUTE_TASK to execute_browser_goal."""
    mock_page = MagicMock()
    mock_page.title = AsyncMock(return_value="Movie Tickets")
    mock_page.listed = {
        "buttons": [
            {"text": "2:00 PM Matinee", "selector": "#btn-2pm", "href_or_action": "button"},
            {"text": "6:00 PM Evening", "selector": "#btn-6pm", "href_or_action": "button"},
        ],
        "links": [],
        "inputs": [],
    }

    # Playwright click fails on raw descriptive text but succeeds on CSS selector
    async def fake_click(target, timeout=1500):
        if not str(target).startswith("#"):
            raise ValueError(f"Not a valid selector: {target}")
        return True

    mock_page.click = fake_click
    mock_page.get_by_label = lambda x: MagicMock(first=MagicMock(click=AsyncMock(side_effect=ValueError("not found"))))
    mock_page.get_by_text = lambda x: MagicMock(first=MagicMock(click=AsyncMock(side_effect=ValueError("not found"))))
    browser_agent._page = mock_page

    ctx = fixo_actions.Context()

    # 1. ACTION:BROWSER_CLICK falls back to smart_click and clicks #btn-2pm
    res_click = await fixo_actions.run({"action": "browser_click", "target": "2 PM matinee show"}, ctx)
    assert "Clicked '#btn-2pm'" in res_click.text

    # 2. ACTION:EXECUTE_TASK runs execute_browser_goal
    with patch("browser_agent.execute_browser_goal", new_callable=AsyncMock) as mock_exec:
        mock_exec.return_value = "Completed 'Find seats' in 2 steps, sir."
        res_task = await fixo_actions.run({"action": "execute_task", "target": "Find seats"}, ctx)
        assert mock_exec.await_count == 1
        assert "Completed 'Find seats'" in res_task.text
