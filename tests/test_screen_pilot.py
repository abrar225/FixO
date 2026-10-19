"""
Tests for FixO Screen & Cursor Co-Pilot (screen_pilot.py).

Verifies:
1. Deterministic element matching (exact, substring, token overlap)
2. Brain-assisted element selection and guidance when stuck on complex screens
3. Physical cursor movement and beacon tracking
4. Safety confirmation gate on payment/destructive button clicks
5. Password refusal on screen typing
"""

from __future__ import annotations

import asyncio
import json
import pytest

import screen_pilot


class FakeBrain:
    def __init__(self, response_json: dict):
        self.response_json = response_json
        self.prompts: list[str] = []

    async def generate(self, messages, system="", max_tokens=120, timeout=6.0, **kwargs):
        self.prompts.append(messages[0]["content"])

        class _Msg:
            content = json.dumps(self.response_json)

        class _Choice:
            message = _Msg()

        class _Resp:
            choices = [_Choice()]

        return _Resp()


SAMPLE_ELEMENTS = [
    {"text": "AWS Management Console", "x": 180, "y": 45, "w": 210, "h": 24},
    {"text": "Services", "x": 340, "y": 45, "w": 70, "h": 20},
    {"text": "VPC Dashboard", "x": 140, "y": 180, "w": 120, "h": 22},
    {"text": "Create VPC", "x": 1140, "y": 180, "w": 96, "h": 28},
    {"text": "Subnets", "x": 140, "y": 240, "w": 80, "h": 20},
    {"text": "Route Tables", "x": 140, "y": 280, "w": 105, "h": 20},
    {"text": "Internet Gateways", "x": 140, "y": 320, "w": 140, "h": 20},
    {"text": "Place order", "x": 980, "y": 620, "w": 110, "h": 32},
    {"text": "Password", "x": 420, "y": 300, "w": 180, "h": 26},
]


def test_clean_target_label():
    assert screen_pilot.clean_target_label("point my cursor to the Create VPC button") == "Create VPC"
    assert screen_pilot.clean_target_label("click on the Deploy button on my screen") == "Deploy"
    assert screen_pilot.clean_target_label("where should I click to configure VPC") == "configure VPC"


def test_match_element_deterministically_exact():
    matched = screen_pilot.match_element_deterministically("Create VPC", SAMPLE_ELEMENTS)
    assert matched is not None
    assert matched["text"] == "Create VPC"
    assert matched["x"] == 1140
    assert matched["y"] == 180


def test_match_element_deterministically_substring():
    matched = screen_pilot.match_element_deterministically("click VPC", SAMPLE_ELEMENTS)
    assert matched is not None
    assert "VPC" in matched["text"]


def test_match_element_deterministically_token_overlap():
    matched = screen_pilot.match_element_deterministically("Gateways for internet", SAMPLE_ELEMENTS)
    assert matched is not None
    assert matched["text"] == "Internet Gateways"


def test_resolve_element_with_brain(monkeypatch):
    from unittest.mock import AsyncMock

    # 1. Primary path: Jev / Laya resolves element with zero LLM generation
    brain = FakeBrain({
        "index": 3,
        "guidance": "I've moved your cursor to 'Create VPC' at the top right, sir — click there to begin.",
    })
    matched, guidance = asyncio.run(screen_pilot.resolve_element_with_brain(
        "I want to set up an AWS VPC network",
        SAMPLE_ELEMENTS,
        brain,
    ))
    assert matched is not None
    assert matched["text"] == "Create VPC"
    assert "Create VPC" in guidance

    # 2. Fallback path: when Jev/Laya cannot resolve, falls back to brain.generate
    from decision_router import decision_router
    monkeypatch.setattr(decision_router, "resolve_ui_target", AsyncMock(return_value=(None, 0.0, "none")))
    matched_fb, guidance_fb = asyncio.run(screen_pilot.resolve_element_with_brain(
        "I want to set up an AWS VPC network",
        SAMPLE_ELEMENTS,
        brain,
    ))
    assert matched_fb is not None
    assert matched_fb["text"] == "Create VPC"
    assert brain.prompts


def test_point_cursor_to_moves_cursor(monkeypatch):
    moved_coords = []

    async def fake_scan():
        return SAMPLE_ELEMENTS

    async def fake_move(x, y, label=""):
        moved_coords.append((x, y, label))
        return True

    monkeypatch.setattr(screen_pilot, "scan_screen_elements", fake_scan)
    monkeypatch.setattr(screen_pilot, "move_cursor_to", fake_move)

    spoken = asyncio.run(screen_pilot.point_cursor_to("Create VPC"))
    assert "Create VPC" in spoken
    assert len(moved_coords) == 1
    assert moved_coords[0][0] == 1140
    assert moved_coords[0][1] == 180


def test_guide_on_screen_moves_cursor_and_explains(monkeypatch):
    moved_coords = []
    brain = FakeBrain({
        "index": 3,
        "guidance": "Click 'Create VPC' at the top right, sir. It will open the subnet and gateway configuration wizard.",
    })

    async def fake_scan():
        return SAMPLE_ELEMENTS

    async def fake_move(x, y, label=""):
        moved_coords.append((x, y, label))
        return True

    monkeypatch.setattr(screen_pilot, "scan_screen_elements", fake_scan)
    monkeypatch.setattr(screen_pilot, "move_cursor_to", fake_move)

    spoken = asyncio.run(screen_pilot.guide_on_screen("Where do I click to start setting up VPC?", brain=brain))
    assert "Create VPC" in spoken
    assert moved_coords == [(1140, 180, "Create VPC")]


def test_screen_click_safe_element(monkeypatch):
    clicked_coords = []

    async def fake_scan():
        return SAMPLE_ELEMENTS

    async def fake_click(x, y, label=""):
        clicked_coords.append((x, y, label))
        return True

    monkeypatch.setattr(screen_pilot, "scan_screen_elements", fake_scan)
    monkeypatch.setattr(screen_pilot, "perform_screen_click", fake_click)

    spoken, needs_confirm, label = asyncio.run(screen_pilot.click_on_screen("Create VPC"))
    assert spoken == "Clicked 'Create VPC' on your screen, sir."
    assert needs_confirm is False
    assert label == "Create VPC"
    assert clicked_coords == [(1140, 180, "Create VPC")]


def test_screen_click_payment_requires_confirmation(monkeypatch):
    clicked_coords = []
    moved_coords = []

    async def fake_scan():
        return SAMPLE_ELEMENTS

    async def fake_move(x, y, label=""):
        moved_coords.append((x, y, label))
        return True

    async def fake_click(x, y, label=""):
        clicked_coords.append((x, y, label))
        return True

    monkeypatch.setattr(screen_pilot, "scan_screen_elements", fake_scan)
    monkeypatch.setattr(screen_pilot, "move_cursor_to", fake_move)
    monkeypatch.setattr(screen_pilot, "perform_screen_click", fake_click)

    spoken, needs_confirm, label = asyncio.run(screen_pilot.click_on_screen("Place order", confirmed=False))
    assert needs_confirm is True
    assert "will not click a purchase or destructive action without your direct confirmation" in spoken
    assert clicked_coords == []  # Not clicked!
    assert moved_coords == [(980, 620, "Place order")]  # Pointed cursor to it


def test_screen_click_confirmed_payment_proceeds(monkeypatch):
    clicked_coords = []

    async def fake_scan():
        return SAMPLE_ELEMENTS

    async def fake_click(x, y, label=""):
        clicked_coords.append((x, y, label))
        return True

    monkeypatch.setattr(screen_pilot, "scan_screen_elements", fake_scan)
    monkeypatch.setattr(screen_pilot, "perform_screen_click", fake_click)

    spoken, needs_confirm, label = asyncio.run(screen_pilot.click_on_screen("Place order", confirmed=True))
    assert needs_confirm is False
    assert spoken == "Clicked 'Place order' on your screen, sir."
    assert clicked_coords == [(980, 620, "Place order")]


def test_screen_type_refuses_passwords():
    spoken = asyncio.run(screen_pilot.type_on_screen("password field", "Secret123!"))
    assert "will not fill passwords" in spoken


def test_beacon_recording_and_retrieval():
    screen_pilot._record_beacon(500, 300, "Submit Button")
    beacon = screen_pilot.get_last_beacon()
    assert beacon is not None
    assert beacon["x"] == 500
    assert beacon["y"] == 300
    assert beacon["label"] == "Submit Button"
    assert "ts" in beacon
