"""
End-to-End Verification Suite for FixO CTO Stabilization Fixes (Phases 1-8).

Verifies:
1. Screen Pilot Self-Targeting Exclusion & Label Cleaning (screen_pilot.py)
2. Browser Automation Dual-Engine Playwright Fallback (browser_agent.py)
3. Vision Timeout Cap (4.0s) & Fail-Fast OCR Fallback (screen.py)
4. Safe File Deletion Action & Disambiguation vs Calendar (fixo_actions.py & decision_router.py)
5. WhatsApp Intent Collision Avoidance & Order of Evaluation (fixo_actions.py)
6. RAM Threshold Relaxation for Local Brain on 16GB Mac (app/core/hybrid_brain.py & config.py)
7. Local Model Chitchat Guard & Hallucinated GEV Tag Stripping (app/core/turn_runner.py)
8. STT Phonetic Repair Rules & Flight Parsing Sanitization (laya_router.py & fixo_actions.py)
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
import pytest

import screen_pilot
import browser_agent
import screen
import fixo_actions
from app.core.config import settings
from app.core.hybrid_brain import HybridBrain, LOCAL_MIN_AVAILABLE_GB
from laya_router import apply_domain_phonetics


# =====================================================================
# Phase 1: Screen Pilot Self-Targeting Exclusion & Label Cleaning
# =====================================================================

def test_screen_pilot_filter_elements_excludes_self_subtitles():
    elements = [
        {"text": "Account Settings", "x": 200, "y": 150, "w": 120, "h": 30},
        # FixO's subtitle HUD in the bottom-right mirroring the user prompt
        {"text": "Point my cursor to the account tab", "x": 1600, "y": 950, "w": 250, "h": 40},
        # FixO HUD canned status & companion buttons
        {"text": "Listening...", "x": 1700, "y": 900, "w": 100, "h": 20},
        {"text": "FixO • Ready", "x": 1750, "y": 800, "w": 120, "h": 20},
        {"text": "🧭 Guide", "x": 1720, "y": 850, "w": 65, "h": 26},
        # Real application button near middle-right
        {"text": "General", "x": 960, "y": 200, "w": 80, "h": 25},
        # Element on secondary monitor with negative coordinates (must NOT be filtered as bottom-right)
        {"text": "Left Monitor Window", "x": -400, "y": 300, "w": 150, "h": 30},
    ]

    filtered = screen_pilot.filter_screen_elements(
        elements,
        user_prompt="Point my cursor to the account tab",
        screen_width=1920,
        screen_height=1080,
    )

    texts = [el["text"] for el in filtered]
    assert "Account Settings" in texts
    assert "General" in texts
    assert "Left Monitor Window" in texts
    assert "Point my cursor to the account tab" not in texts
    assert "Listening..." not in texts
    assert "FixO • Ready" not in texts
    assert "🧭 Guide" not in texts


def test_screen_pilot_clean_target_label():
    assert screen_pilot.clean_target_label("Point my cursor to the account tab") == "account"
    assert screen_pilot.clean_target_label("I want you to move my cursor to the setting option.") == "setting"
    assert screen_pilot.clean_target_label("Move, cursor to cookie preference option.") == "cookie preference"
    assert screen_pilot.clean_target_label("cursor to the account tab.") == "account"
    assert screen_pilot.clean_target_label("point my cursor to the Create VPC button") == "Create VPC"
    assert screen_pilot.clean_target_label("click on the Deploy button on my screen") == "Deploy"
    assert screen_pilot.clean_target_label("hover over the account tab") == "account"
    assert screen_pilot.clean_target_label("place cursor on the account tab") == "account"
    assert screen_pilot.clean_target_label("put mouse on the account tab") == "account"


# =====================================================================
# Phase 2: Browser Automation & Playwright Fallback
# =====================================================================

@pytest.mark.asyncio
async def test_browser_agent_chrome_fallback(monkeypatch):
    launch_calls = []

    class FakeChromium:
        async def launch(self, **kwargs):
            launch_calls.append(kwargs)
            if kwargs.get("channel") != "chrome":
                raise RuntimeError("Executable doesn't exist at /cache/ms-playwright/chromium. Run playwright install")
            fake_b = MagicMock()
            fake_b.new_page = AsyncMock(return_value="fake_page")
            return fake_b

    fake_playwright = MagicMock()
    fake_playwright.chromium = FakeChromium()

    monkeypatch.setattr(browser_agent, "_playwright", fake_playwright)
    monkeypatch.setattr(browser_agent, "_browser", None)
    monkeypatch.setattr(browser_agent, "_page", None)

    browser = await browser_agent.get_browser()
    assert browser is not None
    assert len(launch_calls) == 2
    assert launch_calls[0].get("channel") != "chrome"
    assert launch_calls[1].get("channel") == "chrome"

    # Reset globals
    monkeypatch.setattr(browser_agent, "_browser", None)
    monkeypatch.setattr(browser_agent, "_playwright", None)


# =====================================================================
# Phase 3: Vision Timeout Cap (4.0s) & Fail-Fast OCR Fallback
# =====================================================================

@pytest.mark.asyncio
async def test_vision_timeout_capped_at_4s(monkeypatch):
    class HangingBrain:
        def cloud_up(self):
            return True

        async def generate(self, *args, **kwargs):
            # Simulate a 10s hanging vision call
            await asyncio.sleep(10.0)
            return MagicMock()

    monkeypatch.setenv("OMNIROUTE_API_KEY", "test-key")
    monkeypatch.setattr(screen, "take_screenshot", AsyncMock(return_value="data:image/jpeg;base64,fake"))
    monkeypatch.setattr(
        screen,
        "get_active_windows",
        AsyncMock(return_value=[{"app": "Chrome", "title": "Settings - Google Chrome", "frontmost": True}]),
    )
    monkeypatch.setattr(
        "screen_pilot.scan_screen_elements",
        AsyncMock(return_value=[{"text": "Cookies and other site data", "x": 300, "y": 400}]),
    )

    t0 = asyncio.get_event_loop().time()
    result = await screen.describe_screen(HangingBrain(), "What is on my screen?")
    elapsed = asyncio.get_event_loop().time() - t0

    # Vision timeout budget is 4.0s; entire call should return fallback in ~4.5s max
    assert elapsed < 5.0
    assert "Chrome" in result or "Settings" in result or "Cookies" in result


# =====================================================================
# Phase 4: File Deletion Action & Disambiguation vs Calendar
# =====================================================================

def test_delete_file_fast_intent():
    hit1 = fixo_actions.fast_intent("delete dashboard.html")
    assert hit1 is not None
    assert hit1["action"] == "delete_file"

    hit2 = fixo_actions.fast_intent("delete dashboard.hdm and file")
    assert hit2 is not None
    assert hit2["action"] == "delete_file"

    hit3 = fixo_actions.fast_intent("remove test.py")
    assert hit3 is not None
    assert hit3["action"] == "delete_file"

    # Calendar deletions must NOT be captured as delete_file
    hit_cal = fixo_actions.fast_intent("delete that scheduled meeting")
    assert hit_cal is not None
    assert hit_cal["action"] == "delete_event"

    hit_cal2 = fixo_actions.fast_intent("cancel the 3pm appointment")
    assert hit_cal2 is not None
    assert hit_cal2["action"] == "delete_event"


@pytest.mark.asyncio
async def test_native_delete_file_execution(tmp_path, monkeypatch):
    desktop = tmp_path / "Desktop"
    desktop.mkdir(exist_ok=True)
    test_file = desktop / "dashboard.html"
    test_file.write_text("<h1>Dashboard</h1>")
    assert test_file.exists()

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(Path, "cwd", lambda: tmp_path)

    ctx = fixo_actions.Context(user_text="delete dashboard.html")
    res = await fixo_actions.run({"action": "delete_file", "target": "dashboard.html"}, ctx)
    assert not test_file.exists()
    assert "deleted dashboard.html" in res.text

    # Verify that directories are safely refused from deletion
    subfolder = desktop / "my_folder"
    subfolder.mkdir(exist_ok=True)
    res_dir = await fixo_actions.run({"action": "delete_file", "target": "my_folder"}, ctx)
    assert subfolder.exists()
    assert "only delete files" in res_dir.text


# =====================================================================
# Phase 5: WhatsApp Intent Collisions & Order of Evaluation
# =====================================================================

def test_whatsapp_exit_and_cursor_not_hijacked():
    # 1. "exit whatsapp" / "close whatsapp" -> close_app
    hit_close = fixo_actions.fast_intent("exit whatsapp")
    assert hit_close is not None
    assert hit_close["action"] == "close_app"
    assert hit_close["target"] == "whatsapp"

    hit_quit = fixo_actions.fast_intent("close whatsapp")
    assert hit_quit is not None
    assert hit_quit["action"] == "close_app"
    assert hit_quit["target"] == "whatsapp"

    # 2. "move cursor to whatsapp" -> screen_point
    hit_point = fixo_actions.fast_intent("move cursor to whatsapp")
    assert hit_point is not None
    assert hit_point["action"] == "screen_point"
    assert hit_point["target"] == "whatsapp"

    # 3. "open whatsapp and search for Abrar" -> whatsapp search
    hit_wa = fixo_actions.fast_intent("open whatsapp and search for Abrar")
    assert hit_wa is not None
    assert hit_wa["action"] == "whatsapp"
    assert hit_wa["target"] == "Abrar"


# =====================================================================
# Phase 6: RAM Threshold Relaxation for Local Brain
# =====================================================================

def test_ram_threshold_allows_3_2_gb(monkeypatch):
    assert LOCAL_MIN_AVAILABLE_GB == 2.2
    assert settings.local_min_available_gb == 2.2

    brain = HybridBrain()
    # Simulate a 16GB Mac with 3.0 GB free (which was rejected by the old 3.5 GB threshold)
    monkeypatch.setattr(brain, "_available_gb", lambda: 3.0)
    monkeypatch.setattr(brain, "local_installed", AsyncMock(return_value=True))
    monkeypatch.setattr(brain, "local_resident", AsyncMock(return_value=False))

    ok, reason = asyncio.run(brain.local_usable())
    assert ok is True
    assert reason == "load"


# =====================================================================
# Phase 7: Local Model Chitchat Guard & Hallucinated GEV Tag Stripping
# =====================================================================

@pytest.mark.asyncio
async def test_local_model_chitchat_suppresses_panel_tag():
    from app.core.turn_runner import TurnRunner, TurnIO

    class LocalMockBrain:
        mode = "local"

        async def stream_chat(self, messages, on_token=None, on_speculative_action=None, on_sentence_chunk=None):
            sys_msg = messages[0]["content"]
            # Verify tool catalogue is NOT injected for greeting
            assert "SET_PANEL_OPEN" not in sys_msg
            assert "FLY_TO" not in sys_msg
            # Simulate a local model hallucinating a GEV action tag on a greeting
            chunk = "Hello sir, how may I assist you today? [ACTION:SET_PANEL_OPEN] [ACTION:FLY_TO:London]"
            if on_sentence_chunk:
                on_sentence_chunk(chunk)
            return chunk

    scheduled = []
    spoken = []
    gev_dispatched = []

    io = TurnIO(
        speak=AsyncMock(side_effect=spoken.append),
        send_chat=AsyncMock(),
        send_card=AsyncMock(),
        set_status=AsyncMock(),
        set_glow=AsyncMock(),
        schedule_sentence=lambda s: scheduled.append(s),
        play_sentences=AsyncMock(),
        cancel_sentences=AsyncMock(),
        dispatch_gev=AsyncMock(return_value=(True, "OK")),
        run_gev_tags=AsyncMock(side_effect=lambda txt: gev_dispatched.append(txt) or []),
    )

    runner = TurnRunner()
    res = await runner.run(
        raw_utterance="Hello, hello",
        user_text="Hello, hello",
        history=[],
        brain=LocalMockBrain(),
        io=io,
        t0=0.0,
    )

    # Verify GEV tags were stripped before reaching run_gev_tags
    assert len(gev_dispatched) == 1
    dispatched_text = gev_dispatched[0]
    assert "SET_PANEL_OPEN" not in dispatched_text
    assert "FLY_TO" not in dispatched_text

    # Also verify that local tier strips GEV tags but preserves non-GEV capability tags
    from gev_bridge import strip_gev_tags
    mixed = "Understood. [ACTION:SET_PANEL_OPEN] true [ACTION:OPEN_APP] Notes"
    cleaned_mixed = strip_gev_tags(mixed)
    assert "SET_PANEL_OPEN" not in cleaned_mixed
    assert "[ACTION:OPEN_APP] Notes" in cleaned_mixed

    # Verify cloud tier chitchat / help query still includes capability catalogue
    class CloudMockBrain:
        mode = "cloud"
        async def stream_chat(self, messages, **kwargs):
            sys_msg = messages[0]["content"]
            assert "CAPABILITIES" in sys_msg
            assert "[ACTION:CHECK_CALENDAR]" in sys_msg
            return "At your service, sir."

    res_cloud = await runner.run(
        raw_utterance="what can you do",
        user_text="what can you do",
        history=[],
        brain=CloudMockBrain(),
        io=io,
        t0=0.0,
    )
    assert res_cloud.outcome == "answered"


# =====================================================================
# Phase 8: STT Phonetic Repair Rules & Flight Parsing
# =====================================================================

def test_stt_phonetic_rules_mukashup_and_harshad():
    # 1. "Mukashup" -> "Look up"
    assert "Look up" in apply_domain_phonetics("Mukashup flights to London")
    assert "Look up" in apply_domain_phonetics("muka shop the documentation")

    # 2. "bookie preference" -> "cookie preference"
    assert "cookie preference" in apply_domain_phonetics("Move cursor to bookie preference option")

    # 3. "Harshad" -> "cursor"
    assert "move cursor" in apply_domain_phonetics("move harshad to settings")
    assert "cursor" in apply_domain_phonetics("point harshad at login")

    # 4. "shut the book down" -> "close the browser"
    assert "close the browser" in apply_domain_phonetics("please shut the book down")

    # 5. "dashboard.hdm" -> "dashboard.html"
    assert "dashboard.html" in apply_domain_phonetics("delete dashboard.hdm and file")


def test_flight_parsing_rejects_mukashup_as_city():
    from actions import _flight_endpoints

    # "Mukashup, the flights" or "Look up flights" should NOT parse Mukashup as a city
    orig, dest = _flight_endpoints("Mukashup, the flights")
    assert orig == "" and dest == ""

    orig2, dest2 = _flight_endpoints("Look up the flights")
    assert orig2 == "" and dest2 == ""

    # Valid city pair must parse correctly
    orig_valid, dest_valid = _flight_endpoints("flights from Mumbai to London")
    assert orig_valid.lower() == "mumbai"
    assert dest_valid.lower() == "london"
