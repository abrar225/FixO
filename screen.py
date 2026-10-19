"""
JARVIS Screen Awareness — see what's on the user's screen.

Two capabilities:
1. Window/app list via AppleScript (fast, text-based)
2. Screenshot via screencapture → Claude vision API (sees everything)
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import tempfile
import time
from pathlib import Path

from applescript import run_applescript

log = logging.getLogger("jarvis.screen")


async def get_active_windows() -> list[dict]:
    """Get list of currently open visible windows with app names and titles."""
    script = """
tell application "System Events"
    set windowList to ""
    set procs to every process whose visible is true
    repeat with p in procs
        try
            set pName to name of p
            set isFront to frontmost of p
            set pWins to every window of p
            if (count of pWins) > 0 then
                repeat with w in pWins
                    try
                        set wTitle to name of w
                        if wTitle is not "" then
                            set windowList to windowList & pName & "|||" & wTitle & "|||" & (isFront as string) & linefeed
                        end if
                    end try
                end repeat
            end if
        end try
    end repeat
end tell
return windowList
"""
    ok, stdout, stderr = await run_applescript(script, timeout=5.0, bridge_name="system")
    if not ok or not stdout:
        return []

    windows = []
    for line in stdout.strip().split("\n"):
        parts = line.strip().split("|||")
        if len(parts) >= 3:
            windows.append({
                "app": parts[0].strip(),
                "title": parts[1].strip(),
                "frontmost": parts[2].strip().lower() == "true",
            })
    return windows


async def get_running_apps() -> list[str]:
    """Get list of running application names (visible only)."""
    script = """
tell application "System Events"
    set appNames to name of every application process whose visible is true
    set output to ""
    repeat with a in appNames
        set output to output & a & linefeed
    end repeat
    return output
end tell
"""
    ok, stdout, _ = await run_applescript(script, timeout=5.0, bridge_name="system")
    if ok and stdout:
        return [a.strip() for a in stdout.strip().split("\n") if a.strip()]
    return []


async def take_screenshot(display_only: bool = True) -> str | None:
    """Take a screenshot and return base64-encoded image (JPEG-compressed for fast vision).

    Args:
        display_only: If True, capture main display only. If False, all displays.

    Returns:
        Base64-encoded image string, or None on failure.
    """
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        tmp_path = f.name
    jpg_path = tmp_path[:-4] + ".jpg"

    try:
        cmd = ["screencapture", "-x"]  # -x = no sound
        if display_only:
            cmd.append("-m")  # main display only
        cmd.append(tmp_path)

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        await asyncio.wait_for(proc.communicate(), timeout=10)

        if proc.returncode != 0 or not Path(tmp_path).exists():
            log.warning("Screenshot capture failed")
            return None

        # Downscale & JPEG-compress via macOS sips (~1.2MB PNG -> ~90KB JPEG) so
        # cloud/OmniRoute vision calls complete in ~1.5s instead of timing out.
        try:
            sips = await asyncio.create_subprocess_exec(
                "sips", "-Z", "1280", "-s", "format", "jpeg",
                "-s", "formatOptions", "72", tmp_path, "--out", jpg_path,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await asyncio.wait_for(sips.communicate(), timeout=5)
        except Exception:
            pass

        chosen = Path(jpg_path) if Path(jpg_path).exists() else Path(tmp_path)
        data = chosen.read_bytes()
        log.info(f"Screenshot captured: {len(data)} bytes ({chosen.suffix})")
        return base64.b64encode(data).decode()

    except asyncio.TimeoutError:
        log.warning("Screenshot timed out")
        return None
    except Exception as e:
        log.warning(f"Screenshot error: {e}")
        return None
    finally:
        for p in (tmp_path, jpg_path):
            try:
                Path(p).unlink(missing_ok=True)
            except Exception:
                pass


async def save_screenshot_to_desktop(filename: str = "") -> dict:
    """Take a screenshot and save it directly to the Desktop."""
    desktop = Path.home() / "Desktop"
    if not filename:
        filename = f"JARVIS_Screenshot_{int(time.time())}.png"
    if not filename.endswith(".png"):
        filename += ".png"
    out_path = desktop / filename

    try:
        proc = await asyncio.create_subprocess_exec(
            "screencapture", "-x", "-m", str(out_path),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        await asyncio.wait_for(proc.communicate(), timeout=8)
        if proc.returncode == 0 and out_path.exists():
            return {"success": True, "path": str(out_path), "confirmation": f"Saved screenshot to your Desktop as {filename}, sir."}
    except Exception as e:
        log.warning(f"save_screenshot_to_desktop error: {e}")

    return {"success": False, "path": None, "confirmation": "Could not capture screenshot, sir."}


VISION_BUDGET_S = 4.0


async def _vision_attempt(brain, prompt_text: str, screenshot_b64: str, mime: str) -> str:
    system = (
        "You are FixO — a British butler and macOS assistant. "
        "Analyze this screenshot and directly answer the user's request in 1-2 concise, spoken sentences. "
        "Address the user as sir. Never output thinking or markdown."
    )
    response = await brain.generate(
        system=system,
        max_tokens=200,
        has_images=True,
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": prompt_text,
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{mime};base64,{screenshot_b64}"
                    },
                },
            ],
        }],
    )
    return response.choices[0].message.content


async def _fast_screen_fallback(user_goal: str, brain=None, cloud_down: bool = False) -> str:
    """Fail-fast fallback: gather active windows & native OCR coordinate maps in <500ms."""
    from screen_pilot import scan_screen_elements

    windows: list[dict] = []
    ocr_elements: list[dict] = []
    try:
        windows_task = asyncio.create_task(get_active_windows())
        ocr_task = asyncio.create_task(scan_screen_elements())
        done, pending = await asyncio.wait([windows_task, ocr_task], timeout=0.45)
        for p in pending:
            p.cancel()
        if windows_task in done and not windows_task.cancelled() and windows_task.exception() is None:
            windows = windows_task.result() or []
        if ocr_task in done and not ocr_task.cancelled() and ocr_task.exception() is None:
            ocr_elements = ocr_task.result() or []
    except Exception as exc:
        log.debug("Fast fallback gather error: %s", exc)

    active = next((w for w in windows if w.get("frontmost")), None)
    active_summary = f"focused on {active['app']}: {active['title']}" if active else ""

    interactive_labels = [el["text"] for el in ocr_elements if len(el.get("text", "")) > 2][:5]
    label_summary = f"with visible options {', '.join(repr(l) for l in interactive_labels)}" if interactive_labels else ""

    lead = "From your active windows and screen labels, sir: "
    if active_summary and label_summary:
        return f"{lead}You are currently {active_summary}, {label_summary}."
    elif active_summary:
        return f"{lead}You are currently {active_summary}."
    elif label_summary:
        return f"{lead}On your display I can see {label_summary}."

    if windows:
        return f"You have {len(windows)} open windows on your display, sir."

    apps = await get_running_apps()
    if apps:
        return f"Running applications on your display: {', '.join(apps[:6])}, sir."

    return "I wasn't able to see your screen, sir. Screen recording permission may be needed."


async def describe_screen(brain, user_query: str = "") -> str:
    """Describe what's on the user's screen or answer their question about it using the Hybrid Brain."""
    use_local = os.getenv("USE_LOCAL_BRAIN", "false").lower() == "true"
    prompt_text = (user_query or "").strip() or "What's on my screen right now?"

    vision_possible = bool(os.getenv("OMNIROUTE_API_KEY", "").strip())
    cloud_down = not getattr(brain, "cloud_up", lambda: True)()

    # If cloud vision is available and not local mode, try screenshot + vision with strict budget
    if not use_local and vision_possible and not cloud_down:
        try:
            screenshot_b64 = await asyncio.wait_for(take_screenshot(), timeout=1.5)
            if screenshot_b64:
                mime = "image/jpeg" if screenshot_b64.startswith("/9j/") else "image/png"
                return await asyncio.wait_for(
                    _vision_attempt(brain, prompt_text, screenshot_b64, mime),
                    timeout=VISION_BUDGET_S,
                )
        except (asyncio.TimeoutError, Exception) as e:
            log.warning(
                "Vision call failed or timed out (budget %.1fs); failing fast to local OCR / windows: %s",
                VISION_BUDGET_S,
                e,
            )

    # Fail-fast fallback (<500ms) to OCR coordinate maps and active window titles
    return await _fast_screen_fallback(prompt_text, brain=brain, cloud_down=cloud_down)


def format_windows_for_context(windows: list[dict]) -> str:
    """Format window list as context string for the LLM."""
    if not windows:
        return ""
    lines = ["Currently open on your desktop:"]
    for w in windows:
        marker = " (active)" if w["frontmost"] else ""
        lines.append(f"  - {w['app']}: {w['title']}{marker}")
    return "\n".join(lines)
