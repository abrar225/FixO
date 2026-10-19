"""
FixO Screen & Cursor Co-Pilot — OS-level vision, OCR coordinate mapping, and cursor control.

Provides three layers of screen understanding so FixO can guide the user or operate
any macOS application (AWS Console, deployment dashboards, IDEs, browsers) even when
the active LLM has no multimodal vision capability:
1. Native macOS Vision.framework OCR (`helpers/fixo_screen_helper ocr`) -> exact (x, y) coordinates
2. Active window & Accessibility tree inspection
3. Cloud LLM reasoning over the coordinate map to move the cursor, point out where to click,
   or click/type on the user's behalf with strict payment/destructive action safety gates.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from pathlib import Path
from typing import Optional

from applescript import run_applescript

log = logging.getLogger("fixo.screen_pilot")

HELPER_BIN = Path(__file__).parent / "helpers" / "fixo_screen_helper"

_SENSITIVE_Step_RE = re.compile(
    r"\b(?:place\s+order|confirm\s+purchase|confirm\s+order|pay\s+now|"
    r"complete\s+purchase|complete\s+order|buy\s+now|delete\s+account|"
    r"terminate\s+instance|erase\s+disk|format\s+drive|drop\s+database)\b",
    re.IGNORECASE,
)

_PASSWORD_FIELD_RE = re.compile(
    r"\b(?:password|passcode|passphrase|cvv|cvc|pin\s+code|secret\s+key|private\s+key)\b",
    re.IGNORECASE,
)

_STOP_PREFIXES = re.compile(
    r"^(?:(?:i\s+(?:want|wanted|would\s+like)\s+(?:you\s+)?(?:to\s+)?|please\s+|can\s+you\s+|could\s+you\s+|would\s+you\s+)?(?:please\s+)?|"
    r"(?:please\s+)?)"
    r"(?:point\s+(?:my\s+)?(?:cursor\s+)?(?:to|at)\s+(?:the\s+)?|"
    r"move\s*[,]?\s*(?:my\s+)?(?:cursor|mouse(?:\s+pointer)?)\s+(?:to|on|over|at)\s+(?:the\s+)?|"
    r"(?:my\s+)?(?:cursor|mouse(?:\s+pointer)?)\s+(?:to|on|over|at)\s+(?:the\s+)?|"
    r"(?:hover(?:\s+over|\s+on)?|place|put|aim|focus(?:\s+on)?)\s+(?:my\s+)?(?:cursor|mouse(?:\s+pointer)?)?\s*(?:to|on|over|at)?\s*(?:the\s+)?|"
    r"point\s+(?:to|at)\s+(?:the\s+)?|"
    r"click\s+(?:on\s+)?(?:the\s+)?|"
    r"where\s+(?:is|should\s+i\s+click)\s+(?:on\s+)?(?:the\s+|to\s+)?|"
    r"show\s+me\s+where\s+to\s+click\s+(?:for|to|on)?\s*(?:the\s+)?)",
    re.IGNORECASE,
)

_STOP_SUFFIXES = re.compile(
    r"(?:\s+(?:button|link|tab|icon|menu|field|box|option|item))?(?:\s+on\s+(?:my\s+|the\s+)?screen)?\s*$",
    re.IGNORECASE,
)

_last_beacon: Optional[dict] = None


def _record_beacon(x: int, y: int, label: str) -> None:
    global _last_beacon
    _last_beacon = {
        "x": int(x),
        "y": int(y),
        "label": str(label or "")[:60],
        "ts": time.time(),
    }


def get_last_beacon(max_age_s: float = 8.0) -> Optional[dict]:
    """Return the most recent screen coordinate FixO pointed to or clicked, if fresh."""
    if not _last_beacon:
        return None
    if (time.time() - float(_last_beacon.get("ts", 0))) > max_age_s:
        return None
    return dict(_last_beacon)


def clean_target_label(raw: str) -> str:
    """Strip conversational wrappers around a target button name."""
    cleaned = " ".join((raw or "").split()).strip(" .!?\"'")
    cleaned = _STOP_PREFIXES.sub("", cleaned).strip(" .!?\"'")
    cleaned = _STOP_SUFFIXES.sub("", cleaned).strip(" .!?\"'")
    # Strip any residual leading artifacts such as 'cursor to the ...' or 'ursor to the ...'
    cleaned = re.sub(
        r"^(?:(?:my\s+)?cursor\s+to\s+(?:the\s+)?|ursor\s+to\s+(?:the\s+)?|to\s+move\s+my\s+cursor\s+to\s+(?:the\s+)?)",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip(" .!?\"'")
    return cleaned or (raw or "").strip()


def filter_screen_elements(
    elements: list[dict],
    user_prompt: str = "",
    context_text: str = "",
    screen_width: int = 1920,
    screen_height: int = 1080,
) -> list[dict]:
    """Strip OCR elements that belong to FixO's own subtitle HUD, companion window, or mirror user prompt."""
    if not elements:
        return []

    prompt_raw = f"{user_prompt or ''} {context_text or ''}".strip().lower()
    prompt_tokens = {tok for tok in re.findall(r"[a-z0-9]+", prompt_raw) if len(tok) > 1}

    hud_canned = (
        "listening", "fixo", "i have moved your cursor", "near the bottom-right",
        "near the top", "near the centre", "on your screen right now",
        "my brain is not reachable", "say yes to confirm",
        "fixo • ready", "fixo ready",
    )
    hud_buttons = {"guide", "explain", "errors", "talk", "🧭 guide", "👁️ explain", "🛠️ errors", "🎤 talk"}

    # Dynamic screen resolution boundaries (handles 1440x900, Retina, multi-monitor)
    valid_xs = [int(el.get("x", 0)) + int(el.get("w", 0)) for el in elements if int(el.get("x", 0)) >= 0]
    valid_ys = [int(el.get("y", 0)) + int(el.get("h", 0)) for el in elements if int(el.get("y", 0)) >= 0]
    eff_w = max(valid_xs) if valid_xs and max(valid_xs) >= 1000 else screen_width
    eff_h = max(valid_ys) if valid_ys and max(valid_ys) >= 600 else screen_height

    filtered = []
    for el in elements:
        text = str(el.get("text") or "").strip()
        if not text:
            continue
        text_lower = text.lower()
        x = int(el.get("x", 0))
        y = int(el.get("y", 0))

        # 1. Skip elements matching FixO companion HUD canned strings or companion buttons
        if any(hp in text_lower for hp in hud_canned) or text_lower in hud_buttons:
            continue

        el_tokens = {tok for tok in re.findall(r"[a-z0-9]+", text_lower) if len(tok) > 1}

        # 2. Skip elements that mirror the user's conversational command (e.g. contains "cursor", "move my", "point my")
        has_command_echo = bool(re.search(r"\b(?:cursor|point\s+my|move\s+my|where\s+should\s+i\s+click|show\s+me\s+where)\b", text_lower))
        if has_command_echo:
            continue

        # 3. Bottom-right quadrant HUD exclusion:
        # Negative x or y indicates an external display placed left/above; never bottom-right
        is_bottom_right = (
            (x > 0 and y > 0)
            and (x > eff_w * 0.75 or x > screen_width * 0.75 or x > 1300)
            and (y > eff_h * 0.75 or y > screen_height * 0.75 or y > 750)
        )
        if is_bottom_right:
            if (prompt_tokens and len(el_tokens & prompt_tokens) >= 2) or len(text.split()) >= 4 or "tab." in text_lower or "option." in text_lower:
                continue

        # 4. If a long subtitle string (>= 4 words) matches >= 75% of prompt tokens
        if len(prompt_tokens) >= 4 and len(el_tokens) >= 4:
            overlap = len(el_tokens & prompt_tokens)
            if overlap / max(len(el_tokens), 1) >= 0.75:
                continue

        filtered.append(el)

    return filtered


async def scan_screen_elements(image_path: Optional[str] = None) -> list[dict]:
    """Extract visible text elements and their (x, y, w, h) coordinates on the main screen."""
    if HELPER_BIN.exists():
        cmd = [str(HELPER_BIN), "ocr"]
        if image_path:
            cmd.append(str(image_path))
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=6.0)
            if proc.returncode == 0 and stdout and stdout.strip():
                try:
                    data = json.loads(stdout.decode("utf-8", errors="ignore"))
                    if isinstance(data, list) and data:
                        return [
                            {
                                "text": str(item.get("text") or "").strip(),
                                "x": int(item.get("x", 0)),
                                "y": int(item.get("y", 0)),
                                "w": int(item.get("w", 0)),
                                "h": int(item.get("h", 0)),
                            }
                            for item in data
                            if isinstance(item, dict) and str(item.get("text") or "").strip()
                        ]
                except Exception as json_err:
                    log.debug("fixo_screen_helper output was not valid JSON: %s", json_err)
        except Exception as exc:
            log.debug("fixo_screen_helper ocr skipped: %s", exc)

    # Accessibility fallback via System Events if native OCR binary unavailable
    script = """
    tell application "System Events"
        set frontProc to first application process whose frontmost is true
        set outList to ""
        try
            set btns to every button of front window of frontProc
            repeat with b in btns
                try
                    set bName to name of b
                    set bPos to position of b
                    set bSize to size of b
                    if bName is not missing value and bName is not "" then
                        set cx to (item 1 of bPos) + ((item 1 of bSize) / 2)
                        set cy to (item 2 of bPos) + ((item 2 of bSize) / 2)
                        set outList to outList & bName & "|||" & (cx as integer) & "|||" & (cy as integer) & linefeed
                    end if
                end try
            end repeat
        end try
        return outList
    end tell
    """
    ok, stdout_str, _ = await run_applescript(script, timeout=4.0, bridge_name="screen_pilot", quiet=True)
    fallback: list[dict] = []
    if ok and stdout_str:
        for line in stdout_str.splitlines():
            parts = line.strip().split("|||")
            if len(parts) >= 3:
                try:
                    fallback.append({
                        "text": parts[0].strip(),
                        "x": int(float(parts[1])),
                        "y": int(float(parts[2])),
                        "w": 80,
                        "h": 24,
                    })
                except ValueError:
                    continue
    return fallback


async def move_cursor_to(x: int, y: int, label: str = "") -> bool:
    """Physically glide the macOS cursor to screen coordinates (x, y)."""
    _record_beacon(x, y, label)
    if HELPER_BIN.exists():
        try:
            proc = await asyncio.create_subprocess_exec(
                str(HELPER_BIN), "move", str(int(x)), str(int(y)),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            await asyncio.wait_for(proc.communicate(), timeout=3.0)
            if proc.returncode == 0:
                return True
        except Exception as exc:
            log.warning("fixo_screen_helper move failed: %s", exc)
    return False


async def perform_screen_click(x: int, y: int, label: str = "") -> bool:
    """Physically move the macOS cursor to (x, y) and perform a left click."""
    _record_beacon(x, y, label)
    if HELPER_BIN.exists():
        try:
            proc = await asyncio.create_subprocess_exec(
                str(HELPER_BIN), "click", str(int(x)), str(int(y)),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            await asyncio.wait_for(proc.communicate(), timeout=3.5)
            if proc.returncode == 0:
                return True
        except Exception as exc:
            log.warning("fixo_screen_helper click failed: %s", exc)

    # AppleScript click fallback
    script = f'tell application "System Events" to click at {{{int(x)}, {int(y)}}}'
    ok, _, _ = await run_applescript(script, timeout=3.0, bridge_name="screen_pilot", quiet=True)
    return ok


def match_element_deterministically(query: str, elements: list[dict]) -> Optional[dict]:
    """Find the best matching screen element by exact, substring, or token overlap."""
    needle = clean_target_label(query).lower()
    if not needle or not elements:
        return None

    # 1. Exact case-insensitive match
    for el in elements:
        if el.get("text", "").strip().lower() == needle:
            return el

    # 2. Substring match (prefer shorter UI button labels over long paragraphs)
    substring_hits: list[tuple[int, dict]] = []
    for el in elements:
        txt = el.get("text", "").strip()
        low = txt.lower()
        if needle in low or (len(low) >= 3 and low in needle):
            substring_hits.append((len(txt), el))
    if substring_hits:
        substring_hits.sort(key=lambda pair: pair[0])
        return substring_hits[0][1]

    # 3. Token overlap match
    needle_tokens = {tok for tok in re.findall(r"[a-z0-9]+", needle) if len(tok) > 1}
    if not needle_tokens:
        return None
    best_score = 0.0
    best_el: Optional[dict] = None
    for el in elements:
        txt = el.get("text", "").strip()
        el_tokens = set(re.findall(r"[a-z0-9]+", txt.lower()))
        if not el_tokens:
            continue
        overlap = len(needle_tokens & el_tokens)
        if overlap == 0:
            continue
        score = overlap / max(len(needle_tokens), 1) - (len(txt) * 0.002)
        if score > best_score:
            best_score = score
            best_el = el

    return best_el if best_score >= 0.45 else None


async def resolve_element_with_brain(
    goal_or_target: str,
    elements: list[dict],
    brain,
    context_text: str = "",
) -> tuple[Optional[dict], str]:
    """
    Use the brain to choose the right on-screen element and explain the next step.
    Works with ANY model (even without vision) because elements carry OCR text + (x, y).
    """
    if not elements:
        return None, ""

    # Tier 0.5: Fast Jev System One / Laya-MLX resolution (<500ms)
    try:
        from decision_router import decision_router

        matched, prob, engine = await decision_router.resolve_ui_target(
            goal=goal_or_target,
            candidates=elements,
            context=context_text,
        )
        if matched is not None and prob >= 0.70:
            log.info("⚡ Screen pilot resolved '%s' via %s (p=%.2f) in <500ms", matched.get("text"), engine, prob)
            guidance = f"I've moved your cursor to '{matched['text']}', sir."
            return matched, guidance
    except Exception as exc:
        log.debug("decision_router screen element resolution error: %s", exc)

    if brain is None or not hasattr(brain, "generate"):
        return None, ""

    capped = elements[:80]
    catalogue = "\n".join(
        f'{idx}: "{el["text"]}" @ ({el["x"]}, {el["y"]})'
        for idx, el in enumerate(capped)
    )
    extra = f"\nRecent context: {context_text[:400]}" if context_text else ""
    prompt = (
        f'User request: "{goal_or_target}"{extra}\n\n'
        f"Visible screen elements (index: label @ (x, y)):\n{catalogue}"
    )
    system = (
        "You are FixO, a British butler and macOS screen co-pilot. "
        "Pick the single best screen element index for the user's request and write a "
        "1-sentence guidance reply addressing the user as sir. "
        'Reply ONLY with valid JSON: {"index": <int or null>, "guidance": "<1 concise sentence>"}'
    )
    try:
        resp = await brain.generate(
            [{"role": "user", "content": prompt}],
            system=system,
            max_tokens=120,
            timeout=6.0,
        )
        raw = (resp.choices[0].message.content or "").strip()
        if not raw:
            return None, ""
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE).strip()
        m = re.search(r"\{.*?\}", raw, flags=re.DOTALL)
        if not m and not raw.startswith("{"):
            return None, ""
        try:
            parsed = json.loads(m.group(0) if m else raw)
        except Exception:
            return None, ""
        idx = parsed.get("index")
        guidance = str(parsed.get("guidance") or "").strip()
        if isinstance(idx, int) and 0 <= idx < len(capped):
            return capped[idx], guidance
        return None, guidance
    except Exception as exc:
        log.debug("Screen element brain resolution skipped: %s", exc)
        return None, ""


def _quadrant_phrase(x: int, y: int) -> str:
    """Human-friendly screen region description."""
    horiz = "left" if x < 480 else ("right" if x > 960 else "centre")
    vert = "top" if y < 300 else ("bottom" if y > 650 else "middle")
    if horiz == "centre" and vert == "middle":
        return "in the centre of the screen"
    return f"near the {vert}-{horiz} of the screen"


async def point_cursor_to(target: str, brain=None, context_text: str = "") -> str:
    """Locate `target` on the screen and move the user's cursor directly to it."""
    raw_elements = await scan_screen_elements()
    elements = filter_screen_elements(raw_elements, user_prompt=target, context_text=context_text)
    if not elements:
        return "I cannot read any elements on your screen right now, sir."

    matched = match_element_deterministically(target, elements)
    guidance = ""
    if matched is None:
        matched, guidance = await resolve_element_with_brain(target, elements, brain, context_text=context_text)

    if matched is None:
        label = clean_target_label(target)
        return f"I cannot see '{label}' on your screen right now, sir."

    x, y, label = matched["x"], matched["y"], matched["text"]
    await move_cursor_to(x, y, label=label)
    if guidance:
        return guidance
    where = _quadrant_phrase(x, y)
    return f"I have moved your cursor to '{label}' {where}, sir."


async def guide_on_screen(user_goal: str, brain=None, context_text: str = "") -> str:
    """
    Read the current screen, find the exact button/control the user needs for their task,
    move the cursor to it, and explain what to do next.
    """
    raw_elements = await scan_screen_elements()
    elements = filter_screen_elements(raw_elements, user_prompt=user_goal, context_text=context_text)
    if not elements:
        from screen import describe_screen

        if brain is not None:
            return await describe_screen(brain, user_goal)
        return "I cannot see any interactive labels on your screen right now, sir."

    matched, guidance = await resolve_element_with_brain(
        user_goal or "What should I click next on this screen?",
        elements,
        brain,
        context_text=context_text,
    )
    if matched is None:
        matched = match_element_deterministically(user_goal, elements)

    if matched is not None:
        x, y, label = matched["x"], matched["y"], matched["text"]
        await move_cursor_to(x, y, label=label)
        if guidance:
            return guidance
        where = _quadrant_phrase(x, y)
        return f"I've moved your cursor to '{label}' {where}, sir — click there to continue."

    if guidance:
        return guidance

    preview = ", ".join(el["text"] for el in elements[:6])
    return f"On your screen I can see {preview}, sir. Tell me which one you would like me to click."


async def click_on_screen(
    target: str,
    brain=None,
    context_text: str = "",
    confirmed: bool = False,
) -> tuple[str, bool, str]:
    """
    Locate `target` on screen and click it.
    Returns (spoken_text, needs_confirmation, resolved_label).
    """
    cleaned = clean_target_label(target)
    from decision_router import decision_router

    is_sens, _ = await decision_router.evaluate_action_safety("screen_click", cleaned)
    if not confirmed and (is_sens or _SENSITIVE_Step_RE.search(cleaned)):
        raw_elements = await scan_screen_elements()
        elements = filter_screen_elements(raw_elements, user_prompt=cleaned, context_text=context_text)
        matched = match_element_deterministically(cleaned, elements)
        if matched is None:
            matched, _ = await resolve_element_with_brain(cleaned, elements, brain, context_text=context_text)
        if matched:
            await move_cursor_to(matched["x"], matched["y"], label=matched["text"])
        return (
            f"I have positioned your cursor over '{cleaned}', sir, but I will not click a "
            "purchase or destructive action without your direct confirmation. Say yes to confirm.",
            True,
            cleaned,
        )

    raw_elements = await scan_screen_elements()
    elements = filter_screen_elements(raw_elements, user_prompt=cleaned, context_text=context_text)
    if not elements:
        return f"I cannot see '{cleaned}' on your screen right now, sir.", False, cleaned

    matched = match_element_deterministically(cleaned, elements)
    if matched is None:
        matched, _ = await resolve_element_with_brain(cleaned, elements, brain, context_text=context_text)

    if matched is None:
        return f"I cannot see '{cleaned}' on your screen right now, sir.", False, cleaned

    label = matched["text"]
    is_label_sens, _ = await decision_router.evaluate_action_safety("screen_click", label)
    if not confirmed and (is_label_sens or _SENSITIVE_Step_RE.search(label)):
        await move_cursor_to(matched["x"], matched["y"], label=label)
        return (
            f"I have positioned your cursor over '{label}', sir, but I will not click a "
            "purchase or destructive action without your direct confirmation. Say yes to confirm.",
            True,
            label,
        )

    ok = await perform_screen_click(matched["x"], matched["y"], label=label)
    if not ok:
        return f"I found '{label}' on your screen, sir, but macOS blocked the click.", False, label
    return f"Clicked '{label}' on your screen, sir.", False, label


async def type_on_screen(field_hint: str, value: str, brain=None) -> str:
    """Click `field_hint` on screen (if given) and type `value` via System Events."""
    if _PASSWORD_FIELD_RE.search(field_hint or "") or _PASSWORD_FIELD_RE.search(value or ""):
        return "I will not fill passwords or security credentials automatically, sir."

    text_to_type = (value or "").strip()
    if not text_to_type:
        return "What would you like me to type, sir?"

    if field_hint and field_hint.strip():
        raw_elements = await scan_screen_elements()
        elements = filter_screen_elements(raw_elements, user_prompt=field_hint)
        matched = match_element_deterministically(field_hint, elements)
        if matched is None:
            matched, _ = await resolve_element_with_brain(field_hint, elements, brain)
        if matched is not None:
            await perform_screen_click(matched["x"], matched["y"], label=matched["text"])
            await asyncio.sleep(0.12)

    escaped = text_to_type.replace("\\", "\\\\").replace('"', '\\"')
    script = f'tell application "System Events" to keystroke "{escaped}"'
    ok, _, _ = await run_applescript(script, timeout=4.0, bridge_name="screen_pilot", quiet=True)
    if not ok:
        return "I could not type into the active window, sir."
    if field_hint and field_hint.strip():
        return f"Typed '{text_to_type}' into {clean_target_label(field_hint)}, sir."
    return f"Typed '{text_to_type}', sir."
