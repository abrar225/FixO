"""
One Playwright browser for the voice session.

Imported on the first browser action, never at boot. Every call returns a short
sentence or the extracted text. A purchase click and a password field stop here.
"""

from __future__ import annotations

import base64
import logging
import os
import re
from typing import Optional

log = logging.getLogger("fixo.browser")

_PRICE = re.compile(r"[₹$£€]\s?[\d,]+(?:\.\d+)?")
_PURCHASE_CLICK = re.compile(
    r"\b(?:place\s+order|confirm\s+purchase|confirm\s+order|pay\s+now|"
    r"complete\s+purchase|complete\s+order)\b",
    re.IGNORECASE,
)
_SECRET = re.compile(
    r"\b(?:password|passcode|passwd|otp|one-time code|credit card|card number|cvv)\b",
    re.IGNORECASE,
)
_VAGUE = re.compile(
    r"\b(?:first result|that button|the red one|cheapest option|this one|that one|that link)\b",
    re.IGNORECASE,
)
_ELEMENTS_JS = """
(kind) => {
  const pick = kind === "buttons" ? "button, [role=button]"
    : kind === "inputs" ? "input, textarea, select"
    : kind === "headings" ? "h1, h2, h3"
    : "a[href]";
  const out = [];
  for (const el of document.querySelectorAll(pick)) {
    const text = (el.innerText || el.getAttribute("aria-label") || el.getAttribute("placeholder") || "").trim();
    if (!text) continue;
    const rect = el.getBoundingClientRect();
    if (rect.width < 2 || rect.height < 2) continue;
    out.push({
      text: text.slice(0, 120),
      href_or_action: el.href || el.getAttribute("type") || kind,
      selector: el.id ? ("#" + el.id) : pick,
    });
    if (out.length >= 64) break;
  }
  return out;
}
"""

_playwright = None
_browser = None
_page = None


def normalize_http_url(url: str) -> str:
    """An http(s) address, or empty when this process must not open it."""
    raw = (url or "").strip()
    if not raw:
        return ""
    lowered = raw.lower()
    if lowered.startswith(("file:", "data:", "javascript:")):
        return ""
    try:
        from app.core.security import CommandFirewall

        allowed, reason = CommandFirewall.evaluate_command(raw)
        if not allowed and str(reason).startswith("REQUIRES_VERBAL_CONFIRMATION"):
            return ""
    except Exception as exc:
        log.warning("Address check skipped: %s", exc)
    if "://" not in raw:
        raw = "https://" + raw.lstrip("/")
    if not raw.lower().startswith(("http://", "https://")):
        return ""
    return raw


def _purchase_is_confirmed() -> bool:
    """A purchase click runs only while a purchase confirmation is still waiting."""
    try:
        import json

        from app.core.goals import active_goal

        goal = active_goal()
        if not goal or goal.get("status") != "waiting_confirm":
            return False
        pending = json.loads(goal.get("pending_json") or "{}")
        return pending.get("action") in {"browser_click", "purchase", "execute_task"}
    except Exception as exc:
        log.warning("Purchase confirmation check skipped: %s", exc)
        return False


async def get_browser():
    """Retrieve or launch the shared Playwright browser instance with dual-engine fallback."""
    global _playwright, _browser
    if _browser is not None:
        return _browser
    from playwright.async_api import async_playwright

    headless = os.getenv("FIXO_BROWSER_HEADLESS", "true").strip().lower() not in {"0", "false", "no"}
    channel = os.getenv("FIXO_BROWSER_CHANNEL", "chromium").strip() or "chromium"
    if _playwright is None:
        _playwright = await async_playwright().start()
    kwargs = {"headless": headless}
    if channel and channel not in {"chromium", "chrome-for-testing"}:
        kwargs["channel"] = channel
    try:
        _browser = await _playwright.chromium.launch(**kwargs)
    except Exception as exc:
        err_msg = str(exc)
        if ("Executable doesn't exist" in err_msg or "playwright install" in err_msg or "Chromium" in err_msg) and kwargs.get("channel") != "chrome":
            log.info("Playwright chromium binary missing; falling back to native Chrome channel: %s", exc)
            fallback_kwargs = dict(kwargs)
            fallback_kwargs["channel"] = "chrome"
            _browser = await _playwright.chromium.launch(**fallback_kwargs)
        else:
            raise
    return _browser


async def get_page():
    """The one page for this daemon. Tests replace this with a fake page."""
    global _page
    if _page is not None:
        return _page
    browser = await get_browser()
    _page = await browser.new_page()
    return _page


async def close_browser() -> None:
    """Close the Playwright browser if this process opened one."""
    global _playwright, _browser, _page
    browser, driver = _browser, _playwright
    _page = None
    _browser = None
    _playwright = None
    try:
        if browser is not None:
            await browser.close()
    except Exception as exc:
        log.warning("Browser close failed: %s", exc)
    try:
        if driver is not None:
            await driver.stop()
    except Exception as exc:
        log.warning("Playwright stop failed: %s", exc)


def _install_message(exc: Exception) -> str:
    """The sentence for a missing Playwright install. Empty for any other failure."""
    if isinstance(exc, ImportError):
        return "The browser agent is not installed, sir."
    return ""


async def navigate(url: str) -> str:
    """Open a page and report its title."""
    if not (url or "").strip():
        return "Which page, sir?"
    target = normalize_http_url(url)
    if not target:
        return "That address is not one I will open, sir."
    try:
        page = await get_page()
        await page.goto(target, wait_until="domcontentloaded", timeout=15000)
        title = (await page.title()) or target
    except Exception as exc:
        missing = _install_message(exc)
        if missing:
            return missing
        log.warning("Navigate failed: %s", exc)
        return f"I could not open that page, sir: {exc}"
    return f"Navigated to {title}, sir."


async def _resolve_click(selector_or_text: str, context_text: str, brain) -> str:
    """Ask the cloud brain which element a vague phrase points at."""
    if not _VAGUE.search(selector_or_text or "") or brain is None or not hasattr(brain, "generate"):
        return selector_or_text
    context = (context_text or "")[:500]
    try:
        resp = await brain.generate(
            [{
                "role": "user",
                "content": (
                    "Given this page context:\n"
                    f"{context}\n\n"
                    f'The user wants to click: "{selector_or_text}"\n'
                    "Return ONLY the CSS selector or exact visible text of the element to click. Nothing else."
                ),
            }],
            system="You resolve one element on a page. Return only a selector or visible text.",
            max_tokens=40,
            timeout=6.0,
        )
        answer = (resp.choices[0].message.content or "").strip().splitlines()
        chosen = answer[0].strip().strip("`\"'") if answer else ""
    except Exception as exc:
        log.warning("Click resolution failed: %s", exc)
        chosen = ""
    return chosen or selector_or_text


async def smart_click(target: str, user_goal: str = "") -> str:
    """
    Select and click a DOM element using Jev System One / Laya-MLX.
    Inspects visible buttons and links to resolve ambiguous or descriptive targets
    (e.g. 'click the 2 PM showtime', 'select standard shipping', 'cheapest flight')
    without consuming conversational LLM tokens.
    """
    label = (target or "").strip()
    if not label:
        return "What should I click, sir?"

    from decision_router import decision_router

    # Calibrated financial safety gating
    is_sens, _ = await decision_router.evaluate_action_safety("browser_click", label)
    if (is_sens or _PURCHASE_CLICK.search(label)) and not _purchase_is_confirmed():
        return "I will not place the order without your direct confirmation, sir."

    try:
        page = await get_page()
    except Exception as exc:
        missing = _install_message(exc)
        if missing:
            return missing
        log.warning("Browser unavailable: %s", exc)
        return "The browser agent is not available, sir."

    # Inspect visible buttons, links, and inputs
    candidates: list[dict] = []
    for kind in ("buttons", "links", "inputs"):
        try:
            candidates.extend(await get_page_elements(kind))
        except Exception:
            pass

    goal = user_goal or label
    if candidates:
        matched, prob, engine = await decision_router.resolve_ui_target(
            goal=goal,
            candidates=candidates,
            context=label if user_goal else "",
        )
        if matched:
            sel = matched.get("selector")
            txt = matched.get("text") or ""
            # Verify resolved element safety
            is_el_sens, _ = await decision_router.evaluate_action_safety("browser_click", f"{txt} {sel}")
            if is_el_sens and not _purchase_is_confirmed():
                return "I will not place the order without your direct confirmation, sir."

            # Perform click on resolved element
            for click_target in (sel, txt):
                if not click_target:
                    continue
                try:
                    await page.click(click_target, timeout=1500)
                    log.info("⚡ Smart click succeeded via %s on %r (p=%.2f)", engine, click_target, prob)
                    return f"Clicked {click_target!r}, sir."
                except Exception:
                    pass
                for finder in (getattr(page, "get_by_text", None), getattr(page, "get_by_label", None)):
                    if finder is None:
                        continue
                    try:
                        loc = finder(click_target)
                        await loc.first.click(timeout=1500)
                        log.info("⚡ Smart click succeeded via %s on %r (p=%.2f)", engine, click_target, prob)
                        return f"Clicked {click_target!r}, sir."
                    except Exception:
                        continue

    # Direct label/text click fallback
    for finder in (getattr(page, "get_by_label", None), getattr(page, "get_by_text", None)):
        if finder is None:
            continue
        try:
            locator = finder(label)
            await locator.first.click(timeout=1500)
            return f"Clicked {label!r}, sir."
        except Exception:
            continue

    return f"I could not find {label!r} on the page, sir."


async def click_element(selector_or_text: str, context_text: str = "", brain=None) -> str:
    """Click by selector, then label, then visible text. A purchase click waits for yes."""
    label = (selector_or_text or "").strip()
    if not label:
        return "What should I click, sir?"

    from decision_router import decision_router

    is_sens, _ = await decision_router.evaluate_action_safety("browser_click", label)
    if (is_sens or _PURCHASE_CLICK.search(label)) and not _purchase_is_confirmed():
        return "I will not place the order without your direct confirmation, sir."

    target = await _resolve_click(label, context_text, brain)
    try:
        page = await get_page()
    except Exception as exc:
        missing = _install_message(exc)
        if missing:
            return missing
        log.warning("Browser unavailable: %s", exc)
        return "The browser agent is not available, sir."
    try:
        await page.click(target, timeout=1500)
        return f"Clicked {target!r}, sir."
    except Exception:
        pass
    for finder in (
        getattr(page, "get_by_label", None),
        getattr(page, "get_by_text", None),
    ):
        if finder is None:
            continue
        try:
            locator = finder(target)
            await locator.first.click(timeout=1500)
            return f"Clicked {target!r}, sir."
        except Exception:
            continue

    # Fall back to Jev System One / Laya-MLX smart_click when standard locators fail
    try:
        smart_res = await smart_click(label, user_goal=context_text)
        if "could not find" not in smart_res.lower():
            return smart_res
    except Exception as exc:
        log.debug("smart_click fallback error: %s", exc)

    return f"I could not find {label!r} on the page, sir."


async def fill_field(field_hint: str, value: str) -> str:
    """Type into a labelled field. Passwords and card numbers are refused."""
    hint = (field_hint or "").strip()
    typed = value or ""
    if not hint:
        return "Which field, sir?"
    if _SECRET.search(hint) or _SECRET.search(typed):
        return "This page requires a login. I will not fill credentials automatically, sir."
    try:
        page = await get_page()
    except Exception as exc:
        missing = _install_message(exc)
        if missing:
            return missing
        log.warning("Browser unavailable: %s", exc)
        return "The browser agent is not available, sir."
    for name in ("get_by_label", "get_by_placeholder", "get_by_text"):
        finder = getattr(page, name, None)
        if finder is None:
            continue
        try:
            locator = finder(hint)
            await locator.first.fill(typed)
            return f"Filled in {hint!r} with {typed!r}, sir."
        except Exception:
            continue
    return f"I could not find a field called {hint!r}, sir."


async def scroll_page(direction: str = "down", amount: int = 3) -> str:
    """Scroll the open page."""
    way = (direction or "down").strip().lower()
    if way not in {"down", "up", "top", "bottom"}:
        way = "down"
    steps = max(1, min(int(amount or 3), 20))
    try:
        page = await get_page()
        if way == "top":
            await page.evaluate("window.scrollTo(0, 0)")
        elif way == "bottom":
            await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        else:
            delta = 400 * steps * (1 if way == "down" else -1)
            await page.evaluate("(dy) => window.scrollBy(0, dy)", delta)
    except Exception as exc:
        log.warning("Scroll failed: %s", exc)
        return "I could not scroll that page, sir."
    return f"Scrolled {way}, sir."


async def get_page_elements(element_type: str = "links") -> list[dict]:
    """The visible links, buttons, inputs, or headings (up to 64)."""
    kind = (element_type or "links").strip().lower()
    if kind not in {"links", "buttons", "inputs", "headings"}:
        kind = "links"
    try:
        page = await get_page()
        if hasattr(page, "listed"):
            return list(page.listed.get(kind, []))[:64]
        raw = await page.evaluate(_ELEMENTS_JS, kind)
    except Exception as exc:
        log.warning("Element list failed: %s", exc)
        return []
    return list(raw or [])[:64]


def first_price(text: str) -> Optional[str]:
    """The first currency amount in a block of text, punctuation included."""
    match = _PRICE.search(text or "")
    return match.group(0).strip() if match else None


def parse_price(text: str) -> Optional[float]:
    """The amount as a number. Commas are grouping, not decimals."""
    raw = first_price(text) or ""
    digits = re.sub(r"[^\d.]", "", raw)
    if not digits:
        return None
    try:
        return float(digits)
    except ValueError:
        return None


async def extract_price(selector_hint: str = "") -> Optional[str]:
    """The first price visible on the page, or inside one selector."""
    try:
        page = await get_page()
        if selector_hint:
            text = await page.inner_text(selector_hint)
        else:
            text = await page.inner_text("body")
    except Exception as exc:
        log.warning("Price read failed: %s", exc)
        return None
    return first_price(text or "")


async def take_page_screenshot() -> Optional[str]:
    """A base64 JPEG of the current viewport."""
    try:
        page = await get_page()
        image = await page.screenshot(type="jpeg", quality=60)
    except Exception as exc:
        log.warning("Page screenshot failed: %s", exc)
        return None
    if isinstance(image, str):
        return image
    return base64.b64encode(image or b"").decode("ascii")


async def execute_browser_goal(goal: str, max_steps: int = 8) -> str:
    """
    Coordinate multi-step autonomous browser tasks using Jev System One / Laya-MLX
    for next-step decisions and evaluate_action_safety() for purchase pauses.
    """
    user_goal = (goal or "").strip()
    if not user_goal:
        return "What would you like me to accomplish in the browser, sir?"

    from decision_router import decision_router

    # Initial goal safety check
    is_sens, _ = await decision_router.evaluate_action_safety("execute_browser_goal", user_goal)
    if is_sens and not _purchase_is_confirmed():
        return "I will not place the order without your direct confirmation, sir."

    try:
        page = await get_page()
    except Exception as exc:
        missing = _install_message(exc)
        if missing:
            return missing
        log.warning("Browser unavailable: %s", exc)
        return "The browser agent is not available, sir."

    steps_taken: list[str] = []
    step_limit = max(1, min(max_steps, 15))

    for step_num in range(step_limit):
        try:
            page_title = (await page.title()) or "Browser Page"
        except Exception:
            page_title = "Browser Page"

        # Inspect candidate DOM elements
        elements: list[dict] = []
        for kind in ("buttons", "links", "inputs"):
            try:
                elements.extend(await get_page_elements(kind))
            except Exception:
                pass

        action_type, target_el = await decision_router.decide_browser_next_step(
            goal=user_goal,
            page_title=page_title,
            available_elements=elements,
        )

        if action_type == "confirm":
            tgt = (target_el.get("text") or target_el.get("selector") or "checkout") if target_el else "checkout"
            return f"I have paused at '{tgt}', sir. A confirmation is required to proceed with payment or checkout."

        if action_type == "done":
            if steps_taken:
                return f"Completed '{user_goal}' in {step_num} step{'s' if step_num != 1 else ''}, sir."
            return f"Completed the task: '{user_goal}', sir."

        if action_type == "click":
            click_target = (target_el.get("selector") or target_el.get("text") or user_goal) if target_el else user_goal
            is_click_sens, _ = await decision_router.evaluate_action_safety("browser_click", click_target)
            if is_click_sens and not _purchase_is_confirmed():
                return f"I have paused before clicking '{click_target}', sir. A confirmation is required to proceed with payment."
            res = await smart_click(click_target, user_goal=user_goal)
            steps_taken.append(res)
            if "will not place the order" in res.lower() or "paused" in res.lower():
                return res

        elif action_type == "fill":
            field_hint = (target_el.get("text") or target_el.get("selector") or "search") if target_el else "search"
            res = await fill_field(field_hint, user_goal)
            steps_taken.append(res)

        elif action_type == "scroll":
            res = await scroll_page("down", 3)
            steps_taken.append(res)

    return f"Completed {len(steps_taken)} steps towards '{user_goal}', sir."
