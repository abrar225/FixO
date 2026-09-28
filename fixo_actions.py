"""
FixO's capabilities, callable from either entry point.

`server.py` accumulated a 400-line if/elif chain to dispatch actions. The things
it calls — `actions`, `memory`, `calendar_access`, `mail_access`, `notes_access`,
`screen`, `flights` — were always separate modules, so the chain is really a
table wearing a trench coat. This is that table.

Why it exists: `start.sh` boots `app.main:app`, which could reach five of FixO's
thirty-three actions. Everything else was silently unavailable, and "unavailable"
was not something FixO said out loud.

Two rules this module keeps:

* **Nothing is confirmed that did not happen.** Every handler returns the
  capability module's own line where it has one.
* **What is not wired says so.** An unwired action answers with a refusal rather
  than a plausible "Right away, sir." — and `capability_catalogue()` only ever
  tells the model about what actually works, so it cannot be tempted to ask.

God's Eye View is deliberately absent: `gev_bridge.py` already owns that surface,
and two dispatchers for one globe is how the two entry points drifted before.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Optional

log = logging.getLogger("fixo.actions")


@dataclass
class ActionResult:
    """
    What to say now, what to show, and what to say once the slow part finishes.

    `deferred` exists because a calendar read takes seconds and making the user
    wait in silence to hear one sentence is worse than saying "checking" and then
    the answer.
    """

    text: str = ""
    card: str = ""
    deferred: Optional[Callable[[], Awaitable[str]]] = None


@dataclass
class Context:
    """Things a handler may need that the dispatcher should not assume."""

    brain: object = None
    user_text: str = ""


# ── helpers ──────────────────────────────────────────────────────────────────


def _target(action: dict) -> str:
    return str(action.get("target") or "").strip()


def _split(target: str) -> list[str]:
    return [part.strip() for part in target.split("|||")]


def _say(text: str) -> ActionResult:
    return ActionResult(text=text)


def _refuse(what: str) -> ActionResult:
    return ActionResult(
        text=f"That one is not wired into the native daemon yet, sir — {what}."
    )


# ── memory ───────────────────────────────────────────────────────────────────


def _remember(action: dict, ctx: Context) -> ActionResult:
    from memory import remember

    content = _target(action)
    if not content:
        return _say("What should I remember, sir?")
    remember(content, mem_type="fact", source="voice", importance=7)
    return _say("Noted and filed, sir.")


def _add_task(action: dict, ctx: Context) -> ActionResult:
    from memory import create_task

    parts = _split(_target(action))
    if not parts or not parts[0]:
        return _say("What is the task, sir?")
    due_date = parts[1] if len(parts) > 1 else ""
    due_time = parts[2] if len(parts) > 2 else ""
    create_task(parts[0], priority="medium", due_date=due_date, due_time=due_time)
    when = f" for {due_date}" if due_date else ""
    return _say(f"Added to the list{when}, sir.")


async def _check_tasks(action: dict, ctx: Context) -> ActionResult:
    from memory import get_open_tasks

    tasks = get_open_tasks()
    if not tasks:
        return _say("The list is clear, sir.")
    lines = [f"{t['id']}. {t['title']}" for t in tasks[:8]]
    body = "\n".join(lines)
    more = f"\n…and {len(tasks) - 8} more" if len(tasks) > 8 else ""
    spoken = f"You have {len(tasks)} open task{'s' if len(tasks) != 1 else ''}, sir."
    return ActionResult(text=spoken, card=f"**Open tasks**\n{body}{more}")


def _complete_task(action: dict, ctx: Context) -> ActionResult:
    from memory import complete_task, search_tasks

    target = _target(action)
    if target.isdigit():
        complete_task(int(target))
        return _say("Marked complete, sir.")
    matches = search_tasks(target) if target else []
    if not matches:
        return _say(f"I could not find a task matching {target!r}, sir." if target
                    else "Which task, sir?")
    complete_task(matches[0]["id"])
    return _say(f"{matches[0]['title']} — done, sir.")


# ── applications ─────────────────────────────────────────────────────────────


async def _open_app(action: dict, ctx: Context) -> ActionResult:
    from actions import open_macos_app

    res = await open_macos_app(_target(action))
    return ActionResult(text=res.get("confirmation", "Opening that, sir."))


async def _close_app(action: dict, ctx: Context) -> ActionResult:
    from actions import close_macos_app

    res = await close_macos_app(_target(action))
    return ActionResult(text=res.get("confirmation", "Closing that, sir."))


async def _spotify(action: dict, ctx: Context) -> ActionResult:
    from actions import control_spotify

    parts = _split(_target(action))
    command = (parts[0] if parts and parts[0] else "play").lower()
    query = parts[1] if len(parts) > 1 else ""
    res = await control_spotify(command, query)
    return ActionResult(text=res.get("confirmation", "Handling the music, sir."))


async def _open_terminal(action: dict, ctx: Context) -> ActionResult:
    from actions import open_terminal

    res = await open_terminal(_target(action))
    if isinstance(res, dict):
        return ActionResult(text=res.get("confirmation", "Opening a terminal, sir."))
    return _say("Opening a terminal, sir.")


async def _open_folder(action: dict, ctx: Context) -> ActionResult:
    from actions import open_local_folder

    res = await open_local_folder(_target(action))
    return ActionResult(text=res.get("confirmation", "Opening the folder, sir."))


async def _maps(action: dict, ctx: Context) -> ActionResult:
    from actions import open_maps

    res = await open_maps(_target(action))
    if isinstance(res, dict):
        return ActionResult(text=res.get("confirmation", "Mapping that out, sir."))
    return _say("Mapping that out, sir.")


async def _flights(action: dict, ctx: Context) -> ActionResult:
    from actions import execute_action

    res = await execute_action({"action": "flights", "target": _target(action)})
    return ActionResult(
        text=res.get("confirmation", "Searching flights, sir."),
        card=res.get("markdown_card", "") or "",
    )


async def _weather(action: dict, ctx: Context) -> ActionResult:
    from weather import fetch_live_weather

    return _say(await fetch_live_weather(_target(action) or ctx.user_text))


async def _browse(action: dict, ctx: Context) -> ActionResult:
    from actions import execute_action

    res = await execute_action({"action": "browse", "target": _target(action)})
    return ActionResult(text=res.get("confirmation", "Opening that in the browser, sir."))


async def _whatsapp(action: dict, ctx: Context) -> ActionResult:
    from actions import open_whatsapp

    parts = _split(_target(action))
    res = await open_whatsapp(parts[0] if parts else "", parts[1] if len(parts) > 1 else "")
    return ActionResult(text=res.get("confirmation", "Opening WhatsApp, sir."))


def _check_dispatch(action: dict, ctx: Context) -> ActionResult:
    from dispatch_registry import DispatchRegistry

    recent = DispatchRegistry().get_most_recent()
    if not recent:
        return _say("No recent builds on record, sir.")
    return _say(f"Last dispatch was {recent['project_name']}, status {recent['status']}, sir.")


# ── lookups: answer now, report when the slow part is done ───────────────────


def _check_calendar(action: dict, ctx: Context) -> ActionResult:
    async def report() -> str:
        import calendar_access

        # Empty and unread are different answers. FixO does not open Calendar to
        # look, so if it is shut the honest reply is that, not "nothing today".
        if not await calendar_access.calendar_is_open():
            return ("Calendar is closed, sir — I do not open it to look. "
                    "Ask me to open it and I will read it.")
        events = await calendar_access.get_todays_events()
        if not events:
            return "Nothing scheduled today, sir."
        return calendar_access.format_schedule_summary(events)

    return ActionResult(text="Checking the calendar, sir.", deferred=report)


def _check_mail(action: dict, ctx: Context) -> ActionResult:
    async def report() -> str:
        import mail_access

        if not await mail_access.mail_is_open():
            return ("Mail is closed, sir — I will not launch it just to look. "
                    "Ask me to open Mail and I will read it.")
        unread = await mail_access.get_unread_messages(count=10)
        if not unread:
            return "Inbox is clear, sir."
        # Mail stays read-only; this module never sends, moves or deletes.
        return mail_access.format_unread_summary(unread)

    return ActionResult(text="Checking your email, sir.", deferred=report)


def _read_note(action: dict, ctx: Context) -> ActionResult:
    async def report() -> str:
        import notes_access

        if not await notes_access.notes_is_open():
            return ("Notes is closed, sir — I do not open it to look. "
                    "Ask me to open Notes and I will read it.")
        title = _target(action)
        if title:
            body = await notes_access.read_note(title)
            return body or f"No note called {title!r}, sir."
        notes = await notes_access.get_recent_notes(count=5, quiet=True)
        if not notes:
            return "Notes are empty, sir."
        return "\n".join(f"· {n.get('title', 'untitled')}" for n in notes)

    return ActionResult(text="Looking in Notes, sir.", deferred=report)


def _create_note(action: dict, ctx: Context) -> ActionResult:
    parts = _split(_target(action))
    if not parts or not parts[0]:
        return _say("What should the note say, sir?")
    title = parts[0]
    body = parts[1] if len(parts) > 1 else ctx.user_text

    async def report() -> str:
        import notes_access

        # A write is the request itself, so Notes may come up for this one.
        made = await notes_access.create_apple_note(title, body)
        return ("Saved to Notes, sir." if made
                else "Notes would not accept it, sir — likely the permission.")

    return ActionResult(text=f"Writing {title}, sir.", deferred=report)


def _describe_screen(action: dict, ctx: Context) -> ActionResult:
    if ctx.brain is None:
        return _say("I have no eyes on this session, sir.")

    async def report() -> str:
        import screen

        return await screen.describe_screen(ctx.brain)

    return ActionResult(text="Looking at the screen, sir.", deferred=report)


# ── the table ────────────────────────────────────────────────────────────────

HANDLERS: dict[str, Callable[[dict, Context], object]] = {
    "remember": _remember,
    "add_task": _add_task,
    "check_tasks": _check_tasks,
    "complete_task": _complete_task,
    "open_app": _open_app,
    "close_app": _close_app,
    "spotify": _spotify,
    "open_terminal": _open_terminal,
    "open_folder": _open_folder,
    "maps": _maps,
    "flights": _flights,
    "check_calendar": _check_calendar,
    "check_mail": _check_mail,
    "read_note": _read_note,
    "create_note": _create_note,
    "add_note": _create_note,
    "describe_screen": _describe_screen,
    "weather": _weather,
    "browse": _browse,
    "whatsapp": _whatsapp,
    "check_dispatch": _check_dispatch,
}

# Still living in server.py. Listed rather than hidden, so the refusal is
# specific and nobody has to guess whether FixO is ignoring them.
UNWIRED: dict[str, str] = {
    "research": "the research loop is not attached to this session",
    "firecrawl": "the crawl service is not attached to this session",
    "build": "work mode is not attached to this session",
    "prompt_project": "work mode is not attached to this session",
    "watch": "build monitoring is not attached to this session",
    "check_dispatch": "dispatch reporting is not attached to this session",
    "show_recent": "dispatch reporting is not attached to this session",
    "show_research": "research recall is not attached to this session",
    "inspect_tab": "browser vision is not attached to this session",
    "screen": "plain screen capture is not attached to this session",
    "whatsapp": "messaging is not attached to this session",
    "check_usage": "usage reporting is not attached to this session",
}


def is_handled(name: str) -> bool:
    """Does this dispatcher have an opinion about the action at all?"""
    return name in HANDLERS or name in UNWIRED


async def run(action: dict, ctx: Optional[Context] = None) -> ActionResult:
    """
    Execute one action. Never raises: a capability that explodes should still
    answer, because silence reads as success to anyone who cannot see the log.
    """
    ctx = ctx or Context()
    name = str(action.get("action") or "").strip().lower()
    if not name:
        return _say("I did not catch the command, sir.")

    if name in UNWIRED:
        return _refuse(UNWIRED[name])

    handler = HANDLERS.get(name)
    if handler is None:
        return _say(f"That is not something I know how to do, sir: {name}")

    try:
        result = handler(action, ctx)
        if hasattr(result, "__await__"):
            result = await result
    except Exception as exc:
        log.warning("Action %s failed: %s", name, exc, exc_info=True)
        return _say(f"That did not work, sir: {exc}")
    return result if isinstance(result, ActionResult) else _say(str(result))


_TAG_RE = re.compile(r"\[ACTION:([A-Z0-9_]+)\]\s*(.*?)(?=\s*\[ACTION:|\Z)",
                     re.IGNORECASE | re.DOTALL)


def extract_tags(text: str) -> list[dict]:
    """
    Pull `[ACTION:NAME] target` pairs out of a reply, in order.

    `server.py` has its own `extract_action` for a single tag. This is the
    importable version — the daemon cannot read the monolith's parser without
    importing the monolith. server.py should adopt this and drop its copy.
    """
    out = []
    for match in _TAG_RE.finditer(text or ""):
        out.append({"action": match.group(1).lower(), "target": match.group(2).strip()})
    return out


def strip_tags(text: str) -> str:
    """Remove the tags so nothing reads `[ACTION WEATHER]` to the user."""
    return re.sub(r"\[ACTION:[A-Z0-9_]+\]\s*", " ", text or "", flags=re.IGNORECASE).strip()


def capability_catalogue() -> str:
    """
    What to tell the model it can do.

    Only actions this module can actually perform, plus the refusals phrased as
    refusals. A catalogue that lists `weather` is an invitation to promise
    something that will be walked back a second later.
    """
    lines = [
        "CAPABILITIES — emit at most one tag, at the END of your reply:",
        "  [ACTION:REMEMBER] fact — keep something in mind",
        "  [ACTION:ADD_TASK] title ||| date ||| time",
        "  [ACTION:CHECK_TASKS] — list what is outstanding",
        "  [ACTION:COMPLETE_TASK] id or words from the title",
        "  [ACTION:OPEN_APP] name  |  [ACTION:CLOSE_APP] name",
        "  [ACTION:SPOTIFY] play|pause|next|previous ||| song",
        "  [ACTION:OPEN_TERMINAL] [command]  |  [ACTION:OPEN_FOLDER] path  |  [ACTION:MAPS] where",
        "  [ACTION:FLIGHTS] destination",
        "  [ACTION:BROWSE] url or query  |  [ACTION:WHATSAPP] contact ||| message",
        "  [ACTION:WEATHER] [question]  |  [ACTION:CHECK_DISPATCH] last build status",
        "  [ACTION:CHECK_CALENDAR] — today's schedule",
        "  [ACTION:CHECK_MAIL] — unread summary (mail is read-only, always)",
        "  [ACTION:READ_NOTE] [title]  |  [ACTION:CREATE_NOTE] title ||| body",
        "  [ACTION:DESCRIBE_SCREEN] — what is on the display",
        "If the request is not one of these, say you cannot; do not invent a tag.",
    ]
    return "\n".join(lines)
