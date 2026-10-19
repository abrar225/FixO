"""
JARVIS Calendar Access — read Apple Calendar via AppleScript.

Strategy: fetch all events per-calendar in parallel (bulk property access),
filter dates in Python. Results cached and refreshed in background.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time as _time
from datetime import datetime, timedelta
from pathlib import Path

log = logging.getLogger("jarvis.calendar")

# Calendars to scan — set CALENDAR_ACCOUNTS env var to a comma-separated list,
# or leave empty to auto-discover ALL calendars from Apple Calendar.
_calendar_accounts_env = os.getenv("CALENDAR_ACCOUNTS", "")
USER_CALENDARS: list[str] = [
    a.strip() for a in _calendar_accounts_env.split(",") if a.strip()
] if _calendar_accounts_env.strip() else []

_auto_discovered = False

# Cache: refreshed in background, never blocks responses
_event_cache: list[dict] = []
_cache_time: float = 0
_calendar_launched = False

# Per-calendar AppleScript: bulk property access (fast), no `whose` clause
_BULK_SCRIPT = '''
tell application "Calendar"
    set cal to calendar "{cal_name}"
    set dateList to start date of every event of cal
    set summaryList to summary of every event of cal
    set allDayList to allday event of every event of cal
    set output to ""
    repeat with i from 1 to count of dateList
        set output to output & ((item i of dateList) as string) & "|||" & (item i of summaryList) & "|||" & (item i of allDayList) & linefeed
    end repeat
    return output
end tell
'''


from applescript import run_applescript


async def _is_calendar_running() -> bool:
    """Check if Calendar.app is currently running without launching it."""
    check_script = 'tell application "System Events" to return (exists (processes where name is "Calendar"))'
    ok, stdout, _ = await run_applescript(check_script, timeout=2.0, bridge_name="system", quiet=True)
    return ok and stdout.strip().lower() == "true"


async def calendar_is_open() -> bool:
    """
    Whether Calendar is already running. Never launches it.

    Callers need this because an empty list means two very different things:
    nothing scheduled, or the app is shut and nothing was read at all. Saying
    "nothing scheduled" in the second case is a lie by omission.
    """
    return await _is_calendar_running()


async def _fetch_calendar_events(cal_name: str, timeout: float = 8.0, strict: bool = False) -> list[dict]:
    """Fetch all events from one calendar, filter to today in Python."""
    if not await _is_calendar_running():
        if strict:
            raise CalendarReadError("I could not read Calendar, sir.")
        return []
    script = _BULK_SCRIPT.replace("{cal_name}", cal_name)
    ok, stdout, stderr = await run_applescript(script, timeout=timeout, bridge_name="calendar", quiet=True)
    if not ok:
        if strict:
            raise CalendarReadError("I could not read Calendar, sir.")
        return []
    if not stdout:
        return []

    raw = stdout.strip()

    # Parse and filter to today
    now = datetime.now()
    today_date = now.date()
    events = []

    for line in raw.split("\n"):
        parts = line.strip().split("|||")
        if len(parts) < 3:
            continue
        date_str = parts[0].strip()
        title = parts[1].strip()
        all_day = parts[2].strip().lower() == "true"

        # Parse AppleScript date: "Wednesday, March 18, 2026 at 2:00:00 PM"
        try:
            parsed = _parse_applescript_date(date_str)
            if parsed and parsed.date() == today_date:
                time_str = "ALL_DAY" if all_day else parsed.strftime("%-I:%M %p")
                events.append({
                    "calendar": cal_name,
                    "title": title,
                    "start": time_str,
                    "start_dt": parsed,
                    "all_day": all_day,
                })
        except Exception:
            continue

    return events


def _parse_applescript_date(s: str) -> datetime | None:
    """Parse 'Wednesday, March 18, 2026 at 2:00:00 PM' to datetime."""
    # Remove day name prefix
    if ", " in s:
        s = s.split(", ", 1)[1]
    # Try common formats
    for fmt in [
        "%B %d, %Y at %I:%M:%S %p",
        "%B %d, %Y at %H:%M:%S",
    ]:
        try:
            return datetime.strptime(s.strip(), fmt)
        except ValueError:
            continue
    return None


async def refresh_cache():
    """Refresh the event cache. Called from background loop."""
    global _event_cache, _cache_time, USER_CALENDARS, _auto_discovered
    # Never launches Calendar to refresh. If it is shut there is nothing to read
    # and the existing cache stands; _fetch_calendar_events guards per calendar.

    # Auto-discover calendars if none configured
    if not USER_CALENDARS and not _auto_discovered:
        _auto_discovered = True
        discovered = await get_calendar_names()
        if discovered:
            USER_CALENDARS = discovered
            log.info(f"Auto-discovered calendars: {USER_CALENDARS}")
        else:
            log.warning("No calendars discovered — set CALENDAR_ACCOUNTS env var")
            return

    if not USER_CALENDARS:
        return

    start = _time.time()
    # Fetch calendars in small batches — Calendar.app chokes on too many parallel osascript
    all_events = []
    batch_size = 2
    for i in range(0, len(USER_CALENDARS), batch_size):
        batch = USER_CALENDARS[i:i + batch_size]
        results = await asyncio.gather(
            *[_fetch_calendar_events(cal, timeout=15) for cal in batch],
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, list):
                all_events.extend(result)

    # Sort by time (all-day first, then by start time)
    all_events.sort(key=lambda e: (not e["all_day"], e.get("start_dt") or datetime.max))

    _event_cache = all_events
    _cache_time = _time.time()
    elapsed = _time.time() - start
    log.info(f"Calendar cache refreshed: {len(all_events)} events today ({elapsed:.1f}s)")


class CalendarReadError(RuntimeError):
    """The calendar was not read. An empty day is a normal list, not this error."""


async def get_todays_events(allow_launch: bool = False) -> list[dict]:
    """Today's events. Launch Calendar only when the voice asked to read it."""
    if allow_launch and not await _is_calendar_running():
        await _launch_calendar(foreground=False)
        if not await _is_calendar_running():
            raise CalendarReadError("I could not read Calendar, sir.")
    if not allow_launch:
        if not _event_cache and _cache_time == 0:
            await refresh_cache()
        return list(_event_cache or [])

    names = list(USER_CALENDARS) or await get_calendar_names()
    if not names:
        ok, stdout, _ = await run_applescript(
            'tell application "Calendar" to return name of every calendar',
            timeout=5.0,
            bridge_name="calendar",
            quiet=True,
        )
        if not ok:
            raise CalendarReadError("I could not read Calendar, sir.")
        names = [part.strip() for part in (stdout or "").split(",") if part.strip()]
        if not names:
            return []

    events: list[dict] = []
    saw_ok = False
    for name in names:
        batch = await _fetch_calendar_events(name, timeout=15, strict=True)
        saw_ok = True
        events.extend(batch)
    if not saw_ok and names:
        raise CalendarReadError("I could not read Calendar, sir.")
    events.sort(key=lambda e: (not e["all_day"], e.get("start_dt") or datetime.max))
    return events


async def get_upcoming_events(hours: int = 4) -> list[dict]:
    """Get events in the next N hours from cache."""
    events = await get_todays_events()
    now = datetime.now()
    cutoff = now + timedelta(hours=hours)
    return [
        e for e in events
        if not e["all_day"] and e.get("start_dt") and now <= e["start_dt"] <= cutoff
    ]


async def get_next_event() -> dict | None:
    """Get the single next upcoming event."""
    events = await get_upcoming_events(hours=24)
    return events[0] if events else None


async def get_calendar_names() -> list[str]:
    """Get list of all calendar names."""
    if not await _is_calendar_running():
        return []
    ok, stdout, _ = await run_applescript(
        'tell application "Calendar" to return name of every calendar',
        timeout=5.0,
        bridge_name="calendar",
        quiet=True,
    )
    if ok and stdout:
        return [c.strip() for c in stdout.split(",") if c.strip()]
    return []


def format_events_for_context(events: list[dict]) -> str:
    """Format events as context for the LLM."""
    if not events:
        return "No events scheduled today."

    lines = []
    for evt in events:
        if evt.get("all_day"):
            entry = f"  All day — {evt['title']}"
        else:
            entry = f"  {evt['start']} — {evt['title']}"
        if evt.get("calendar"):
            entry += f" [{evt['calendar']}]"
        lines.append(entry)

    return "\n".join(lines)


def format_schedule_summary(events: list[dict]) -> str:
    """Format a brief voice-friendly summary of the schedule."""
    if not events:
        return "Your schedule is clear today, sir."

    count = len(events)
    if count == 1:
        evt = events[0]
        if evt.get("all_day"):
            return f"You have one all-day event: {evt['title']}."
        return f"You have one event: {evt['title']} at {evt['start']}."

    summaries = []
    for evt in events[:5]:
        if evt.get("all_day"):
            summaries.append(f"{evt['title']} all day")
        else:
            summaries.append(f"{evt['title']} at {evt['start']}")

    result = f"You have {count} events today. "
    result += ". ".join(summaries[:3])
    if count > 3:
        result += f". And {count - 3} more."
    return result


_recent_created_titles: list[str] = []


async def _launch_calendar(foreground: bool = False) -> None:
    """Ensure Calendar.app is running when an explicit write or open is requested."""
    if not foreground and await _is_calendar_running():
        return
    try:
        args = ["open", "-a", "Calendar"] if foreground else ["open", "-g", "-a", "Calendar"]
        proc = await asyncio.create_subprocess_exec(
            *args,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await proc.communicate()
        await asyncio.sleep(0.8)
    except Exception as exc:
        log.debug("Could not launch Calendar.app: %s", exc)


def is_delete_calendar_intent(text: str) -> bool:
    """Return True if the text is asking to delete, remove, cancel, or unschedule a meeting/event."""
    import re
    t = (text or "").lower()
    return bool(
        re.search(r"\b(?:delete|remove|cancel|clear|unschedule|drop|erase)\b", t)
        and re.search(r"\b(?:meeting|meetings|event|events|appointment|appointments|calendar|schedule|scheduled)\b", t)
    )


def extract_event_title_and_time(raw_text: str, explicit_time: str = "") -> tuple[str, str]:
    """
    Extract a clean event title and time string from natural spoken English.

    Handles compound instructions such as:
      "I want you to open calendar and schedule a new meeting for me, subject of the meeting is planning some new idea"
      -> ("Planning some new idea", "")
      "Schedule a meeting called Design Review at 4:30 PM tomorrow"
      -> ("Design Review", "4:30 PM tomorrow")
    """
    import re

    text = (raw_text or "").strip().strip(" .?!")
    time_str = (explicit_time or "").strip()

    # 1. Extract time expression if not already provided
    if not time_str:
        m_time = re.search(
            r"\b(?:at|for|around)\s+(\d{1,2}(?::\d{2})?\s*(?:am|pm|a\.m\.|p\.m\.)?(?:\s+(?:today|tomorrow))?)\b",
            text,
            re.IGNORECASE,
        )
        if not m_time:
            m_time = re.search(
                r"\b(\d{1,2}(?::\d{2})?\s*(?:am|pm|a\.m\.|p\.m\.)(?:\s+(?:today|tomorrow))?)\b",
                text,
                re.IGNORECASE,
            )
        if m_time:
            time_str = m_time.group(1).strip()
            text = (text[:m_time.start()] + " " + text[m_time.end():]).strip()

    if "tomorrow" in raw_text.lower() and "tomorrow" not in time_str.lower():
        time_str = f"{time_str} tomorrow".strip()

    # 2. Explicit "subject/title/topic (of the meeting) is X" pattern
    m_subj = re.search(
        r"\b(?:subject|title|topic|name)\s+(?:of\s+(?:the\s+|this\s+|that\s+|my\s+)?(?:new\s+)?(?:meeting|event|appointment|call)\s+)?(?:is|should\s+be|will\s+be|as|:)\s+(.+)$",
        text,
        re.IGNORECASE,
    )
    if m_subj:
        title = m_subj.group(1).strip()
    else:
        # 3. "... meeting/event called/named/titled/about/for X"
        m_called = re.search(
            r"\b(?:meeting|event|appointment|call)\s+(?:for\s+me\s+)?(?:called|named|titled|about|regarding|to\s+discuss)\s+(.+)$",
            text,
            re.IGNORECASE,
        )
        if m_called:
            title = m_called.group(1).strip()
        else:
            # 4. Strip leading conversational + compound clauses ("open calendar and schedule a new meeting for me...")
            title = re.sub(
                r"^(?:(?:please|can\s+you|could\s+you|would\s+you|i\s+want\s+you\s+to|i'd\s+like\s+you\s+to|hey\s+fixo)\s+)*"
                r"(?:(?:open|launch|check|show)(?:\s+up)?\s+(?:my\s+|the\s+)?calendar\s+(?:and|then|,)\s+)*"
                r"(?:(?:please|can\s+you|i\s+want\s+you\s+to)\s+)*"
                r"(?:schedule|create|add|book|set\s+up|put)\s+"
                r"(?:a\s+|an\s+|the\s+)?(?:new\s+)?(?:calendar\s+event|event|meeting|appointment|call|reminder)?\s*"
                r"(?:for\s+me\s*)?(?:,?\s*(?:and\s+)?(?:the\s+)?(?:subject|title|topic)\s+is\s+|called\s+|named\s+|titled\s+|about\s+|for\s+|with\s+)?",
                "",
                text,
                flags=re.IGNORECASE,
            )

    # Clean trailing location/date prepositions
    title = re.sub(
        r"\s+\b(?:in\s+(?:my\s+|the\s+)?calendar|on\s+(?:my\s+|the\s+)?calendar|for\s+me|today|tomorrow)\b\s*$",
        "",
        title,
        flags=re.IGNORECASE,
    ).strip(" ,.:;-?!'\"")

    if not title:
        title = "Meeting"
    elif title[0].islower():
        title = title[0].upper() + title[1:]

    return title, time_str


async def create_calendar_event(title: str, time_str: str = "", duration_minutes: int = 30, description: str = "") -> dict:
    """Create a new event in Apple Calendar via AppleScript.

    This one is allowed to bring Calendar up: the user asked for an event to be
    written, so opening the calendar is the request rather than a side effect.
    """
    import re

    # Guard against accidental creation when the user actually asked to delete/remove an event
    if is_delete_calendar_intent(f"{title} {time_str}"):
        return await delete_calendar_event(title)

    wants_foreground = "open calendar" in f"{title} {time_str}".lower()
    await _launch_calendar(foreground=wants_foreground)

    extracted_title, extracted_time = extract_event_title_and_time(title, time_str)
    combined = f"{extracted_title} {extracted_time} {time_str}".lower()
    day_offset = 1 if "tomorrow" in combined else 0

    target_hour = 15
    target_minute = 0

    search_time = extracted_time or time_str
    if search_time:
        t_clean = search_time.lower().replace(".", "").strip()
        m = re.search(r'\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b', t_clean) or (
            re.search(r'(\d{1,2})(?::(\d{2}))?\s*(am|pm)?', t_clean)
        )
        if m:
            h = int(m.group(1))
            m_min = int(m.group(2)) if m.group(2) else 0
            meridiem = m.group(3)
            if meridiem == "pm" and h < 12:
                h += 12
            elif meridiem == "am" and h == 12:
                h = 0
            elif not meridiem and 1 <= h <= 7:
                h += 12
            target_hour = max(0, min(23, h))
            target_minute = max(0, min(59, m_min))

    clean_title = extracted_title.replace('"', '\\"').strip() or "Meeting"
    clean_desc = description.replace('"', '\\"').strip() if description else "Scheduled by FixO"

    script = f'''
    tell application "Calendar"
        tell (first calendar whose writable is true)
            set nowD to (current date) + ({day_offset} * days)
            set hours of nowD to {target_hour}
            set minutes of nowD to {target_minute}
            set seconds of nowD to 0
            set endD to nowD + ({duration_minutes} * 60)
            make new event with properties {{summary:"{clean_title}", start date:nowD, end date:endD, description:"{clean_desc}"}}
            return "ok"
        end tell
    end tell
    '''
    ok, stdout, stderr = await run_applescript(script, timeout=8.0, bridge_name="calendar")
    if ok and "ok" in stdout:
        global _cache_time
        _cache_time = 0
        _recent_created_titles.append(clean_title)
        time_display = f"{target_hour % 12 or 12}:{target_minute:02d} {'PM' if target_hour >= 12 else 'AM'}"
        when_str = "tomorrow" if day_offset == 1 else "today"
        return {"success": True, "confirmation": f"Scheduled '{clean_title}' for {time_display} {when_str}, sir."}

    return {"success": False, "confirmation": "I couldn't create the calendar event, sir."}


async def delete_calendar_event(target: str = "") -> dict:
    """
    Delete one or more scheduled events from Apple Calendar.

    Supports:
    - Deleting a specific event by title/substring ("Planning some new idea")
    - Deleting the most recently scheduled event ("that meeting", "that scheduled meeting", "")
    - Deleting all/multiple recent FixO-scheduled events ("both", "all scheduled meetings")
    """
    import re
    await _launch_calendar()

    raw = (target or "").strip()
    t_low = raw.lower()
    delete_all_recent = bool(
        re.search(r"\b(?:both|all|every|everything|multiple)\b", t_low)
    )

    # Strip conversational wrapper words to see if the user named a specific meeting title
    query = re.sub(
        r"^(?:(?:please|can\s+you|could\s+you|i\s+want\s+you\s+to|hey\s+fixo)\s+)*"
        r"(?:delete|remove|cancel|clear|unschedule|drop)\s+"
        r"(?:the\s+|that\s+|this\s+|my\s+|both\s+|all\s+)?(?:scheduled\s+|recent\s+|new\s+|last\s+)?"
        r"(?:calendar\s+events?|events?|meetings?|appointments?|calls?)?\s*"
        r"(?:called|named|titled|about|for)?\s*",
        "",
        raw,
        flags=re.IGNORECASE,
    )
    query = re.sub(
        r"\b(?:from\s+(?:my\s+|the\s+)?calendar|on\s+(?:my\s+|the\s+)?calendar|that\s+we\s+(?:have\s+)?(?:scheduled|created|should\s+use)|both\s+that\s+we.*|today|tomorrow)\b",
        "",
        query,
        flags=re.IGNORECASE,
    ).strip(" ,.:;-?!'\"")

    # Generic deictic words ("that", "it", "both") mean no specific title was given
    if query.lower() in {"that", "this", "it", "them", "both", "all", "meeting", "meetings", "scheduled", "event", "events"}:
        query = ""

    if not query and not delete_all_recent and _recent_created_titles:
        query = _recent_created_titles[-1]

    safe_query = query.replace('"', '\\"').strip()
    mode = "all_fixo" if delete_all_recent else ("by_query" if safe_query else "latest_fixo")

    script = f'''
    tell application "Calendar"
        tell (first calendar whose writable is true)
            set sumList to summary of every event
            set descList to description of every event
            set deletedNames to {{}}
            set targetQuery to "{safe_query}"
            set deleteMode to "{mode}"

            repeat with i from (count of sumList) to 1 by -1
                set evSum to (item i of sumList) as string
                set evDesc to ""
                try
                    if (item i of descList) is not missing value then
                        set evDesc to (item i of descList) as string
                    end if
                end try

                set shouldDelete to false
                if deleteMode is "all_fixo" then
                    if evDesc contains "Scheduled by FixO" then
                        set shouldDelete to true
                    end if
                else if deleteMode is "by_query" then
                    ignoring case
                        if evSum contains targetQuery then
                            set shouldDelete to true
                        end if
                    end ignoring
                else if deleteMode is "latest_fixo" then
                    if evDesc contains "Scheduled by FixO" then
                        set shouldDelete to true
                    end if
                end if

                if shouldDelete then
                    set end of deletedNames to evSum
                    delete event i
                    if deleteMode is "latest_fixo" then
                        exit repeat
                    end if
                end if
            end repeat

            if (count of deletedNames) is 0 and deleteMode is "by_query" then
                -- Fallback: if the user said "delete that meeting" with a slightly different phrasing,
                -- remove the latest event created by FixO
                repeat with i from (count of sumList) to 1 by -1
                    set evSum to (item i of sumList) as string
                    set evDesc to ""
                    try
                        if (item i of descList) is not missing value then
                            set evDesc to (item i of descList) as string
                        end if
                    end try
                    if evDesc contains "Scheduled by FixO" then
                        set end of deletedNames to evSum
                        delete event i
                        exit repeat
                    end if
                end repeat
            end if

            if (count of deletedNames) is 0 then
                return "NONE"
            end if
            set AppleScript's text item delimiters to "|||"
            return (deletedNames as string)
        end tell
    end tell
    '''
    ok, stdout, _ = await run_applescript(script, timeout=10.0, bridge_name="calendar")
    if ok and stdout and stdout.strip() != "NONE":
        global _cache_time
        _cache_time = 0
        removed = [s.strip() for s in stdout.strip().split("|||") if s.strip()]
        for r in removed:
            if r in _recent_created_titles:
                _recent_created_titles.remove(r)
        if len(removed) == 1:
            return {"success": True, "confirmation": f"Removed '{removed[0]}' from your calendar, sir."}
        return {"success": True, "confirmation": f"Removed {len(removed)} scheduled events from your calendar, sir."}

    return {"success": False, "confirmation": "I couldn't find a matching scheduled event to remove, sir."}



