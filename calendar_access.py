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


async def _fetch_calendar_events(cal_name: str, timeout: float = 8.0) -> list[dict]:
    """Fetch all events from one calendar, filter to today in Python."""
    if not await _is_calendar_running():
        return []
    script = _BULK_SCRIPT.replace("{cal_name}", cal_name)
    ok, stdout, stderr = await run_applescript(script, timeout=timeout, bridge_name="calendar", quiet=True)
    if not ok or not stdout:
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


async def get_todays_events() -> list[dict]:
    """Get today's events from cache. Returns cached data immediately."""
    if not _event_cache and _cache_time == 0:
        # First call — try a quick refresh
        await refresh_cache()
    return _event_cache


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


async def create_calendar_event(title: str, time_str: str = "", duration_minutes: int = 30, description: str = "") -> dict:
    """Create a new event in Apple Calendar via AppleScript.

    This one is allowed to bring Calendar up: the user asked for an event to be
    written, so opening the calendar is the request rather than a side effect.
    """
    import re
    await _launch_calendar()

    target_hour = 15
    target_minute = 0

    if time_str:
        t_clean = time_str.lower().replace(".", "").strip()
        m = re.search(r'(\d{1,2})(?::(\d{2}))?\s*(am|pm)?', t_clean)
        if m:
            h = int(m.group(1))
            m_min = int(m.group(2)) if m.group(2) else 0
            meridiem = m.group(3)
            if meridiem == "pm" and h < 12:
                h += 12
            elif meridiem == "am" and h == 12:
                h = 0
            target_hour = h
            target_minute = m_min

    clean_title = title.replace('"', '\\"').strip()
    clean_desc = description.replace('"', '\\"').strip() if description else "Scheduled by FixO"

    script = f'''
    tell application "Calendar"
        tell (first calendar whose writable is true)
            set nowD to current date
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
        time_display = f"{target_hour % 12 or 12}:{target_minute:02d} {'PM' if target_hour >= 12 else 'AM'}"
        return {"success": True, "confirmation": f"Scheduled '{title}' for {time_display} today, sir."}

    return {"success": False, "confirmation": "I couldn't create the calendar event, sir."}

