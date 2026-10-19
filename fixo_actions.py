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

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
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
    # "slot" asks the runner to remember a missing argument for the next utterance.
    # "confirm" waits for yes before a purchase click.
    ask: str = ""
    plan: list = field(default_factory=list)
    confirm_action: str = ""
    confirm_target: str = ""


@dataclass
class Context:
    """Things a handler may need that the dispatcher should not assume."""

    brain: object = None
    user_text: str = ""
    # Results already spoken in this turn, keyed by action name.
    step_context: dict = field(default_factory=dict)


# ── helpers ──────────────────────────────────────────────────────────────────


_SINGLE_QUERY_KEYS = re.compile(
    r"^(?:query|url|target|location|q|search|destination)\s*(?:=|:|\s+['\"])(.*)$",
    re.IGNORECASE | re.DOTALL,
)


def _clean_query_target(raw: str) -> str:
    """Strip `query=...` or `query "..."` wrappers that models copy from GEV syntax."""
    val = (raw or "").strip()
    m = _SINGLE_QUERY_KEYS.match(val)
    if m:
        rest = m.group(1).strip()
        if (rest.startswith('"') and rest.endswith('"')) or (rest.startswith("'") and rest.endswith("'")):
            rest = rest[1:-1].strip()
        elif val[len(val) - len( m.group(1)) - 1] in ('"', "'") and rest.endswith(('"', "'")):
            rest = rest[:-1].strip()
        return rest
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1].strip()
    return val


def _target(action: dict) -> str:
    raw = str(action.get("target") or "").strip()
    name = str(action.get("action") or "").strip().lower()
    if name not in {"create_note", "add_note", "create_file", "create_html"}:
        raw = raw.splitlines()[0].strip() if raw else ""
    if name in {"browse", "flights", "lookup", "web_lookup", "news", "headlines", "weather", "maps", "open_app", "close_app"}:
        return _clean_query_target(raw)
    return raw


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
    if res.get("needs_slot"):
        return ActionResult(text=res.get("confirmation") or "Which cities, sir?", ask="slot")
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


def _store_research(text: str) -> None:
    """Keep a short note of a real lookup so show_research can read it back.

    Failure sentences are not memories. A confident miss is how the memory
    layer filled with junk the last time every turn was stored.
    """
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return
    lower = cleaned.lower()
    if "no exact match" in lower or "could not reach the live news feed" in lower:
        return
    try:
        from memory import remember
        remember(cleaned[:400], mem_type="research", source="lookup", importance=5)
    except Exception as exc:
        log.warning("Research memory skipped: %s", exc)


def _check_dispatch(action: dict, ctx: Context) -> ActionResult:
    from dispatch_registry import DispatchRegistry

    recent = DispatchRegistry().get_most_recent()
    if not recent:
        return _say("No recent builds on record, sir.")
    return _say(f"Last dispatch was {recent['project_name']}, status {recent['status']}, sir.")


# ── lookups: answer now, report when the slow part is done ───────────────────


def _schedule_event(action: dict, ctx: Context) -> ActionResult:
    import calendar_access

    raw = _target(action) or ctx.user_text
    if calendar_access.is_delete_calendar_intent(raw) or calendar_access.is_delete_calendar_intent(ctx.user_text):
        return _delete_event(action, ctx)

    parts = _split(raw)
    if len(parts) >= 2 and parts[0]:
        title, time_str = calendar_access.extract_event_title_and_time(parts[0], parts[1])
    else:
        title, time_str = calendar_access.extract_event_title_and_time(raw)

    wants_foreground = "open calendar" in f"{raw} {ctx.user_text}".lower()

    async def report() -> str:
        if wants_foreground:
            await calendar_access._launch_calendar(foreground=True)
        res = await calendar_access.create_calendar_event(title, time_str)
        return res.get("confirmation", f"Scheduled {title}, sir.")

    return ActionResult(text=f"Scheduling {title} on your calendar, sir.", deferred=report)


_CONFIRM_WORDS = {"yes", "yeah", "go ahead", "do it", "confirm"}


def _calendar_delete_title(raw: str) -> str:
    """The event name inside a delete request, without the verb wrapped around it."""
    text = " ".join((raw or "").split())
    cleaned = re.sub(
        r"^(?:please\s+)?(?:delete|remove|cancel|unschedule|drop)\s+(?:the\s+|that\s+|this\s+|my\s+)?",
        "",
        text,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"\s+(?:from|on)\s+(?:my\s+|the\s+)?calendar.*$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    return cleaned.strip(" .") or "that event"


def _delete_event(action: dict, ctx: Context) -> ActionResult:
    """Ask once. The saved yes is what actually deletes; a new phrase replaces the title."""
    import calendar_access
    from app.core import goals

    raw = _target(action) or ctx.user_text
    title = _calendar_delete_title(raw)
    said = " ".join((ctx.user_text or "").lower().split()).rstrip(".!?")
    goal = None
    pending: dict = {}
    try:
        goal = goals.active_goal()
        if goal and goal.get("pending_json"):
            pending = json.loads(goal["pending_json"])
    except Exception as exc:
        log.warning("Delete confirm lookup skipped: %s", exc)
        goal = None
        pending = {}

    confirmed = (
        goal
        and goal.get("status") == "waiting_confirm"
        and pending.get("action") == "delete_event"
        and said in _CONFIRM_WORDS
    )
    if confirmed:
        delete_title = pending.get("target") or title

        async def report() -> str:
            res = await calendar_access.delete_calendar_event(delete_title)
            return res.get("confirmation", "Removed the scheduled event from your calendar, sir.")

        return ActionResult(text="Removing that from your calendar, sir.", deferred=report)

    try:
        goals.set_pending(
            status="waiting_confirm",
            action="delete_event",
            target=title,
            utterance=ctx.user_text or raw,
            summary=f"Delete {title}",
        )
    except Exception as exc:
        log.warning("Delete confirm was not saved: %s", exc)
        return _say("I could not hold that delete, sir. Say it once more.")
    return _say(f"Delete {title} from the calendar, sir? Say yes.")


def _create_file(action: dict, ctx: Context) -> ActionResult:
    from pathlib import Path

    raw = _target(action) or ctx.user_text
    parts = _split(raw)
    if len(parts) >= 2 and ("." in parts[0] or len(parts[0].split()) <= 3):
        filename = Path(parts[0].strip()).name
        topic = parts[1].strip()
    else:
        topic = raw.strip()
        m_file = re.search(r"\b([a-zA-Z0-9_-]+\.(?:html|md|txt|py|js|json|css))\b", topic)
        if m_file:
            filename = m_file.group(1)
        else:
            words = [
                w for w in re.sub(r"[^a-zA-Z0-9\s]", "", topic.lower()).split()
                if w not in {
                    "create", "make", "write", "build", "generate", "a", "an", "the",
                    "simple", "interactive", "html", "page", "file", "on", "my",
                    "desktop", "explaining", "explain", "about", "for", "me", "please",
                    "where", "is", "explained", "easily", "with", "visual", "interactions",
                } and len(w) > 2
            ][:3]
            slug = "_".join(words) if words else "fixo_interactive_guide"
            filename = f"{slug}.html"

    if not Path(filename).suffix:
        filename = f"{filename}.html"

    async def report() -> str:
        from pathlib import Path
        from actions import open_browser

        desktop_file = Path.home() / "Desktop" / filename
        is_html = filename.lower().endswith(".html")

        # If the caller already passed full HTML in the second segment, write it directly
        if "<html" in topic.lower() and "</html>" in topic.lower():
            content = topic
        elif ctx.brain is not None and hasattr(ctx.brain, "generate"):
            sys_prompt = (
                "You are an expert frontend engineer and technical educator. "
                "Output ONLY the raw file contents (no markdown ```html fences, no conversational preamble). "
                "If generating an HTML file, create a complete, self-contained, modern dark-mode interactive "
                "HTML5 page with clean CSS, interactive tabs/cards/diagrams, and vanilla JS interactions."
            )
            user_prompt = (
                f"Create the complete contents for `{filename}` matching this request: {ctx.user_text or topic}"
            )
            resp = await ctx.brain.generate(
                [{"role": "user", "content": user_prompt}],
                system=sys_prompt,
                max_tokens=2200,
                timeout=22.0,
            )
            raw_out = (resp.choices[0].message.content or "").strip()
            # Strip markdown code fences if the model wrapped the code
            raw_out = re.sub(r"^```[a-zA-Z0-9_-]*\n", "", raw_out)
            raw_out = re.sub(r"\n```$", "", raw_out).strip()
            content = raw_out
        else:
            return "I could not reach my generator to write that file, sir."

        if not content:
            return f"I could not generate the contents for {filename}, sir."

        desktop_file.write_text(content, encoding="utf-8")
        if is_html:
            await open_browser(str(desktop_file))
            return f"I have created {filename} on your Desktop and opened it in your browser, sir."
        return f"I have saved {filename} to your Desktop, sir."

    return ActionResult(text=f"Generating {filename} on your Desktop, sir.", deferred=report)


def _delete_file(action: dict, ctx: Context) -> ActionResult:
    """Safely delete requested file on Desktop or active project directory."""
    from pathlib import Path

    raw = _target(action) or ctx.user_text
    m_file = re.search(r"\b([a-zA-Z0-9_\-\.]+\.[a-zA-Z0-9]+)\b", raw)
    if m_file:
        candidate_name = m_file.group(1).strip()
    else:
        m_word = re.search(
            r"\b(?:delete|remove|trash|unlink)\s+(?:the\s+|that\s+|this\s+)?([a-zA-Z0-9_\-]+)(?:\s+file)?\b",
            raw,
            re.IGNORECASE,
        )
        candidate_name = m_word.group(1).strip() if m_word else raw.strip()

    if candidate_name.lower().endswith(".hdm"):
        candidate_name = candidate_name[:-4] + ".html"

    desktop = _desktop_dir()
    project_dir = Path.cwd()

    target_path = None
    if (desktop / candidate_name).exists():
        target_path = desktop / candidate_name
    elif (project_dir / candidate_name).exists():
        target_path = project_dir / candidate_name
    else:
        for d in (desktop, project_dir):
            if not d.exists():
                continue
            for f in d.iterdir():
                if f.name.lower() == candidate_name.lower() or f.stem.lower() == candidate_name.lower():
                    target_path = f
                    break
            if target_path:
                break

    if not target_path or not target_path.exists():
        return _say(f"I could not find {candidate_name} on your Desktop or project directory, sir.")

    if not target_path.is_file():
        return _say(f"I can only delete files, not directories, sir.")

    resolved = target_path.resolve()
    allowed_dirs = [desktop.resolve(), project_dir.resolve()]
    is_safe = any(allowed_dir in resolved.parents or allowed_dir == resolved.parent for allowed_dir in allowed_dirs)
    if not is_safe:
        return _say("For safety, I can only delete files on your Desktop or active project directory, sir.")

    location_name = "Desktop" if (desktop.resolve() in resolved.parents or desktop.resolve() == resolved.parent) else "project directory"
    try:
        resolved.unlink()
        return _say(f"I have deleted {resolved.name} from your {location_name}, sir.")
    except Exception as exc:
        log.warning("File deletion error: %s", exc)
        return _say(f"I could not delete {resolved.name}, sir: {exc}")


_RESEARCH_ENOUGH = 1200
_PAGE_CAP = 80_000
_PAGE_TEXT_CAP = 1500


def _visible_page_text(raw: str) -> str:
    """Drop tags and scripts. The model only sees the words that were on the page."""
    text = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", raw or "")
    text = re.sub(r"(?is)<[^>]+>", " ", text)
    text = text.replace("&nbsp;", " ").replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    return " ".join(text.split())[:_PAGE_TEXT_CAP]


def _http_url(text: str) -> str:
    match = re.match(r"https?://\S+", (text or "").strip(), flags=re.IGNORECASE)
    return match.group(0).rstrip(".,);") if match else ""


def _urls_in_snippets(snippets: list[str]) -> list[str]:
    found: list[str] = []
    for snippet in snippets:
        for match in re.findall(r"https?://[^\s)>\]]+", snippet or ""):
            url = match.rstrip(".,;")
            if url not in found:
                found.append(url)
    return found


async def _fetch_page_text(client, url: str) -> str:
    """Read at most 80 KB of a page and keep the visible words."""
    try:
        resp = await client.get(url, headers={"User-Agent": "FixO/1.0"})
    except Exception:
        return ""
    if getattr(resp, "status_code", 0) != 200:
        return ""
    content = getattr(resp, "content", b"") or b""
    if isinstance(content, str):
        content = content.encode("utf-8", errors="ignore")
    if not content:
        content = (getattr(resp, "text", "") or "").encode("utf-8", errors="ignore")
    return _visible_page_text(content[:_PAGE_CAP].decode("utf-8", errors="ignore"))


async def _extend_research_evidence(client, query: str, snippets: list[str]) -> None:
    """
    Stop once the evidence is long enough. A URL lookup uses Firecrawl only when
    the key is configured; otherwise the page itself is fetched.
    """
    import os

    def _long_enough() -> bool:
        return len("\n".join(snippets)) >= _RESEARCH_ENOUGH

    direct = _http_url(query)
    if direct and not _long_enough():
        used_scrape = False
        if os.getenv("FIRECRAWL_API_KEY", "").strip():
            from actions import firecrawl_scrape

            scraped = await firecrawl_scrape(direct)
            if scraped.get("success"):
                text = (scraped.get("confirmation") or "").strip()
                if text:
                    snippets.append(text)
                    used_scrape = True
        if not used_scrape and not _long_enough():
            page = await _fetch_page_text(client, direct)
            if page:
                snippets.append(f"Page: {page}")

    if _long_enough():
        return
    for url in _urls_in_snippets(snippets):
        if url == direct:
            continue
        page = await _fetch_page_text(client, url)
        if page:
            snippets.append(f"Page: {page}")
        if _long_enough():
            return


def _research(action: dict, ctx: Context) -> ActionResult:
    import os

    query = (_target(action) or ctx.user_text).strip()
    if not query:
        return _say("What would you like me to research, sir?")

    user_name = os.getenv("USER_NAME", "Abrar").strip() or "Abrar"

    async def report() -> str:
        import urllib.parse
        import httpx

        snippets: list[str] = []
        clean_q = re.sub(
            r"^(?:i\s+want\s+you\s+to\s+|please\s+|can\s+you\s+|could\s+you\s+|fixo\s+)*"
            r"(?:research(?:\s+about)?|search\s+for|look\s+up|explain(?:\s+me)?|what\s+is|do\s+you\s+know\s+about)\s+",
            "",
            query,
            flags=re.IGNORECASE,
        ).strip(" .?!")
        clean_q = re.sub(r"\s+on\s+all\s+(?:the\s+)?platforms?$", "", clean_q, flags=re.IGNORECASE).strip()
        if re.search(r"\b(?:about\s+me|myself|my\s+profile|me)\b", clean_q, flags=re.IGNORECASE):
            clean_q = re.sub(r"\b(?:about\s+me|myself|my\s+profile|me)\b", user_name, clean_q, flags=re.IGNORECASE).strip()
        if not clean_q:
            clean_q = user_name

        async with httpx.AsyncClient(timeout=6.0, follow_redirects=True) as client:
            # 1. GitHub users & repository search (great for developers, AI models, MLX libraries, tools)
            try:
                if clean_q.lower() == user_name.lower() or "abrar" in clean_q.lower():
                    gh_u = await client.get(
                        "https://api.github.com/search/users",
                        params={"q": clean_q, "per_page": 2},
                        headers={"Accept": "application/vnd.github+json"},
                    )
                    if gh_u.status_code == 200:
                        for u in (gh_u.json().get("items") or [])[:2]:
                            login = u.get("login")
                            if login:
                                snippets.append(f"GitHub profile @{login} ({u.get('html_url')})")
                gh = await client.get(
                    "https://api.github.com/search/repositories",
                    params={"q": clean_q, "per_page": 3},
                    headers={"Accept": "application/vnd.github+json"},
                )
                if gh.status_code == 200:
                    for item in (gh.json().get("items") or [])[:3]:
                        link = item.get("html_url") or ""
                        snippets.append(
                            f"GitHub {item.get('full_name')}: {item.get('description') or 'No description'}"
                            + (f" ({link})" if link else "")
                        )
            except Exception:
                pass

            # 2. DuckDuckGo Instant Answer API
            try:
                ddg = await client.get(
                    "https://api.duckduckgo.com/",
                    params={"q": clean_q, "format": "json", "no_html": 1, "skip_disambig": 1},
                )
                if ddg.status_code == 200:
                    data = ddg.json()
                    if data.get("AbstractText"):
                        snippets.append(f"Summary: {data['AbstractText']}")
                    for topic in (data.get("RelatedTopics") or [])[:2]:
                        if isinstance(topic, dict) and topic.get("Text"):
                            snippets.append(f"Related: {topic['Text']}")
            except Exception:
                pass

            # 3. Wikipedia REST summary fallback
            if not snippets:
                try:
                    wiki_slug = urllib.parse.quote(clean_q.replace(" ", "_"))
                    wk = await client.get(
                        f"https://en.wikipedia.org/api/rest_v1/page/summary/{wiki_slug}",
                        headers={"User-Agent": "FixO/1.0"},
                    )
                    if wk.status_code == 200:
                        extract = (wk.json().get("extract") or "").strip()
                        if extract:
                            snippets.append(f"Wikipedia: {extract[:360]}")
                except Exception:
                    pass

            # A URL in the question, or a URL inside a short result, is read as text.
            # Firecrawl runs only when its key is set. A missing key uses this fetch.
            await _extend_research_evidence(client, clean_q, snippets)

        if not snippets:
            return (
                f"I searched public repositories and web indices for {clean_q!r}, sir, "
                "but found no exact match — could the name be spelled differently?"
            )

        if ctx.brain is not None and hasattr(ctx.brain, "generate"):
            evidence = "\n".join(snippet for snippet in snippets if snippet)[:4000]
            try:
                resp = await ctx.brain.generate(
                    [{"role": "user", "content": f"User query: {query}\n\nVerified search results:\n{evidence}"}],
                    system=(
                        "You are FixO, a British butler AI assistant. Answer the user's question in 1-2 concise "
                        "sentences using ONLY the verified search results. Do not invent facts or acronyms."
                    ),
                    max_tokens=160,
                )
                ans = (resp.choices[0].message.content or "").strip()
            except Exception as exc:
                log.warning("Research summary failed: %s", exc)
                ans = ""
            if ans:
                _store_research(ans)
                return ans

        _store_research(snippets[0])
        return snippets[0]

    return ActionResult(text="Looking that up now, sir.", deferred=report)


def _news(action: dict, ctx: Context) -> ActionResult:
    topic = (_target(action) or "").strip()
    if topic.lower() in {"", "latest", "latest news", "world", "world news", "all", "headlines", "latest world news"}:
        topic = ""

    async def report() -> str:
        import urllib.parse
        import xml.etree.ElementTree as ET
        import httpx

        headlines: list[str] = []
        if topic:
            rss_url = f"https://news.google.com/rss/search?q={urllib.parse.quote(topic)}&hl=en-IN&gl=IN&ceid=IN:en"
        else:
            rss_url = "https://news.google.com/rss?hl=en-IN&gl=IN&ceid=IN:en"

        async with httpx.AsyncClient(timeout=6.0, follow_redirects=True) as client:
            for url in (rss_url, "https://feeds.bbci.co.uk/news/world/rss.xml"):
                if headlines:
                    break
                try:
                    resp = await client.get(url, headers={"User-Agent": "FixO/1.0"})
                    if resp.status_code == 200 and resp.text:
                        root = ET.fromstring(resp.text)
                        for item in root.findall(".//item")[:4]:
                            title = (item.findtext("title") or "").strip()
                            # Strip trailing " - Source Name" from Google News titles for clean speech
                            title = re.sub(r"\s+-\s+[^-]+$", "", title).strip()
                            if title:
                                headlines.append(title)
                except Exception:
                    pass

        if not headlines:
            return "I could not reach the live news feed at the moment, sir."

        top_two = "; ".join(headlines[:2])
        spoken = f"Here are the top live headlines, sir: {top_two}."
        _store_research(spoken)
        return spoken

    return ActionResult(text="Fetching the latest live headlines, sir.", deferred=report)


def _opened_line(app_name: str, was_open: bool, body: str) -> str:
    """Say that the app came up only when this read is what opened it."""
    if was_open:
        return body
    return f"Opening {app_name}, sir. {body}"


def _read_failure(exc: Exception, app_name: str) -> str:
    text = str(exc).strip()
    if text:
        return text
    return f"I could not read {app_name}, sir."


def _check_calendar(action: dict, ctx: Context) -> ActionResult:
    async def report() -> str:
        import calendar_access

        # Empty after a real read and a read that never happened stay different
        # sentences. The voice may open Calendar; other callers still pass the default.
        was_open = await calendar_access.calendar_is_open()
        try:
            events = await calendar_access.get_todays_events(allow_launch=True)
        except Exception as exc:
            log.warning("Calendar read failed: %s", exc)
            return _read_failure(exc, "Calendar")
        if not events:
            return _opened_line("Calendar", was_open, "Nothing scheduled today, sir.")
        return _opened_line("Calendar", was_open, calendar_access.format_schedule_summary(events))

    return ActionResult(text="Checking the calendar, sir.", deferred=report)


def _check_mail(action: dict, ctx: Context) -> ActionResult:
    async def report() -> str:
        import mail_access

        was_open = await mail_access.mail_is_open()
        try:
            unread = await mail_access.get_unread_messages(count=10, allow_launch=True)
        except Exception as exc:
            log.warning("Mail read failed: %s", exc)
            return _read_failure(exc, "Mail")
        if not unread:
            return _opened_line("Mail", was_open, "Inbox is clear, sir.")
        # Mail stays read-only; this module never sends, moves or deletes.
        return _opened_line("Mail", was_open, mail_access.format_unread_summary(unread))

    return ActionResult(text="Checking your email, sir.", deferred=report)


def _read_note(action: dict, ctx: Context) -> ActionResult:
    async def report() -> str:
        import notes_access

        was_open = await notes_access.notes_is_open()
        title = _target(action)
        try:
            if title:
                body = await notes_access.read_note(title, allow_launch=True)
                if not body:
                    found = f"No note called {title!r}, sir."
                elif isinstance(body, dict):
                    found = body.get("body") or body.get("title") or "Notes are empty, sir."
                else:
                    found = str(body)
            else:
                notes = await notes_access.get_recent_notes(count=5, quiet=True, allow_launch=True)
                if not notes:
                    found = "Notes are empty, sir."
                else:
                    found = "\n".join(f"· {n.get('title', 'untitled')}" for n in notes)
        except Exception as exc:
            log.warning("Notes read failed: %s", exc)
            return _read_failure(exc, "Notes")
        return _opened_line("Notes", was_open, found)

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

    query = _target(action) or ctx.user_text

    async def report() -> str:
        import screen

        return await screen.describe_screen(ctx.brain, user_query=query)

    return ActionResult(text="Looking at the screen, sir.", deferred=report)


async def _firecrawl(action: dict, ctx: Context) -> ActionResult:
    from actions import firecrawl_scrape

    raw = _target(action)
    if "|||" in raw:
        url, _, prompt = raw.partition("|||")
    else:
        url, prompt = raw, ""
    res = await firecrawl_scrape(url.strip(), prompt.strip())
    return _say(res.get("confirmation") or "That scrape failed, sir.")


def _show_recent(action: dict, ctx: Context) -> ActionResult:
    from dispatch_registry import DispatchRegistry

    rows = DispatchRegistry().get_recent(5)
    if not rows:
        return _say("No recent builds on record, sir.")
    lines = [f"{r.get('project_name', 'untitled')} ({r.get('status', 'unknown')})" for r in rows]
    return ActionResult(
        text=f"{len(rows)} recent build{'s' if len(rows) != 1 else ''} on record, sir.",
        card="\n".join(lines),
    )


def _watch_builds(action: dict, ctx: Context) -> ActionResult:
    from dispatch_registry import DispatchRegistry

    rows = DispatchRegistry().get_active()
    if not rows:
        return _say("Nothing is building, sir.")
    names = ", ".join(
        f"{r.get('project_name', 'untitled')} is {r.get('status', 'unknown')}" for r in rows[:5]
    )
    return _say(f"{names}, sir.")


def _show_research(action: dict, ctx: Context) -> ActionResult:
    from memory import memories_of_type

    rows = memories_of_type("research", limit=3)
    if not rows:
        return _say("I have no recent research on file, sir.")
    body = "\n".join(r.get("content", "") for r in rows)
    return ActionResult(text="Here is the recent research, sir.", card=body)


async def _inspect_tab(action: dict, ctx: Context) -> ActionResult:
    from browser_vision import extract_active_webpage_summary

    summary = await extract_active_webpage_summary()
    if not summary or "no active browser tab" in summary.lower():
        return _say("I cannot see a browser tab, sir.")
    flat = " ".join(summary.split())
    return ActionResult(text=flat[:180], card=summary if len(summary) > 180 else "")


async def _capture_screen(action: dict, ctx: Context) -> ActionResult:
    from screen import save_screenshot_to_desktop

    res = await save_screenshot_to_desktop(_target(action))
    return _say(res.get("confirmation") or "Could not capture screenshot, sir.")


def _usage_summary() -> str:
    """Patterns table first, then the jsonl tail. Empty string when neither has rows."""
    import sqlite3
    from pathlib import Path

    try:
        from db import get_connection

        conn = get_connection()
        try:
            rows = conn.execute(
                "SELECT action_type, count FROM usage_patterns ORDER BY count DESC LIMIT 5"
            ).fetchall()
        except sqlite3.OperationalError:
            rows = []
        finally:
            conn.close()
        if rows:
            bits = [f"{r['action_type']} {r['count']}" for r in rows]
            return "Usage so far, sir: " + ", ".join(bits) + "."
    except Exception as exc:
        log.warning("Usage table unreadable: %s", exc)

    path = Path(__file__).resolve().parent / "data" / "usage_log.jsonl"
    if path.exists():
        tail = [ln for ln in path.read_text(errors="replace").splitlines()[-5:] if ln.strip()]
        if tail:
            return f"{len(tail)} recent usage records on file, sir."
    return ""


def _check_usage(action: dict, ctx: Context) -> ActionResult:
    summary = _usage_summary()
    if not summary:
        return _say("I have no usage on record, sir.")
    return _say(summary)


def _desktop_dir() -> Path:
    return Path.home() / "Desktop"


def _engine_label(name: str) -> str:
    return {
        "opencode": "OpenCode",
        "ollama": "Ollama",
        "antigravity": "Antigravity",
        "grok": "Grok",
    }.get((name or "").lower(), "The engine")


def _existing_directory(text: str) -> Optional[Path]:
    """A directory the user already named, when the request contains a real path."""
    for match in re.findall(r"(?:~|/)[^\s\"']+", text or ""):
        path = Path(match).expanduser()
        if path.is_dir():
            return path
    return None


_WORK_FOLLOWUP_RE = re.compile(
    r"\b(?:build|continue|keep working|add|change|update|implement)\b",
    re.IGNORECASE,
)


def wants_work_followup(text: str) -> bool:
    """A verb that should continue the coding session instead of opening a new folder."""
    return bool(_WORK_FOLLOWUP_RE.search(text or ""))


def _project_folder_name(prompt: str) -> str:
    """Kebab-case folder name. Same rules as actions._generate_project_name."""
    quoted = re.search(r'"([^"]+)"', prompt or "")
    if quoted:
        name = re.sub(r"[^a-zA-Z0-9\s-]", "", quoted.group(1)).strip()
        if name:
            return re.sub(r"[\s]+", "-", name.lower())

    called = re.search(r"(?:called|named)\s+(\S+(?:[-_]\S+)*)", prompt or "", re.IGNORECASE)
    if called:
        name = re.sub(r"[^a-zA-Z0-9-]", "", called.group(1))
        if len(name) > 3:
            return name.lower()

    words = re.sub(r"[^a-zA-Z0-9\s]", "", (prompt or "").lower()).split()
    skip = {
        "a", "the", "an", "me", "build", "create", "make", "for", "with", "and",
        "to", "of", "i", "want", "need", "new", "project", "directory", "called",
        "on", "desktop", "that", "application", "app", "full", "stack", "simple",
        "web", "page", "site", "named",
    }
    meaningful = [word for word in words if word not in skip and len(word) > 2][:4]
    return "-".join(meaningful) if meaningful else "jarvis-project"


def _work_subject(raw: str) -> str:
    """The request with a leading 'build' removed. Empty means there is nothing to make."""
    text = " ".join((raw or "").split())
    return re.sub(
        r"^(?:please\s+)?(?:i\s+want\s+you\s+to\s+)?(?:build|prompt(?:\s+project)?)\b[\s,.:!-]*",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()


async def _start_work(action: dict, ctx: Context) -> ActionResult:
    """
    Start OpenCode or Ollama in the background and say whether the folder exists.

    A follow-up while that session is active is handed to the same folder.
    launch_terminal returns when the terminal is open; the engine is not awaited.
    """
    from dispatch_registry import DispatchRegistry
    from work_mode import (
        available_coding_engines,
        build_task_brief,
        get_voice_session,
        named_engine,
        select_default_engine,
    )

    raw = (_target(action) or ctx.user_text).strip()
    session = get_voice_session()
    if session.active:
        if not raw:
            return _say("What should I change, sir?")
        wanted = named_engine(raw)
        if wanted and wanted != session.engine_name:
            if not available_coding_engines().get(wanted):
                return _say(f"{_engine_label(wanted)} is not installed, sir.")
            await session.start(session.project_dir or "", session.project_name, engine_name=wanted)
        launched = await session.launch_terminal(build_task_brief(raw))
        if not launched.get("success"):
            return _say(launched.get("confirmation") or "That follow-up did not start, sir.")
        label = _engine_label(session.engine_name or "")
        return _say(f"{label} is taking that on, in {session.project_name}, sir.")

    if not _work_subject(raw):
        return _say("What should I build, sir?")

    engine = select_default_engine()
    if not engine:
        return _say("No coding engine is installed, sir.")

    existing = _existing_directory(raw)
    if existing is not None:
        directory = existing
        created = False
    else:
        directory = _desktop_dir() / _project_folder_name(raw)
        created = True
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            log.warning("Project folder was not created: %s", exc)
            return _say("The project folder was not created, sir.")
    if not directory.is_dir():
        return _say("The project folder was not created, sir.")

    registry = DispatchRegistry()
    dispatch_id = 0
    try:
        dispatch_id = int(registry.register(directory.name, str(directory), raw) or 0)
        await session.start(str(directory), directory.name, engine_name=engine)
        launched = await session.launch_terminal(build_task_brief(raw))
    except Exception as exc:
        log.warning("Work session did not start: %s", exc)
        if dispatch_id:
            registry.update_status(dispatch_id, "failed")
        try:
            await session.stop()
        except Exception:
            pass
        if created:
            try:
                directory.rmdir()
            except Exception:
                pass
        return _say("The build did not start, sir.")

    if not directory.is_dir() or not launched.get("success"):
        if dispatch_id:
            registry.update_status(dispatch_id, "failed")
        try:
            await session.stop()
        except Exception:
            pass
        if created and not directory.is_dir():
            return _say("The project folder was not created, sir.")
        return _say(launched.get("confirmation") or "The build did not start, sir.")

    row = registry.get(dispatch_id) if dispatch_id else None
    if row and row.get("status") in {"failed", "timeout"}:
        return _say("The build did not start, sir.")
    if dispatch_id:
        registry.update_status(dispatch_id, "building")

    where = (
        f"in {directory.name} on the Desktop, sir."
        if directory.parent == _desktop_dir()
        else f"in {directory.name}, sir."
    )
    return _say(f"{_engine_label(engine)} is on it, {where}")


def _screen_context(ctx: Context) -> str:
    """What a screen, tab, or screen pilot read already said in this turn."""
    held = ctx.step_context or {}
    return (
        held.get("describe_screen")
        or held.get("screen_guide")
        or held.get("screen_point")
        or held.get("read_tab")
        or held.get("inspect_tab")
        or ""
    )


def _browser_missing(exc: Exception) -> ActionResult:
    log.warning("Browser action failed: %s", exc)
    return _say("The browser agent is not available, sir.")


async def _browser_navigate(action: dict, ctx: Context) -> ActionResult:
    from browser_agent import navigate

    try:
        return _say(await navigate(_target(action)))
    except Exception as exc:
        return _browser_missing(exc)


async def _browser_click(action: dict, ctx: Context) -> ActionResult:
    from browser_agent import click_element, smart_click

    label = _target(action)
    try:
        spoken = await click_element(label, context_text=_screen_context(ctx), brain=ctx.brain)
        if "could not find" in spoken.lower():
            smart_spoken = await smart_click(label, user_goal=ctx.user_text or _screen_context(ctx))
            if "could not find" not in smart_spoken.lower():
                spoken = smart_spoken
    except Exception as exc:
        return _browser_missing(exc)
    if "will not place the order" in spoken.lower():
        return ActionResult(
            text=spoken,
            ask="confirm",
            confirm_action="browser_click",
            confirm_target=label,
        )
    return _say(spoken)


async def _browser_fill(action: dict, ctx: Context) -> ActionResult:
    from browser_agent import fill_field

    parts = _split(_target(action))
    hint = parts[0] if parts else ""
    value = parts[1] if len(parts) > 1 else ""
    try:
        return _say(await fill_field(hint, value))
    except Exception as exc:
        return _browser_missing(exc)


async def _browser_scroll(action: dict, ctx: Context) -> ActionResult:
    from browser_agent import scroll_page

    direction = (_target(action) or "down").split()[0].lower()
    try:
        return _say(await scroll_page(direction))
    except Exception as exc:
        return _browser_missing(exc)


async def _browser_elements(action: dict, ctx: Context) -> ActionResult:
    from browser_agent import get_page_elements

    kind = (_target(action) or "links").split()[0].lower()
    try:
        rows = await get_page_elements(kind)
    except Exception as exc:
        return _browser_missing(exc)
    if not rows:
        return _say("I cannot see any of those on the page, sir.")
    names = ", ".join(str(row.get("text") or "").strip() for row in rows[:5] if row.get("text"))
    return _say(f"I can see {names}, sir.")


async def _browser_price(action: dict, ctx: Context) -> ActionResult:
    from browser_agent import extract_price

    try:
        price = await extract_price(_target(action))
    except Exception as exc:
        return _browser_missing(exc)
    if not price:
        return _say("I cannot see a price on this page, sir.")
    return _say(f"The price on this page is {price}, sir.")


async def _browser_screenshot(action: dict, ctx: Context) -> ActionResult:
    from browser_agent import take_page_screenshot

    try:
        image = await take_page_screenshot()
    except Exception as exc:
        return _browser_missing(exc)
    if not image:
        return _say("I could not photograph this page, sir.")
    return ActionResult(text="Saved a shot of this page, sir.", card=image)


def _watch_request(target: str) -> tuple[str, str, str, Optional[float]]:
    from price_watch import parse_amount

    parts = [part.strip() for part in (target or "").split("|||")]
    if len(parts) >= 3 and parts[2].lower() in {"below", "above", "any_change"}:
        amount = parse_amount(parts[3]) if len(parts) > 3 else None
        return parts[0], parts[1] or parts[0], parts[2].lower(), amount
    url_match = re.search(r"https?://\S+", target or "")
    url = url_match.group(0).rstrip(".,)") if url_match else ""
    lowered = (target or "").lower()
    if "above" in lowered:
        condition = "above"
    elif "any change" in lowered or "changes" in lowered:
        condition = "any_change"
    else:
        condition = "below"
    label = re.sub(r"https?://\S+", "", target or "").strip(" .,") or "that page"
    amount = None if condition == "any_change" else parse_amount(target)
    return url, label[:80], condition, amount


async def _watch_price(action: dict, ctx: Context) -> ActionResult:
    from price_watch import add_watch

    url, label, condition, threshold = _watch_request(_target(action) or ctx.user_text)
    if not url:
        return _say("Which page should I watch, sir?")
    return _say(await add_watch(url, label, condition, threshold))


async def _list_watches(action: dict, ctx: Context) -> ActionResult:
    from price_watch import list_watches

    return _say(await list_watches())


async def _remove_watch(action: dict, ctx: Context) -> ActionResult:
    from price_watch import remove_watch

    return _say(await remove_watch(_target(action) or ctx.user_text))


async def _show_errors(action: dict, ctx: Context) -> ActionResult:
    from work_mode import get_voice_session

    output = get_voice_session().last_output.strip()
    if not output:
        return _say("There is no build output on record, sir.")
    if ctx.brain is not None and hasattr(ctx.brain, "generate"):
        try:
            resp = await ctx.brain.generate(
                [{
                    "role": "user",
                    "content": f"Build output:\n{output[-2000:]}\n\nSummarise only the errors and warnings.",
                }],
                system=(
                    "You are FixO. In one or two sentences, name only the errors and warnings "
                    "in this output. Do not invent a line that is not there."
                ),
                max_tokens=80,
                timeout=6.0,
            )
            ans = (resp.choices[0].message.content or "").strip()
            if ans:
                return _say(ans)
        except Exception as exc:
            log.warning("Build error summary failed: %s", exc)
    lines = [
        line.strip()
        for line in output.splitlines()
        if re.search(r"error|warning|traceback|failed", line, re.IGNORECASE)
    ]
    if not lines:
        return _say("I see no errors in the last build, sir.")
    return _say("I can see errors in the last build, sir. " + "; ".join(lines[:2]) + ".")


async def _show_build_output(action: dict, ctx: Context) -> ActionResult:
    from work_mode import get_voice_session

    lines = [line.strip() for line in get_voice_session().last_output.splitlines() if line.strip()]
    if not lines:
        return _say("There is no build output on record, sir.")
    tail = " ".join(lines[-5:])
    return _say(f"The last of the build says: {tail[:240]}, sir.")


async def _run_tests(action: dict, ctx: Context) -> ActionResult:
    from work_mode import get_voice_session, run_project_checks

    session = get_voice_session()
    if not session.active or not session.project_dir:
        return _say("There is no project open, sir.")
    return _say(await run_project_checks(session.project_dir))


_PAYMENT_STEP = re.compile(
    r"\b(?:place\s+order|confirm\s+purchase|confirm\s+order|pay\s+now|"
    r"complete\s+purchase|complete\s+order)\b",
    re.IGNORECASE,
)


async def _execute_task(action: dict, ctx: Context) -> ActionResult:
    """Coordinate multi-step browser tasks using Jev System One or task planner with financial safety gating."""
    goal = _target(action) or ctx.user_text
    if not goal:
        return _say("What task would you like me to execute, sir?")

    if ctx.brain is not None and hasattr(ctx.brain, "generate"):
        system_prompt = (
            "You are a browser task planner for FixO, a British butler assistant. "
            "Decompose the user goal into a JSON array of actions (at most 5 steps). "
            "Allowed actions: BROWSER_NAVIGATE, BROWSER_CLICK, BROWSER_FILL, BROWSER_SCROLL, BROWSER_PRICE. "
            "Reply ONLY with a valid JSON array of objects with keys 'action' and 'target'."
        )
        try:
            resp = await ctx.brain.generate(
                [{"role": "user", "content": f"Task: {goal}"}],
                system=system_prompt,
                max_tokens=200,
                timeout=6.0,
            )
            plan_text = (resp.choices[0].message.content or "").strip()
            safe, payment_target = _parse_task_plan(plan_text)
            if safe or payment_target:
                if payment_target:
                    return ActionResult(
                        text="I can get you to the checkout page, sir, but I will not place the order until you say so. Shall I proceed?",
                        ask="confirm",
                        confirm_action="browser_click",
                        confirm_target=payment_target,
                        plan=safe,
                    )
                return ActionResult(text="Starting that task, sir.", plan=safe)
        except Exception as exc:
            log.warning("Task planning with brain failed: %s", exc)

    from browser_agent import execute_browser_goal

    try:
        outcome = await execute_browser_goal(goal)
    except Exception as exc:
        log.warning("execute_browser_goal failed: %s", exc)
        outcome = f"I could not complete that task, sir: {exc}"

    if "will not place the order" in outcome.lower() or "paused" in outcome.lower() or "confirmation" in outcome.lower():
        return ActionResult(
            text=outcome,
            ask="confirm",
            confirm_action="browser_click",
            confirm_target=goal,
        )
    return _say(outcome)


def _parse_task_plan(raw: str) -> tuple[list[dict], str]:
    """Known actions up to, and not including, a payment click."""
    import json

    text = (raw or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    try:
        parsed = json.loads(text)
    except Exception:
        return [], ""
    if not isinstance(parsed, list):
        return [], ""
    allowed = set(HANDLERS) | {
        "browser_navigate", "browser_click", "browser_fill", "browser_scroll",
        "browser_elements", "browser_price", "browser_screenshot",
        "watch_price", "list_watches", "remove_watch", "execute_task",
        "show_errors", "show_build_output", "run_tests",
        "screen_guide", "screen_point", "screen_click", "screen_type",
    }
    safe: list[dict] = []
    for item in parsed[:5]:
        if not isinstance(item, dict):
            continue
        name = str(item.get("action") or "").strip().lower()
        target = str(item.get("target") or "").strip()
        if name not in allowed or name == "execute_task":
            continue
        if _PAYMENT_STEP.search(target) or _PAYMENT_STEP.search(name):
            return safe, target or "Place order"
        safe.append({"action": name, "target": target})
    return safe, ""


async def _screen_guide(action: dict, ctx: Context) -> ActionResult:
    from screen_pilot import guide_on_screen

    target = _target(action) or ctx.user_text
    spoken = await guide_on_screen(target, brain=ctx.brain, context_text=_screen_context(ctx))
    return _say(spoken)


async def _screen_point(action: dict, ctx: Context) -> ActionResult:
    from screen_pilot import point_cursor_to

    target = _target(action) or ctx.user_text
    spoken = await point_cursor_to(target, brain=ctx.brain, context_text=_screen_context(ctx))
    return _say(spoken)


async def _screen_click(action: dict, ctx: Context) -> ActionResult:
    from screen_pilot import click_on_screen
    from app.core import goals

    target = _target(action) or ctx.user_text
    goal = None
    pending: dict = {}
    try:
        goal = goals.active_goal()
        if goal and goal.get("pending_json"):
            pending = json.loads(goal["pending_json"])
    except Exception as exc:
        log.warning("Screen click confirm lookup skipped: %s", exc)

    said = " ".join((ctx.user_text or "").lower().split()).rstrip(".!?")
    confirmed = bool(
        goal is not None
        and goal.get("status") == "waiting_confirm"
        and pending.get("action") == "screen_click"
        and said in _CONFIRM_WORDS
    )
    if confirmed:
        target = pending.get("target") or target

    spoken, needs_confirm, resolved_label = await click_on_screen(
        target,
        brain=ctx.brain,
        context_text=_screen_context(ctx),
        confirmed=confirmed,
    )
    if needs_confirm:
        return ActionResult(
            text=spoken,
            ask="confirm",
            confirm_action="screen_click",
            confirm_target=resolved_label,
        )
    return _say(spoken)


async def _screen_type(action: dict, ctx: Context) -> ActionResult:
    from screen_pilot import type_on_screen

    parts = _split(_target(action))
    if len(parts) >= 2:
        field_hint, value = parts[0], parts[1]
    else:
        field_hint, value = "", parts[0] if parts else ""
    spoken = await type_on_screen(field_hint, value, brain=ctx.brain)
    return _say(spoken)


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
    "terminal": _open_terminal,
    "open_folder": _open_folder,
    "maps": _maps,
    "flights": _flights,
    "check_calendar": _check_calendar,
    "schedule": _schedule_event,
    "schedule_event": _schedule_event,
    "calendar_schedule": _schedule_event,
    "delete_event": _delete_event,
    "remove_event": _delete_event,
    "cancel_event": _delete_event,
    "unschedule": _delete_event,
    "check_mail": _check_mail,
    "read_note": _read_note,
    "create_note": _create_note,
    "add_note": _create_note,
    "create_file": _create_file,
    "create_html": _create_file,
    "delete_file": _delete_file,
    "remove_file": _delete_file,
    "lookup": _research,
    "web_lookup": _research,
    "news": _news,
    "headlines": _news,
    "describe_screen": _describe_screen,
    "weather": _weather,
    "browse": _browse,
    "whatsapp": _whatsapp,
    "check_dispatch": _check_dispatch,
    "research": _research,
    "firecrawl": _firecrawl,
    "show_recent": _show_recent,
    "watch": _watch_builds,
    "show_research": _show_research,
    "inspect_tab": _inspect_tab,
    "screen": _capture_screen,
    "check_usage": _check_usage,
    "build": _start_work,
    "prompt_project": _start_work,
    "browser_navigate": _browser_navigate,
    "browser_click": _browser_click,
    "browser_fill": _browser_fill,
    "browser_scroll": _browser_scroll,
    "browser_elements": _browser_elements,
    "browser_price": _browser_price,
    "browser_screenshot": _browser_screenshot,
    "read_tab": _inspect_tab,
    "watch_price": _watch_price,
    "list_watches": _list_watches,
    "remove_watch": _remove_watch,
    "show_errors": _show_errors,
    "show_build_output": _show_build_output,
    "run_tests": _run_tests,
    "execute_task": _execute_task,
    "screen_guide": _screen_guide,
    "screen_point": _screen_point,
    "screen_click": _screen_click,
    "screen_type": _screen_type,
}

UNWIRED: dict[str, str] = {}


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


_MULTILINE_ACTIONS = {"create_note", "add_note", "create_file", "create_html"}

_TAG_RE = re.compile(r"\[ACTION:([A-Z0-9_]+)\]\s*(.*?)(?=\s*\[ACTION:|\Z)",
                     re.IGNORECASE | re.DOTALL)

# Matches `[ACTION:NAME args]`, `[ ACTION:NAME key="val" ]`, or `[ACTION:NAME:args]`
# where the model placed the arguments inside the closing square bracket instead of after it.
_IN_BRACKET_ARGS_RE = re.compile(
    r"\[\s*(?:ACTION|action)\s*[:：]\s*([A-Za-z0-9_]+)(?:\s+([^\]]+?)|\s*[:：]\s*([^\]]+?))\s*\]"
)

# A bracket that is trying to be a directive: `[SIR, ACTION:OPEN_TERMINAL]`,
# `[QUERY:WEATHER_DUBAI]`, `[INFO]`. llama3.1:8b produces all three shapes; the
# strict _TAG_RE above matches none of them, so without this a requested action
# is dropped silently and the invented bracket is read out loud to the user.
_BRACKET_DIRECTIVE_RE = re.compile(
    r"\[\s*(?:[A-Za-z][A-Za-z0-9_ ]*,\s*)?([A-Za-z][A-Za-z0-9_]*)\s*[:：]\s*([A-Za-z0-9_]+)\s*\]"
    r"|\[\s*([A-Z][A-Z0-9_]{2,})\s*\]"
)


def _action_vocabulary() -> set[str]:
    """Names that can actually be fired, so a near-miss is never executed."""
    try:
        from gev_bridge import contract as _gev_contract

        if hasattr(_gev_contract, "ensure_loaded"):
            _gev_contract.ensure_loaded()
        actions_dict = getattr(_gev_contract, "actions", None) or (
            _gev_contract.get("actions", {}) if isinstance(_gev_contract, dict) else {}
        )
        gev_names = {str(k).lower() for k in actions_dict}
    except Exception:
        gev_names = set()
    gev_legacy = {"gev_fly", "gev_track", "gev_sensor", "gev_view", "gev_reset", "gev_layer"}
    return (set(HANDLERS) | set(UNWIRED) | gev_names | gev_legacy | {"sleep", "wake", "action"})


def _normalize_in_bracket_args(text: str, vocab: Optional[set[str]] = None) -> str:
    """Convert `[ACTION:NAME args]` into `[ACTION:NAME] args` when NAME is in the vocabulary."""
    if not text:
        return text or ""
    vocab = vocab if vocab is not None else _action_vocabulary()

    def _sub_in(m: re.Match) -> str:
        name = (m.group(1) or "").upper()
        args = (m.group(2) or m.group(3) or "").strip()
        if name.lower() in vocab:
            return f"[ACTION:{name}] {args}" if args else f"[ACTION:{name}]"
        return m.group(0)

    return _IN_BRACKET_ARGS_RE.sub(_sub_in, text)


def repair_tags(text: str) -> str:
    """
    Normalise directive brackets onto the strict `[ACTION:NAME]` grammar.

    Only a genuine `ACTION:` whose name is in the vocabulary survives. A model
    inventing `[QUERY:WEATHER_DUBAI]` is showing intent, not a callable action,
    and executing a guess is worse than not executing it — so unknown brackets
    are removed from the prose rather than run.
    """
    if not text:
        return text or ""
    vocab = _action_vocabulary()
    normalized = _normalize_in_bracket_args(text, vocab)

    def _sub(match: re.Match) -> str:
        verb = (match.group(1) or match.group(3) or "").upper()
        name = (match.group(2) or verb).upper()
        if verb == "ACTION" and name.lower() in vocab:
            return f"[ACTION:{name}]"
        return ""

    return _BRACKET_DIRECTIVE_RE.sub(_sub, normalized)


def extract_tags(text: str) -> list[dict]:
    """
    Pull `[ACTION:NAME] target` pairs out of a reply, in order.

    Repairs malformed brackets first, then drops any name the dispatcher cannot
    run. A repaired tag deliberately carries no target: the text that follows
    `[SIR, ACTION:OPEN_TERMINAL] I shall open it, sir.` is the butler's sentence,
    not a command line, and handing it to Terminal is exactly how a friendly
    reply becomes a `command not found`.
    """
    vocab = _action_vocabulary()
    in_bracket_norm = _normalize_in_bracket_args(text or "", vocab)
    repaired = repair_tags(text) or ""
    # Names that were already well-formed (including `[ACTION:NAME args]`) keep their `target` semantics.
    strict = {m.group(1).lower() for m in _TAG_RE.finditer(in_bracket_norm)}
    out = []
    seen: set[tuple[str, str]] = set()
    for match in _TAG_RE.finditer(repaired):
        name = match.group(1).lower()
        if name not in vocab:
            continue
        raw_target = match.group(2) if name in strict else ""
        if name in _MULTILINE_ACTIONS:
            target = raw_target.strip()
        else:
            target = raw_target.splitlines()[0].strip() if raw_target else ""
        if name in {"browse", "flights", "lookup", "web_lookup", "news", "headlines", "weather", "maps", "open_app", "close_app"}:
            target = _clean_query_target(target)
        dedup_key = (name, target.lower())
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        out.append({
            "action": name,
            "target": target,
        })
    return out


def strip_tags(text: str) -> str:
    """Remove the tags and their trailing arguments so nothing reads `[ACTION WEATHER]` or raw targets to the user."""
    if not text:
        return ""
    repaired = repair_tags(text) or ""

    def _strip_one(m: re.Match) -> str:
        name = m.group(1).lower()
        raw_target = m.group(2) or ""
        if name in _MULTILINE_ACTIONS:
            return ""
        lines = raw_target.splitlines()
        if len(lines) > 1:
            return "\n".join(lines[1:])
        return ""

    cleaned = _TAG_RE.sub(_strip_one, repaired)
    # Also strip any leftover `[ ACTION:... ]` brackets that were not in vocab
    cleaned = re.sub(r"\[\s*(?:ACTION|TOOL|EXEC)\b[^\]]*\]", "", cleaned, flags=re.IGNORECASE)
    # Ensure adjacent sentences separated by a stripped tag or newline have a space after punctuation
    cleaned = re.sub(r"([.!?])([A-Z])", r"\1 \2", cleaned)
    return cleaned.strip()


_KNOWN_APPS = (
    "spotify", "safari", "chrome", "google chrome", "brave", "firefox",
    "terminal", "iterm", "calendar", "notes", "mail", "messages",
    "calculator", "finder", "slack", "discord", "notion", "telegram",
    "vscode", "visual studio code", "cursor", "music", "apple music",
    "whatsapp",
)


def fast_intent(text: str, regex_only: bool = False) -> Optional[dict]:
    """
    Tier-0 deterministic regex matcher (+ Tier-0.5 Jev/Laya router when regex_only=False)
    for macOS/system commands.
    """
    raw = (text or "").strip()
    if not raw:
        return None
    t = " ".join(raw.lower().split()).rstrip(".!?")

    # 1. Close / Exit / Quit App ("exit whatsapp", "close safari", "quit spotify")
    # Evaluated before specific app handlers so "exit whatsapp" never opens contact search
    m_close = re.match(
        r"^(?:please\s+|can\s+you\s+|i\s+want\s+you\s+to\s+)?(?:close|quit|exit)\s+(?:the\s+)?([a-z0-9' ]+?)(?:\s+app(?:lication)?)?$",
        t,
    )
    if m_close:
        app_cand = m_close.group(1).strip()
        if app_cand in ("what's app", "whats app", "whatsapp"):
            return {"action": "close_app", "target": "whatsapp"}
        if app_cand in _KNOWN_APPS:
            return {"action": "close_app", "target": app_cand}

    # 2. Screen Pilot Guidance & Cursor Pointing ("move cursor to whatsapp", "point my cursor to...")
    if re.search(
        r"\b(?:where\s+(?:should|do)\s+i\s+click|what\s+should\s+i\s+click|guide\s+me(?:\s+on\s+(?:this\s+|my\s+)?screen)?|show\s+me\s+where\s+to\s+click)\b",
        t,
    ):
        return {"action": "screen_guide", "target": raw}
    m_point = re.match(
        r"^(?:(?:i\s+(?:want|wanted|would\s+like)\s+(?:you\s+)?(?:to\s+)?|please\s+|can\s+you\s+|could\s+you\s+|would\s+you\s+)?(?:please\s+)?)"
        r"(?:point(?:\s+my\s+cursor)?\s+(?:to|at)|move\s*[,]?\s*(?:my\s+)?(?:cursor|mouse(?:\s+pointer)?)\s+(?:to|on|over|at)|(?:my\s+)?(?:cursor|mouse)\s+(?:to|on|over|at))\s+(.+)$",
        t,
    )
    if m_point:
        return {"action": "screen_point", "target": m_point.group(1).strip()}
    m_scr_click = re.match(
        r"^(?:please\s+|can\s+you\s+)?click\s+(?:on\s+|the\s+)?(.+?)\s+on\s+(?:my\s+|the\s+)?screen$",
        t,
    )
    if m_scr_click:
        return {"action": "screen_click", "target": m_scr_click.group(1).strip()}

    # 3. File Deletion ("delete dashboard.html", "delete dashboard.hdm and file", "remove that file")
    # Evaluated before calendar delete so files are never routed to delete_event
    if (
        re.search(r"\b(?:delete|remove|trash|unlink|erase)\b.*\b(?:file|files|\.html|\.py|\.txt|\.json|\.md|dashboard|desktop)\b", t)
        or re.search(r"\b(?:delete|remove|trash)\s+(?:the\s+|that\s+|this\s+)?([a-zA-Z0-9_\-\.]+\.[a-zA-Z0-9]+)\b", t)
    ):
        return {"action": "delete_file", "target": raw}

    # 4. WhatsApp ("open whatsapp and search for Abrar", "open whatsapp", "message Abrar on whatsapp")
    # Only route to WhatsApp when the intent is explicitly messaging, chatting, or opening the application
    if "whatsapp" in t or "what's app" in t or "whats app" in t:
        is_open_or_msg = (
            re.search(r"\b(?:open|launch|start)\s+(?:the\s+)?(?:whatsapp|what'?s app|whats app)\b", t)
            or re.search(r"\b(?:message|chat|text|send|contact)\b", t)
            or re.search(r"\b(?:search\s+for|find)\b", t)
        )
        if is_open_or_msg:
            m = re.search(r"(?:search\s+for|find|message|chat\s+with|text|to)\s+([a-z0-9_ +.-]+)$", t)
            contact = m.group(1).strip() if m else ""
            if contact.lower() in ("abraar", "abrar", "abrah"):
                contact = "Abrar"
            elif contact:
                contact = contact.title()
            return {"action": "whatsapp", "target": contact}

    # 5. Interactive HTML / File creation ("create a html file...", "make an interactive html page...")
    if re.search(r"\b(?:create|make|write|generate|build)\b.*\b(?:html\s+(?:file|page|presentation|overview)|interactive\s+html)\b", t) or (
        "html" in t and any(k in t for k in ("create", "make", "generate", "explain"))
    ):
        return {"action": "create_file", "target": raw}

    # 6. Screen / Vision ("can you see the screen", "look on the screen and tell me...")
    if re.search(r"\b(?:see|look\s+(?:at|on)|describe|what(?:'s|\s+is)\s+on|read|analyze|check)\b.*\b(?:screen|display)\b", t):
        return {"action": "describe_screen", "target": raw}

    # 4. Weather ("give me the latest detail of the weather", "what's the weather in London")
    # Guard against GEV STT near-miss "Rain, the traffic overhead"
    if re.search(r"\b(?:weather|temperature|forecast|rain(?:ing)?)\b", t) and "traffic overhead" not in t:
        m = re.search(r"\b(?:in|for|at)\s+([a-zA-Z\s]{2,30})$", t)
        loc = m.group(1).strip() if m else ""
        return {"action": "weather", "target": loc}

    # 4b. Live News / Headlines ("tell me all the latest news", "what is the latest world news")
    if re.search(r"\b(?:latest|world|current|breaking|top|today'?s)\s+(?:world\s+|global\s+)?(?:news|headlines)\b", t) or re.search(
        r"\b(?:tell\s+me|what\s+are|fetch|get|give\s+me)\s+(?:all\s+)?(?:the\s+)?(?:latest\s+)?(?:news|headlines)\b", t
    ):
        m_topic = re.search(r"\b(?:news|headlines)\s+(?:about|on|for)\s+([a-zA-Z0-9\s]{2,40})$", t)
        return {"action": "news", "target": m_topic.group(1).strip() if m_topic else ""}

    # 4c. Research / Lookup ("I want you to research about me on all the platform", "look up laya-mlx")
    m_res = re.match(
        r"^(?:i\s+want\s+you\s+to\s+|please\s+|can\s+you\s+|could\s+you\s+)?(?:research(?:\s+about)?|look\s+up)\s+(.+)$",
        t,
    )
    if m_res:
        looked = m_res.group(1).strip()
        # "Look up flights" is a flight search. Research is for a subject.
        if re.fullmatch(r"(?:the\s+|a\s+|some\s+)?flights?", looked, flags=re.IGNORECASE):
            return {"action": "flights", "target": ""}
        return {"action": "lookup", "target": looked}

    # 4d. Flights ("search from Hemad Nagar to Ahmedabad flight", "find best flights from Bombay to Delhi")
    if re.search(r"\bflights?\b", t) and re.search(r"\b(?:search|find|book|check|from|to|look\s*up|mukashup)\b", t) and not any(
        g in t for g in ("globe", "god's eye", "gods eye", "layer", "overhead", "track", "turn off", "turn on", "show", "hide")
    ):
        m_fl = re.search(r"\b((?:from\s+)?[a-zA-Z ]+?\s+to\s+[a-zA-Z ]+?)(?:\s+flights?|\s+best\s+flights?|$)", t)
        fl_target = m_fl.group(1).strip() if m_fl else raw
        fl_target = re.sub(r"^(?:i\s+want\s+you\s+to\s+|please\s+|can\s+you\s+)?(?:search|find|check|book|look\s*up|mukashup|muka\s*shop)\s+(?:for\s+)?(?:the\s+)?(?:best\s+)?", "", fl_target, flags=re.I).strip()
        fl_target = re.sub(r"\b(?:the\s+)?flights?\b", "", fl_target, flags=re.I).strip(" ,.")
        return {"action": "flights", "target": fl_target or ""}

    # 5. Calendar Delete vs Schedule vs Check / Mail / Tasks
    # Check delete/remove/cancel FIRST so "delete that scheduled meeting" never hits "schedule"
    if re.search(r"\b(?:delete|remove|cancel|clear|unschedule|drop)\b.*\b(?:meeting|meetings|event|events|appointment|appointments|calendar|schedule|scheduled)\b", t):
        return {"action": "delete_event", "target": raw}
    if re.search(r"\b(?:schedule|book|create|add|set\s+up)\b.*\b(?:meeting|event|appointment|calendar|call)\b", t):
        return {"action": "schedule", "target": raw}
    if re.search(r"\b(?:check|what(?:'s|\s+is)\s+on|read|show)\b.*\b(?:calendar|schedule|meetings|events)\b", t):
        return {"action": "check_calendar", "target": ""}
    if re.search(r"\b(?:check|read|any|show)\b.*\b(?:unread\s+)?(?:mail|emails?|inbox)\b", t):
        return {"action": "check_mail", "target": ""}
    if re.search(r"\b(?:check|list|show|what\s+are)\b.*\b(?:open\s+)?(?:tasks?|to-?do\s*list|todos?)\b", t):
        return {"action": "check_tasks", "target": ""}

    # 6. Spotify / Music controls
    if re.search(r"^(?:please\s+)?(?:pause|stop)\s+(?:the\s+)?(?:music|spotify|song|playback)$", t):
        return {"action": "spotify", "target": "pause"}
    if re.search(r"^(?:please\s+)?(?:resume|unpause|continue)\s+(?:the\s+)?(?:music|spotify|song|playback)$", t):
        return {"action": "spotify", "target": "resume"}
    if re.search(r"^(?:please\s+)?(?:next|skip)\s+(?:track|song)(?:\s+on\s+spotify)?$", t):
        return {"action": "spotify", "target": "next"}
    m_play = re.match(r"^(?:please\s+)?play\s+(.+?)\s+on\s+spotify$", t)
    if m_play:
        return {"action": "spotify", "target": f"play ||| {m_play.group(1).strip()}"}

    # 7. Direct Open / Close App ("open safari", "close spotify")
    m_open = re.match(r"^(?:please\s+|can\s+you\s+|i\s+want\s+you\s+to\s+)?(?:open|launch|start)\s+(?:the\s+)?([a-z0-9 ]+?)(?:\s+app(?:lication)?)?$", t)
    if m_open and m_open.group(1).strip() in _KNOWN_APPS:
        return {"action": "open_app", "target": m_open.group(1).strip()}

    m_close = re.match(r"^(?:please\s+|can\s+you\s+|i\s+want\s+you\s+to\s+)?(?:close|quit|exit)\s+(?:the\s+)?([a-z0-9 ]+?)(?:\s+app(?:lication)?)?$", t)
    if m_close and m_close.group(1).strip() in _KNOWN_APPS:
        return {"action": "close_app", "target": m_close.group(1).strip()}

    # Browser, watches, and the open project's tests. Specific shapes only.
    m_click = re.match(r"^(?:please\s+)?click\s+(.+)$", t)
    if m_click:
        return {"action": "browser_click", "target": m_click.group(1).strip()}
    if re.match(r"^(?:please\s+)?scroll\s+(down|up|top|bottom)$", t):
        return {"action": "browser_scroll", "target": t.split()[-1]}
    if re.search(r"\b(?:what am i watching|show my price alerts|price alerts)\b", t):
        return {"action": "list_watches", "target": ""}
    if re.search(r"^(?:please\s+)?(?:run|start)\s+(?:my\s+|the\s+)?(?:tests|test suite|pytest)$", t):
        return {"action": "run_tests", "target": ""}
    if re.search(r"\b(?:show|read)\b.*\bbuild errors\b", t):
        return {"action": "show_errors", "target": ""}
    if re.search(r"\b(?:show|read)\b.*\bbuild output\b", t):
        return {"action": "show_build_output", "target": ""}

    # 8. Tier-0.5: Unified Jev System One router with Laya-MLX local failover
    if not regex_only:
        try:
            from decision_router import classify_intent_sync
            from gev_bridge import is_gev_action
            hit = classify_intent_sync(raw)
            if hit and not is_gev_action(hit.get("action", "")):
                return hit
        except Exception:
            pass

    return None


_CAPABILITY_HINTS = (
    "calendar", "calender", "calandar", "meetings", "meeting", "appointment", "events", "schedule",
    "mail", "email", "emails", "inbox", "unread",
    "task", "todo", "to-do", "to do",
    "note", "notes", "remember", "remind",
    "weather", "temperature", "forecast", "rain", "raining",
    "news", "headlines", "research", "lookup", "search",
    "screen", "display", "monitor", "screenshot",
    "terminal", "finder", "spotify", "safari", "chrome", "brave", "calculator", "whatsapp",
    "music", "song", "playback", "playlist", "play", "pause", "resume", "unpause",
    "open", "launch", "close", "quit",
    "flights", "flight", "map", "maps", "directions",
    "create", "make", "write", "generate", "add", "delete", "remove", "cancel", "complete",
    "show", "list",
    "buy", "purchase", "click", "scroll", "price", "watch",
    "cursor", "point", "guide",
)


def _capability_words() -> frozenset[str]:
    """
    The hand-written hints plus every word an action is named after.

    Without this, "research quantum" was refused its own [ACTION:RESEARCH] —
    a false negative that silently turns a working capability into small talk.
    """
    words = set(_CAPABILITY_HINTS)
    for name in set(HANDLERS) | set(UNWIRED):
        for part in name.split("_"):
            if len(part) >= 4:
                words.add(part)
    return frozenset(words)


_CLAUSE_SPLIT = re.compile(
    r"\s*;\s*|\s+and then\s+|\s+after that\s+|\s+and\s+|\s+then\s+",
    re.IGNORECASE,
)

# One family per clause, first match wins. Apps are last so "check mail" stays mail.
_CLAUSE_FAMILIES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("whatsapp", re.compile(r"\b(?:whatsapp|what'?s app)\b", re.IGNORECASE)),
    ("flights", re.compile(r"\bflights?\b", re.IGNORECASE)),
    ("screen", re.compile(r"\b(?:screen|display|screenshot|cursor|guide)\b", re.IGNORECASE)),
    ("browser", re.compile(r"\b(?:click|scroll|fill)\b", re.IGNORECASE)),
    ("news", re.compile(r"\b(?:news|headlines)\b", re.IGNORECASE)),
    ("research", re.compile(r"\b(?:research|look\s+up|lookup)\b", re.IGNORECASE)),
    ("calendar", re.compile(r"\b(?:calendar|calender|meetings?|appointments?|schedule)\b", re.IGNORECASE)),
    ("mail", re.compile(r"\b(?:e-?mails?|inbox|unread)\b|\bmail\b", re.IGNORECASE)),
    ("tasks", re.compile(r"\b(?:tasks?|to-?dos?|todos?)\b", re.IGNORECASE)),
    ("notes", re.compile(r"\bnotes?\b", re.IGNORECASE)),
    ("music", re.compile(r"\b(?:spotify|playlist)\b|\b(?:play|pause|resume)\b.+\b(?:music|song)\b", re.IGNORECASE)),
    ("browser", re.compile(r"\b(?:browser|website|safari|chrome)\b|\bbrowse\b", re.IGNORECASE)),
    ("files", re.compile(r"\b(?:\.html|html file|folder)\b", re.IGNORECASE)),
)


def _clause_family(clause: str) -> str:
    """Which kind of work one side of a sentence is. Empty when it is not a job."""
    text = " ".join((clause or "").split()).strip(" .")
    if not text:
        return ""
    # The ear hears "Frame the traffic overhead" as "Rain, the traffic overhead".
    # That clause is the globe, and it must not become a weather request.
    if "traffic overhead" in text.lower():
        return "globe"
    if re.search(r"\b(?:weather|forecast|temperature|raining|rain)\b", text, re.IGNORECASE):
        return "weather"
    try:
        from gev_bridge import fast_intent as globe_fast_intent

        if globe_fast_intent(text):
            return "globe"
    except Exception:
        pass
    if re.search(r"\b(?:globe|god's eye|gods eye|tactical display)\b", text, re.IGNORECASE):
        return "globe"
    for name, pattern in _CLAUSE_FAMILIES:
        if pattern.search(text):
            return name
    if re.search(r"\b(?:open|launch|close|quit|start)\b", text, re.IGNORECASE):
        return "apps"
    lowered = text.lower()
    if any(re.search(rf"\b{re.escape(app)}\b", lowered) for app in _KNOWN_APPS):
        return "apps"
    return ""


def sentence_has_two_jobs(text: str) -> bool:
    """
    True when one utterance asks for two different kinds of work.

    A single command, and two commands of the same kind, stay on the fast path.
    "open Safari" is one job. "open Safari and Chrome" is still apps.
    "read the screen and book a flight" is two jobs, and the first match must
    not be allowed to throw the second one away.
    """
    raw = " ".join((text or "").split()).strip()
    if not raw:
        return False
    parts = [part.strip(" .") for part in _CLAUSE_SPLIT.split(raw) if part.strip(" .")]
    if len(parts) < 2:
        return False
    families: list[str] = []
    for part in parts:
        family = _clause_family(part)
        if family and family not in families:
            families.append(family)
    return len(families) >= 2


_PURCHASE_REQUEST = re.compile(
    r"\b(?:buy|purchase|reserve)\b|\bplace an order\b|\border this\b",
    re.IGNORECASE,
)


def asks_for_purchase(text: str) -> bool:
    """A shopping sentence goes to the model, so a payment can be stopped."""
    raw = text or ""
    if _PURCHASE_REQUEST.search(raw):
        return True
    if re.search(r"\bbook\b", raw, re.IGNORECASE) and not re.search(
        r"\b(?:flights?|calendar|meetings?|appointments?)\b",
        raw,
        re.IGNORECASE,
    ):
        return True
    return False


def asks_for_capability(text: str) -> bool:
    """
    Does this utterance want the machine *done* to something?

    The free Groq pool and the local fallback were both measured emitting action
    tags for plain conversation ("tell me about the moon" -> [ACTION:REMEMBER]).
    Nothing else in the pipeline notices, because the sentence is fluent. So the
    daemon honours a capability tag only when the user asked for something to be
    done. Deliberately broad: a false positive costs one dropped tag, a false
    negative costs the user a capability they just asked for.
    """
    words = set(" ".join((text or "").lower().split()).rstrip(".!?").split())
    if not words:
        return False
    hints = _capability_words()
    return bool(words & hints) or any(h in text.lower() for h in _CAPABILITY_HINTS)


def capability_catalogue() -> str:
    """
    What to tell the model it can do.

    Only actions this module can actually perform, plus the refusals phrased as
    refusals. A catalogue that lists `weather` is an invitation to promise
    something that will be walked back a second later.
    """
    lines = [
        "CAPABILITIES — emit action tag(s) at the END of your reply:",
        "  [ACTION:REMEMBER] fact — keep something in mind (ONLY when the user explicitly asks you to remember/note a fact)",
        "  [ACTION:ADD_TASK] title ||| date ||| time",
        "  [ACTION:CHECK_TASKS] — list what is outstanding",
        "  [ACTION:COMPLETE_TASK] id or words from the title",
        "  [ACTION:OPEN_APP] name  |  [ACTION:CLOSE_APP] name",
        "  [ACTION:SPOTIFY] play|pause|next|previous ||| song",
        "  [ACTION:OPEN_TERMINAL] [command]  |  [ACTION:OPEN_FOLDER] path  |  [ACTION:MAPS] where",
        "  [ACTION:FLIGHTS] destination",
        "  [ACTION:BROWSE] url or query  |  [ACTION:WHATSAPP] contact [||| optional message] (opens WhatsApp & searches contact)",
        "  [ACTION:WEATHER] [location]  |  [ACTION:CHECK_DISPATCH] last build status",
        "  [ACTION:CHECK_CALENDAR] — today's schedule  |  [ACTION:SCHEDULE] clean_title ||| time (create a calendar event)",
        "  [ACTION:DELETE_EVENT] title or 'all' — delete/remove/cancel scheduled calendar event(s)",
        "  [ACTION:CHECK_MAIL] — unread summary (mail is read-only, always)",
        "  [ACTION:READ_NOTE] [title]  |  [ACTION:CREATE_NOTE] title ||| body",
        "  [ACTION:CREATE_FILE] filename.html ||| topic or instructions (creates an interactive HTML/code file on Desktop & opens it)",
        "  [ACTION:LOOKUP] query — look up unfamiliar models, libraries, profiles, or live facts on GitHub/web",
        "  [ACTION:NEWS] [topic] — fetch verified live world/topic news headlines",
        "  [ACTION:DESCRIBE_SCREEN] — inspect or answer questions about what is on the display",
        "  [ACTION:SCREEN_GUIDE] goal — read the screen, move the cursor to the button to click next, and explain how to proceed",
        "  [ACTION:SCREEN_POINT] target — move the user's cursor to a specific button or label on the screen",
        "  [ACTION:SCREEN_CLICK] target — click a button or element on the screen (stops for confirmation on purchases/destructive buttons)",
        "  [ACTION:SCREEN_TYPE] field ||| value — click a field on the screen and type text (never passwords)",
        "  [ACTION:RESEARCH] query — same live lookup as LOOKUP",
        "  [ACTION:FIRECRAWL] url ||| optional question — scrape a page when a Firecrawl key is configured",
        "  [ACTION:SHOW_RECENT] — last few builds  |  [ACTION:WATCH] — what is building now",
        "  [ACTION:SHOW_RESEARCH] — research already on file",
        "  [ACTION:INSPECT_TAB] — read the front browser tab",
        "  [ACTION:SCREEN] — save a screenshot to the Desktop",
        "  [ACTION:CHECK_USAGE] — recent usage on this machine",
        "  [ACTION:BUILD] request — start OpenCode or Ollama on a project folder",
        "  [ACTION:PROMPT_PROJECT] request — continue the active coding session",
        "  [ACTION:BROWSER_NAVIGATE] url — open a page in the browser agent",
        "  [ACTION:BROWSER_CLICK] text or selector — click an element on the open page",
        "  [ACTION:BROWSER_FILL] field ||| value — type into a field, never a password",
        "  [ACTION:BROWSER_SCROLL] down|up|top|bottom",
        "  [ACTION:BROWSER_ELEMENTS] links|buttons|inputs|headings",
        "  [ACTION:BROWSER_PRICE] — read the price on the open page",
        "  [ACTION:BROWSER_SCREENSHOT] — photograph the open page",
        "  [ACTION:WATCH_PRICE] url ||| label ||| below|above|any_change ||| amount",
        "  [ACTION:LIST_WATCHES] — active price watches",
        "  [ACTION:REMOVE_WATCH] label — stop one watch",
        "  [ACTION:SHOW_ERRORS] — errors from the last build",
        "  [ACTION:SHOW_BUILD_OUTPUT] — the last lines of build output",
        "  [ACTION:RUN_TESTS] — run the open project's tests",
        "  [ACTION:EXECUTE_TASK] goal — split a multi-step browser task, and stop before payment",
        "RULES: Write tags strictly as `[ACTION:NAME] argument` at the very end of your reply (never put `query=` inside the brackets). "
        "When using [ACTION:SCHEDULE], pass ONLY the concise event subject as clean_title (never the full user sentence). "
        "When the user asks to delete, remove, or cancel a meeting, ALWAYS use [ACTION:DELETE_EVENT], never [ACTION:SCHEDULE]. "
        "NEVER invent or fabricate live news headlines, flight schedules/prices, or search results — emit the action tag and let the system report the real results.",
    ]
    return "\n".join(lines)

