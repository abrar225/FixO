"""
Price watches stored in the assistant database and checked on a timer.

The browser agent reads the live price. A plain page fetch is the fallback
when that read fails. A triggered watch is spoken by the daemon, not by this module.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Optional

log = logging.getLogger("fixo.price_watch")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS price_watches (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    url         TEXT NOT NULL,
    label       TEXT NOT NULL,
    condition   TEXT NOT NULL,
    threshold   REAL,
    currency    TEXT DEFAULT 'INR',
    last_price  REAL,
    last_check  REAL,
    status      TEXT DEFAULT 'active',
    created_at  REAL NOT NULL
);
"""


def _connect():
    from app.db.connection import get_connection

    conn = get_connection()
    conn.executescript(_SCHEMA)
    return conn


def _money(amount: float, currency: str = "INR") -> str:
    """₹1,10,000 for rupees. Other currencies keep a simple grouped number."""
    n = int(round(amount))
    symbol = {"INR": "₹", "USD": "$", "GBP": "£", "EUR": "€"}.get((currency or "INR").upper(), "")
    text = str(abs(n))
    if (currency or "INR").upper() == "INR" and len(text) > 3:
        head, tail = text[:-3], text[-3:]
        groups = []
        while head:
            groups.append(head[-2:])
            head = head[:-2]
        text = ",".join(reversed(groups)) + "," + tail
    else:
        parts = []
        while text:
            parts.append(text[-3:])
            text = text[:-3]
        text = ",".join(reversed(parts))
    if n < 0:
        text = "-" + text
    return f"{symbol}{text}"


async def add_watch(
    url: str,
    label: str,
    condition: str,
    threshold: Optional[float],
    currency: str = "INR",
) -> str:
    """Store one watch and say what will raise an alert."""
    cond = (condition or "any_change").strip().lower()
    if cond not in {"below", "above", "any_change"}:
        cond = "any_change"
    name = " ".join((label or url or "that page").split())
    try:
        conn = _connect()
        conn.execute(
            "INSERT INTO price_watches (url, label, condition, threshold, currency, status, created_at) "
            "VALUES (?, ?, ?, ?, ?, 'active', ?)",
            (url.strip(), name, cond, threshold, (currency or "INR").upper(), time.time()),
        )
        conn.commit()
        conn.close()
    except Exception as exc:
        log.warning("Price watch was not stored: %s", exc)
        return "I could not store that watch, sir."
    if cond == "below" and threshold is not None:
        return f"Watching {name}. I'll alert you when it drops below {_money(threshold, currency)}, sir."
    if cond == "above" and threshold is not None:
        return f"Watching {name}. I'll alert you when it rises above {_money(threshold, currency)}, sir."
    return f"Watching {name}. I'll alert you when the price changes, sir."


async def list_watches() -> str:
    """A spoken list of watches that are still active."""
    try:
        conn = _connect()
        rows = conn.execute(
            "SELECT label, condition, threshold, currency FROM price_watches "
            "WHERE status = 'active' ORDER BY id"
        ).fetchall()
        conn.close()
    except Exception as exc:
        log.warning("Price watch list failed: %s", exc)
        return "I could not read the watches, sir."
    if not rows:
        return "No active watches, sir."
    parts = []
    for row in rows:
        if row["condition"] in {"below", "above"} and row["threshold"] is not None:
            parts.append(
                f"{row['label']}, {row['condition']} {_money(row['threshold'], row['currency'] or 'INR')}"
            )
        else:
            parts.append(f"{row['label']}, any change")
    if len(parts) == 1:
        return f"You are watching {parts[0]}, sir."
    return f"You are watching {len(parts)} items, sir: " + "; ".join(parts) + "."


async def remove_watch(label_or_id: str) -> str:
    """Pause a watch by id or by a word in its label."""
    key = (label_or_id or "").strip()
    if not key:
        return "Which watch should I stop, sir?"
    try:
        conn = _connect()
        if key.isdigit():
            row = conn.execute(
                "SELECT id, label FROM price_watches WHERE id = ? AND status = 'active'",
                (int(key),),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT id, label FROM price_watches WHERE status = 'active' AND lower(label) LIKE ? "
                "ORDER BY id DESC LIMIT 1",
                (f"%{key.lower()}%",),
            ).fetchone()
        if row is None:
            conn.close()
            return "I am not watching that, sir."
        conn.execute(
            "UPDATE price_watches SET status = 'paused' WHERE id = ?",
            (int(row["id"]),),
        )
        conn.commit()
        conn.close()
    except Exception as exc:
        log.warning("Price watch remove failed: %s", exc)
        return "I could not stop that watch, sir."
    return f"Stopped watching {row['label']}, sir."


def count_active() -> int:
    """How many watches are still active. Zero when the table is missing."""
    try:
        from app.db.connection import get_connection

        conn = get_connection()
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM price_watches WHERE status = 'active'"
        ).fetchone()
        conn.close()
        return int(row["n"] if row else 0)
    except Exception:
        return 0


async def _price_via_http(url: str) -> Optional[str]:
    import httpx

    from browser_agent import first_price

    try:
        async with httpx.AsyncClient(timeout=6.0, follow_redirects=True) as client:
            resp = await client.get(url, headers={"User-Agent": "FixO/1.0"})
    except Exception as exc:
        log.warning("Price fetch failed: %s", exc)
        return None
    if getattr(resp, "status_code", 0) != 200:
        return None
    return first_price(getattr(resp, "text", "") or "")


def _triggered(condition: str, price: float, threshold: Optional[float], last_price: Optional[float]) -> bool:
    if condition == "below":
        return threshold is not None and price < float(threshold)
    if condition == "above":
        return threshold is not None and price > float(threshold)
    if condition == "any_change":
        return last_price is not None and float(price) != float(last_price)
    return False


async def check_all_watches() -> list[str]:
    """Check every active watch. Triggered ones are paused into status 'triggered'."""
    from browser_agent import extract_price, navigate, parse_price

    try:
        conn = _connect()
        rows = conn.execute(
            "SELECT * FROM price_watches WHERE status = 'active' ORDER BY id"
        ).fetchall()
    except Exception as exc:
        log.warning("Price watch read failed: %s", exc)
        return []

    alerts: list[str] = []
    now = time.time()
    for row in rows:
        url = row["url"]
        raw = None
        try:
            await navigate(url)
            raw = await extract_price()
        except Exception as exc:
            log.warning("Browser price read failed: %s", exc)
        if not raw:
            raw = await _price_via_http(url)
        price = parse_price(raw or "")
        if price is None:
            conn.execute(
                "UPDATE price_watches SET last_check = ? WHERE id = ?",
                (now, int(row["id"])),
            )
            continue
        last = row["last_price"]
        hit = _triggered(row["condition"], price, row["threshold"], last)
        status = "triggered" if hit else "active"
        conn.execute(
            "UPDATE price_watches SET last_price = ?, last_check = ?, status = ? WHERE id = ?",
            (price, now, status, int(row["id"])),
        )
        if hit:
            shown = raw or _money(price, row["currency"] or "INR")
            if row["condition"] == "below":
                alerts.append(
                    f"{row['label']} is now {shown}, sir. That is below {_money(row['threshold'], row['currency'] or 'INR')}."
                )
            elif row["condition"] == "above":
                alerts.append(
                    f"{row['label']} is now {shown}, sir. That is above {_money(row['threshold'], row['currency'] or 'INR')}."
                )
            else:
                alerts.append(f"{row['label']} changed to {shown}, sir.")
    try:
        conn.commit()
        conn.close()
    except Exception as exc:
        log.warning("Price watch update failed: %s", exc)
    return alerts


def parse_amount(text: str) -> Optional[float]:
    """The last plain number in a watch request. '1,10,000' is 110000."""
    found = re.findall(r"\d[\d,]*", text or "")
    if not found:
        return None
    try:
        return float(found[-1].replace(",", ""))
    except ValueError:
        return None
