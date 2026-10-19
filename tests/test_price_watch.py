"""Price watches against a temporary database. The page read is stubbed."""

from __future__ import annotations

import asyncio

import pytest

from app.db.connection import get_connection


@pytest.fixture(autouse=True)
def isolated_db(monkeypatch, tmp_path):
    import memory
    import app.db.connection as connection

    db_path = tmp_path / "voice.db"
    monkeypatch.setattr(connection, "DB_PATH", db_path)
    monkeypatch.setattr(memory, "DB_PATH", db_path)


def _rows():
    conn = get_connection()
    rows = conn.execute("SELECT * FROM price_watches ORDER BY id").fetchall()
    conn.close()
    return rows


def _stub_price(monkeypatch, raw: str):
    async def navigate(url):
        return f"Navigated to {url}, sir."

    async def extract_price(selector_hint=""):
        return raw

    monkeypatch.setattr("browser_agent.navigate", navigate)
    monkeypatch.setattr("browser_agent.extract_price", extract_price)


def test_add_watch_stored():
    import price_watch

    spoken = asyncio.run(price_watch.add_watch(
        "https://www.amazon.in/iphone",
        "iPhone 18 Pro Max on Amazon",
        "below",
        110000,
    ))
    assert "₹1,10,000" in spoken
    assert "iPhone 18 Pro Max on Amazon" in spoken
    rows = _rows()
    assert len(rows) == 1
    assert rows[0]["status"] == "active"
    assert rows[0]["threshold"] == 110000
    assert rows[0]["condition"] == "below"


def test_check_watch_triggers(monkeypatch):
    import price_watch

    asyncio.run(price_watch.add_watch(
        "https://www.amazon.in/iphone",
        "iPhone 18 Pro Max on Amazon",
        "below",
        110000,
    ))
    _stub_price(monkeypatch, "₹90,000")
    alerts = asyncio.run(price_watch.check_all_watches())
    assert len(alerts) == 1
    assert "iPhone 18 Pro Max on Amazon" in alerts[0]
    assert "below" in alerts[0].lower()
    assert _rows()[0]["status"] == "triggered"


def test_check_watch_no_trigger(monkeypatch):
    import price_watch

    asyncio.run(price_watch.add_watch(
        "https://www.amazon.in/iphone",
        "iPhone 18 Pro Max on Amazon",
        "below",
        110000,
    ))
    _stub_price(monkeypatch, "₹1,20,000")
    alerts = asyncio.run(price_watch.check_all_watches())
    assert alerts == []
    assert _rows()[0]["status"] == "active"


def test_list_watches_empty():
    import price_watch

    assert asyncio.run(price_watch.list_watches()) == "No active watches, sir."


def test_remove_watch():
    import price_watch

    asyncio.run(price_watch.add_watch(
        "https://www.amazon.in/iphone",
        "iPhone 18 Pro Max on Amazon",
        "below",
        110000,
    ))
    spoken = asyncio.run(price_watch.remove_watch("iPhone"))
    assert spoken == "Stopped watching iPhone 18 Pro Max on Amazon, sir."
    assert _rows()[0]["status"] == "paused"
