"""Playwright primitives, with the page and the brain replaced.

Nothing here launches Chromium or touches data/jarvis.db.
"""

from __future__ import annotations

import asyncio
import sys
import types

import pytest

import browser_agent


class _Message:
    def __init__(self, content: str):
        self.content = content


class _Choice:
    def __init__(self, content: str):
        self.message = _Message(content)


class _Response:
    def __init__(self, content: str):
        self.choices = [_Choice(content)]


class _Locator:
    def __init__(self, page, hint: str, kind: str):
        self.page = page
        self.hint = hint
        self.kind = kind
        self.first = self

    async def click(self, timeout=None):
        self.page.clicked.append((self.kind, self.hint))

    async def fill(self, value):
        self.page.filled.append((self.hint, value))


class FakePage:
    def __init__(self, title: str = "Apple.com — iPhone 18 Pro Max", body: str = ""):
        self.title_text = title
        self.body = body
        self.gone: list = []
        self.clicked: list = []
        self.filled: list = []
        self.css_ok: set[str] = set()

    async def goto(self, url, **kwargs):
        self.gone.append(url)

    async def title(self):
        return self.title_text

    async def click(self, selector, timeout=None):
        if selector not in self.css_ok:
            raise RuntimeError("no css match")
        self.clicked.append(("css", selector))

    def get_by_label(self, text):
        raise RuntimeError("no label")

    def get_by_placeholder(self, text):
        if text != "Search":
            raise RuntimeError("no placeholder")
        return _Locator(self, text, "placeholder")

    def get_by_text(self, text):
        return _Locator(self, text, "text")

    async def inner_text(self, selector):
        return self.body


class Resolver:
    def __init__(self, answer: str):
        self.answer = answer
        self.prompts: list[str] = []

    async def generate(self, messages, system="", max_tokens=40, timeout=6.0, **kwargs):
        self.prompts.append(messages[0]["content"])
        return _Response(self.answer)


@pytest.fixture(autouse=True)
def isolated_db(monkeypatch, tmp_path):
    import memory
    import app.db.connection as connection

    db_path = tmp_path / "voice.db"
    monkeypatch.setattr(connection, "DB_PATH", db_path)
    monkeypatch.setattr(memory, "DB_PATH", db_path)
    monkeypatch.setattr(browser_agent, "_page", None)
    monkeypatch.setattr(browser_agent, "_browser", None)
    monkeypatch.setattr(browser_agent, "_playwright", None)


def _use(monkeypatch, page: FakePage):
    async def get_page():
        return page

    monkeypatch.setattr(browser_agent, "get_page", get_page)
    return page


def test_navigate_returns_title(monkeypatch):
    page = _use(monkeypatch, FakePage())
    spoken = asyncio.run(browser_agent.navigate("apple.com/iphone"))
    assert "Apple.com — iPhone 18 Pro Max" in spoken
    assert page.gone == ["https://apple.com/iphone"]


def test_file_url_is_not_opened(monkeypatch):
    async def get_page():
        raise AssertionError("file url reached the browser")

    monkeypatch.setattr(browser_agent, "get_page", get_page)
    spoken = asyncio.run(browser_agent.navigate("file:///etc/passwd"))
    assert spoken == "That address is not one I will open, sir."
    assert asyncio.run(browser_agent.navigate("")) == "Which page, sir?"


def test_click_element_by_text(monkeypatch):
    page = _use(monkeypatch, FakePage())
    spoken = asyncio.run(browser_agent.click_element("Buy Now"))
    assert spoken == "Clicked 'Buy Now', sir."
    assert ("text", "Buy Now") in page.clicked


def test_click_element_fuzzy_resolution(monkeypatch):
    page = _use(monkeypatch, FakePage())
    page.css_ok.add("#rso a:first-child")
    brain = Resolver("#rso a:first-child")
    context = "Google results. The first result is GSMArena's iPhone 18 Pro Max page."
    spoken = asyncio.run(browser_agent.click_element(
        "first result", context_text=context, brain=brain,
    ))
    assert brain.prompts
    assert "Given this page context:" in brain.prompts[0]
    assert "GSMArena" in brain.prompts[0]
    assert 'The user wants to click: "first result"' in brain.prompts[0]
    assert spoken == "Clicked '#rso a:first-child', sir."
    assert ("css", "#rso a:first-child") in page.clicked


def test_fill_field_found(monkeypatch):
    page = _use(monkeypatch, FakePage())
    spoken = asyncio.run(browser_agent.fill_field("Search", "iPhone 18 Pro Max"))
    assert spoken == "Filled in 'Search' with 'iPhone 18 Pro Max', sir."
    assert page.filled == [("Search", "iPhone 18 Pro Max")]


def test_extract_price_found(monkeypatch):
    page = _use(monkeypatch, FakePage(body="<span class='price'>₹1,09,900</span>"))
    found = asyncio.run(browser_agent.extract_price())
    assert found == "₹1,09,900"


def test_payment_confirm_blocked(monkeypatch):
    async def get_page():
        raise AssertionError("a purchase click opened the browser")

    monkeypatch.setattr(browser_agent, "get_page", get_page)
    spoken = asyncio.run(browser_agent.click_element("Place order"))
    assert spoken == "I will not place the order without your direct confirmation, sir."


def test_a_calendar_confirmation_does_not_unlock_purchase(monkeypatch):
    from app.core.goals import set_pending

    set_pending("waiting_confirm", "delete_event", "standup")

    async def get_page():
        raise AssertionError("a calendar confirmation unlocked a purchase")

    monkeypatch.setattr(browser_agent, "get_page", get_page)
    spoken = asyncio.run(browser_agent.click_element("Place order"))
    assert "will not place the order" in spoken


def test_a_confirmed_purchase_click_is_allowed(monkeypatch):
    from app.core.goals import set_pending

    set_pending("waiting_confirm", "browser_click", "Place order")
    page = _use(monkeypatch, FakePage())
    page.css_ok.add("Place order")
    spoken = asyncio.run(browser_agent.click_element("Place order"))
    assert spoken == "Clicked 'Place order', sir."
    assert ("css", "Place order") in page.clicked


def test_headless_is_the_default(monkeypatch):
    class Driver:
        def __init__(self):
            self.kwargs = None
            self.chromium = self

        async def start(self):
            return self

        async def launch(self, **kwargs):
            self.kwargs = kwargs
            return self

        async def new_page(self):
            return object()

        async def close(self):
            return None

        async def stop(self):
            return None

    driver = Driver()
    mod = types.ModuleType("playwright.async_api")
    mod.async_playwright = lambda: driver
    pkg = types.ModuleType("playwright")
    pkg.async_api = mod
    monkeypatch.setitem(sys.modules, "playwright", pkg)
    monkeypatch.setitem(sys.modules, "playwright.async_api", mod)
    monkeypatch.delenv("FIXO_BROWSER_HEADLESS", raising=False)
    monkeypatch.delenv("FIXO_BROWSER_CHANNEL", raising=False)
    asyncio.run(browser_agent.get_page())
    assert driver.kwargs["headless"] is True
    assert "channel" not in driver.kwargs
