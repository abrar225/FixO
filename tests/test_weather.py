"""
Weather tests.

The behaviour worth guarding is the failure path. The version this replaced
answered an unreachable weather service with "pleasant and approximately 29°C" —
a fabricated reading in a butler's voice, which is the hardest kind of wrong to
notice. It must now say it could not reach the service.
"""

from __future__ import annotations

import asyncio

import pytest

import weather


class Response:
    def __init__(self, status=200, payload=None):
        self.status_code = status
        self._payload = payload or {}

    def json(self):
        return self._payload


class Client:
    def __init__(self, reply):
        self.reply = reply

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get(self, url):
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


@pytest.fixture(autouse=True)
def cold(monkeypatch):
    """Reset the module caches so tests do not inherit each other's weather."""
    monkeypatch.setattr(weather, "_weather_cache", None)
    monkeypatch.setattr(weather, "_weather_cached_at", 0.0)
    monkeypatch.setattr(weather, "_geo", {"city": "Testville", "country": "X",
                                         "lat": 1.0, "lon": 2.0})
    monkeypatch.setattr(weather, "_geo_fetched", True)
    return weather


def _payload(code=0, temp=28.0, rain=0.0, probs=None):
    return {"current": {"temperature_2m": temp, "apparent_temperature": temp + 4,
                        "weather_code": code, "rain": rain, "precipitation": rain},
            "hourly": {"precipitation_probability": probs or [0, 5, 10]}}


def test_a_real_reading_is_reported_as_is(monkeypatch):
    monkeypatch.setattr(weather.httpx, "AsyncClient", lambda **kw: Client(Response(payload=_payload(code=0, temp=31.4))))
    out = asyncio.run(weather.fetch_live_weather())
    assert "31°C" in out
    assert "Testville" in out
    assert "clear sky" in out.lower()


def test_a_rainy_day_asks_for_the_umbrella(monkeypatch):
    monkeypatch.setattr(weather.httpx, "AsyncClient",
                        lambda **kw: Client(Response(payload=_payload(code=61, rain=1.2))))
    out = asyncio.run(weather.fetch_live_weather("will it rain"))
    assert "raining" in out.lower()
    assert "umbrella" in out.lower()


def test_a_chance_of_rain_is_not_stated_as_certainty(monkeypatch):
    """
    A 80% forecast must not come back as "it is raining". The percentage itself
    only appears when the question is about rain or an umbrella — the plain
    reading gives the advice without the number, which is the behaviour carried
    over from server.py and asserted here so a future edit cannot quietly flip
    probability into certainty.
    """
    monkeypatch.setattr(weather.httpx, "AsyncClient",
                        lambda **kw: Client(Response(payload=_payload(probs=[0, 80, 10]))))
    out = asyncio.run(weather.fetch_live_weather())
    assert "currently raining" not in out.lower()
    assert "umbrella" in out.lower()

    asked = asyncio.run(weather.fetch_live_weather("will it rain"))
    assert "80% chance" in asked


def test_an_unreachable_service_is_admitted_not_invented(monkeypatch):
    """
    The regression this exists to prevent: the old code returned a fabricated
    "pleasant and approximately 29°C" whenever the fetch raised.
    """
    monkeypatch.setattr(weather.httpx, "AsyncClient",
                        lambda **kw: Client(RuntimeError("connection reset")))
    out = asyncio.run(weather.fetch_live_weather())
    assert "could not reach" in out.lower()
    assert "29" not in out
    assert "pleasant" not in out.lower()


def test_an_upstream_error_status_is_also_admitted(monkeypatch):
    monkeypatch.setattr(weather.httpx, "AsyncClient", lambda **kw: Client(Response(status=503)))
    out = asyncio.run(weather.fetch_live_weather())
    assert "could not reach" in out.lower()


def test_a_cached_reading_is_reused_within_the_window(monkeypatch):
    calls = {"n": 0}

    class Counting(Client):
        async def get(self, url):
            calls["n"] += 1
            return await super().get(url)

    monkeypatch.setattr(weather.httpx, "AsyncClient",
                        lambda **kw: Counting(Response(payload=_payload())))
    asyncio.run(weather.fetch_live_weather())
    asyncio.run(weather.fetch_live_weather())
    assert calls["n"] == 1, "the same question twice should not hit the API twice"


def test_the_geography_cache_is_read_through_a_function():
    """
    `from server import _cached_geo` would bind a dict that the updater
    reassigns, leaving a caller permanently stale. current_geo() cannot be.
    """
    assert weather.current_geo()["city"] == "Testville"
