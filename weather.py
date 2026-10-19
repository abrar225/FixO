"""
Weather, and the geo cache behind it.

Lifted out of `server.py` so the native daemon can answer "will it rain" without
importing the monolith. The cache lives here, not in a module-level dict that
somebody imports by value and then silently never sees updated.

One thing changed on the way out. The old code ended with:

    return f"The weather in {city} is currently pleasant and approximately 29°C, sir."

...on the failure path. That is a made-up reading served as fact, and it is the
exact habit this codebase has spent a month removing from the globe. It now says
the fetch failed.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import httpx

log = logging.getLogger("fixo.weather")

DEFAULT_GEO = {"city": "Ahmedabad", "country": "India", "lat": 23.0225, "lon": 72.5714}

_geo: dict = dict(DEFAULT_GEO)
_geo_fetched = False
_weather_cache: Optional[str] = None
_weather_cached_at = 0.0

# How long a weather reading is worth reusing. Answers the same question twice
# in a minute without hitting the API twice.
WEATHER_TTL_S = 300.0

WMO_WEATHER_CODES = {
    0: "Clear sky",
    1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Foggy", 48: "Depositing rime fog",
    51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle",
    61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
    71: "Slight snow", 73: "Moderate snow", 75: "Heavy snow",
    80: "Rain showers", 81: "Moderate rain showers", 82: "Violent rain showers",
    95: "Thunderstorms", 96: "Thunderstorms with hail", 99: "Severe thunderstorms with heavy hail",
}


def current_geo() -> dict:
    """Where we think the user is. A function, so callers never hold a stale copy."""
    return _geo


async def fetch_user_geolocation() -> dict:
    """City and coordinates by IP, cached for the session."""
    global _geo, _geo_fetched
    if _geo_fetched and _geo:
        return _geo
    try:
        async with httpx.AsyncClient(timeout=4.0) as http:
            resp = await http.get("http://ip-api.com/json/")
            if resp.status_code == 200:
                data = resp.json()
                if data.get("status") == "success":
                    _geo = {
                        "city": data.get("city", DEFAULT_GEO["city"]),
                        "country": data.get("country", DEFAULT_GEO["country"]),
                        "lat": data.get("lat", DEFAULT_GEO["lat"]),
                        "lon": data.get("lon", DEFAULT_GEO["lon"]),
                    }
                    _geo_fetched = True
                    return _geo
    except Exception as exc:
        log.debug("Geolocation lookup error: %s", exc)
    _geo_fetched = True
    return _geo


async def fetch_live_weather(query: str = "") -> str:
    """Live conditions, rain risk and umbrella advice."""
    global _weather_cache, _weather_cached_at

    now = time.time()
    if _weather_cache and now - _weather_cached_at < WEATHER_TTL_S and not query:
        return _weather_cache

    geo = await fetch_user_geolocation()
    city = geo.get("city", DEFAULT_GEO["city"])
    lat, lon = geo.get("lat", DEFAULT_GEO["lat"]), geo.get("lon", DEFAULT_GEO["lon"])

    try:
        url = (
            f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
            "&current=temperature_2m,relative_humidity_2m,apparent_temperature,"
            "precipitation,rain,weather_code,wind_speed_10m"
            "&hourly=precipitation_probability&temperature_unit=celsius&forecast_days=1"
        )
        last_exc = None
        data = None
        for attempt in range(2):
            try:
                async with httpx.AsyncClient(timeout=4.0) as http:
                    resp = await http.get(url)
                    if resp.status_code == 200:
                        data = resp.json()
                        break
                    last_exc = RuntimeError(f"open-meteo answered {resp.status_code}")
            except Exception as e:
                last_exc = e
            if attempt == 0:
                await asyncio.sleep(0.5)

        if not data:
            if _weather_cache:
                return _weather_cache
            raise last_exc or RuntimeError("Weather service unreachable")

        curr = data.get("current", {})
        hourly = data.get("hourly", {})
        temp_c = round(curr.get("temperature_2m", 0))
        feels_like_c = round(curr.get("apparent_temperature", temp_c))
        condition = WMO_WEATHER_CODES.get(curr.get("weather_code", 0), "Pleasant")
        rain_now = curr.get("rain", 0) > 0 or curr.get("precipitation", 0) > 0
        prob_list = hourly.get("precipitation_probability") or [0]
        max_rain_prob = max(prob_list[:12])

        if rain_now:
            rain_desc = "It is currently raining."
            umbrella_advice = "I strongly advise carrying an umbrella, sir."
        elif max_rain_prob > 40:
            rain_desc = f"There is a {max_rain_prob}% chance of rain later today."
            umbrella_advice = "I recommend carrying an umbrella just in case, sir."
        else:
            rain_desc = f"Skies are {condition.lower()} with no rain expected."
            umbrella_advice = "No umbrella is needed, sir."

        if any(w in (query or "").lower() for w in ("umbrella", "rain", "raining", "sunny", "exact")):
            line = f"The current temperature in {city} is {temp_c}°C with {condition.lower()}. {rain_desc} {umbrella_advice}"
        else:
            line = (f"The weather in {city} is currently {temp_c}°C with {condition.lower()}. "
                    f"Feels like {feels_like_c}°C. {umbrella_advice}")

        _weather_cache, _weather_cached_at = line, now
        return line
    except Exception as exc:
        if _weather_cache:
            return _weather_cache
        # No invented reading. A wrong temperature said confidently is worse
        # than no temperature.
        log.warning("Live weather fetch failed: %s", exc)
        return f"I could not reach the weather service, sir — nothing made up about {city}."


async def fetch_weather() -> str:
    """Short form for prompt injection."""
    return await fetch_live_weather()
