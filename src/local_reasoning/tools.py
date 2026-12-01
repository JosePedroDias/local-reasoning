"""Local tools the LLMs can call.

Every parameter is a plain string: small models emit values reliably when the
schema is flat, and anything structured (`options`, `levels`) is parsed here
instead of asked from the model. Each tool returns a compact JSON string the
model can read back; errors are returned as `"error: ..."` strings so a turn
can recover instead of dying.

The decision tools proxy opendecider (`/v1/systemone`), which answers with a
calibrated probability per option — the models relay that instead of
reasoning about judgments in text.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx

from .config import DECIDER_BASE_URL
from .decider import Decider, score_expected, score_level

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HTTP = httpx.Client(timeout=httpx.Timeout(15.0, connect=5.0))

# https://open-meteo.com/en/docs  (WMO 4677 weather interpretation codes)
WMO = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "fog",
    48: "depositing rime fog",
    51: "light drizzle",
    53: "drizzle",
    55: "dense drizzle",
    61: "slight rain",
    63: "rain",
    65: "heavy rain",
    66: "light freezing rain",
    67: "freezing rain",
    71: "slight snowfall",
    73: "snowfall",
    75: "heavy snowfall",
    77: "snow grains",
    80: "rain showers",
    81: "heavy rain showers",
    82: "violent rain showers",
    85: "snow showers",
    86: "heavy snow showers",
    95: "thunderstorm",
    96: "thunderstorm with slight hail",
    99: "thunderstorm with heavy hail",
}


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict  # JSON-schema properties
    fn: Callable[..., str]


# tool implementations -------------------------------------------------------


def current_time(timezone: str | None = None) -> str:
    """Current local time, optionally in an IANA timezone like Europe/Lisbon."""
    try:
        dt = datetime.now(ZoneInfo(timezone)) if timezone else datetime.now().astimezone()
    except (ZoneInfoNotFoundError, ValueError):
        return f"error: unknown timezone {timezone!r}; use an IANA name like 'Europe/Lisbon'"
    return json.dumps(
        {
            "datetime": dt.strftime("%Y-%m-%d %H:%M:%S"),
            "weekday": dt.strftime("%A"),
            "date": dt.strftime("%Y-%m-%d"),
            "time": dt.strftime("%H:%M"),
            "timezone": dt.tzname() or timezone or "local",
        }
    )


def weather(location: str) -> str:
    """Today's weather for a place, via Open-Meteo (no API key)."""
    geo = HTTP.get(
        GEOCODE_URL,
        params={
            "name": location,
            "count": 1,
            "language": "en",
            "format": "json",
        },
    )
    geo.raise_for_status()
    hits = geo.json().get("results") or []
    if not hits:
        return f"error: no place named {location!r} found"
    place = hits[0]

    fc = HTTP.get(
        FORECAST_URL,
        params={
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "current": "temperature_2m,apparent_temperature,relative_humidity_2m,"
            "weather_code,wind_speed_10m",
            "daily": "temperature_2m_max,temperature_2m_min,weather_code",
            "timezone": "auto",
            "forecast_days": 1,
        },
    )
    fc.raise_for_status()
    cur, day = fc.json()["current"], fc.json()["daily"]
    return json.dumps(
        {
            "location": f"{place['name']}, {place.get('country', '')}",
            "current": {
                "temperature_c": cur["temperature_2m"],
                "feels_like_c": cur["apparent_temperature"],
                "condition": WMO.get(cur["weather_code"], f"code {cur['weather_code']}"),
                "wind_kmh": cur["wind_speed_10m"],
                "humidity_pct": cur["relative_humidity_2m"],
            },
            "today": {
                "min_c": day["temperature_2m_min"][0],
                "max_c": day["temperature_2m_max"][0],
                "condition": WMO.get(day["weather_code"][0], ""),
            },
        }
    )


def _decider() -> Decider:
    return Decider(base_url=DECIDER_BASE_URL)


def yes_no(state: str, question: str) -> str:
    """Ask opendecider a yes/no question about a state."""
    a = _decider().yes_no(state, question)
    return json.dumps(
        {
            "answer": "yes" if a["noul"] >= 0.5 else "no",
            "probability_yes": round(a["noul"], 3),
            "confidence": round(a["confidence"], 3),
        }
    )


def _split_list(spec: str) -> list[str]:
    return [part.strip() for part in spec.replace("\n", ",").split(",") if part.strip()]


def choose(state: str, question: str, options: str) -> str:
    """Pick one option for a question about a state."""
    criteria: dict[str, str | None] = {}
    for part in _split_list(options):
        label, sep, desc = part.partition(":")
        desc = desc.strip() if sep else ""
        criteria[label.strip()] = desc or None
    if len(criteria) < 2:
        return (
            "error: need at least 2 options like "
            f"'label: description, label: description', got {options!r}"
        )
    a = _decider().choose(state, question, criteria)
    return json.dumps(
        {
            "answer": a["choice"],
            "probabilities": {k: round(v, 3) for k, v in a["probabilities"].items()},
            "confidence": round(a["confidence"], 3),
        }
    )


def rate(state: str, question: str, levels: str) -> str:
    """Rate a state on an ordered scale (levels lowest first)."""
    criteria = _split_list(levels)
    if len(criteria) < 2:
        return (
            "error: need at least 2 levels from lowest to highest like "
            f"'low, medium, high', got {levels!r}"
        )
    a = _decider().rate(state, question, criteria)
    level = score_level(a)
    expected = score_expected(a)
    out = {
        "answer": level,
        "label": a["legend"][str(level)],
        "confidence": round(a["confidence"], 3),
    }
    if expected is not None:
        out["expected"] = round(expected, 2)
    return json.dumps(out)


TOOL_REGISTRY: dict[str, Tool] = {
    t.name: t
    for t in [
        Tool(
            "current_time",
            "Get the current local date and time. Pass the timezone as an IANA "
            "name (e.g. 'Europe/Lisbon', 'America/New_York') when the user asks "
            "about a specific place; omit it for the machine's local time.",
            {
                "timezone": {
                    "type": "string",
                    "description": "optional IANA timezone name, e.g. 'Europe/Lisbon'",
                }
            },
            current_time,
        ),
        Tool(
            "weather",
            "Get today's weather for a place: current temperature, condition, wind, "
            "humidity, and the day's min/max.",
            {"location": {"type": "string", "description": "a city or place name, e.g. 'Lisbon'"}},
            weather,
        ),
        Tool(
            "yes_no",
            "Answer a yes/no question about a state of affairs with a calibrated "
            "probability. Use it for 'is this risky', 'is this safe', 'should I "
            "do this' questions instead of judging yourself.",
            {
                "state": {
                    "type": "string",
                    "description": "the text the question is about (command, message, ticket...)",
                },
                "question": {
                    "type": "string",
                    "description": "the yes/no question to answer about it",
                },
            },
            yes_no,
        ),
        Tool(
            "choose",
            "Pick one option for a question about a state — the kind of "
            "'which one' / 'which team' / 'which category' question — with a "
            "probability for every option. Give each option a short "
            "description when the label alone is terse.",
            {
                "state": {"type": "string", "description": "the text the question is about"},
                "question": {"type": "string", "description": "the question to answer about it"},
                "options": {
                    "type": "string",
                    "description": "the options as 'label: short description' "
                    "pairs, separated by commas",
                },
            },
            choose,
        ),
        Tool(
            "rate",
            "Rate a state on an ordered scale — the kind of 'how risky' / "
            "'how urgent' / 'how severe' question — with a probability for "
            "every level.",
            {
                "state": {"type": "string", "description": "the text the question is about"},
                "question": {"type": "string", "description": "what to rate"},
                "levels": {
                    "type": "string",
                    "description": "the ordered levels from lowest to highest, separated by "
                    "commas, e.g. 'low, medium, high'",
                },
            },
            rate,
        ),
    ]
}


def openai_tools(names: list[str] | None = None) -> list[dict]:
    """Build the OpenAI `tools` array; all tools, or the named subset."""
    tools = [TOOL_REGISTRY[n] for n in (names or TOOL_REGISTRY)]
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": {"type": "object", "properties": t.parameters},
            },
        }
        for t in tools
    ]


def execute_tool(name: str, args: dict) -> str:
    """Run a registered tool by name with plain kwargs, as required by the loop."""
    if name not in TOOL_REGISTRY:
        return f"error: unknown tool {name!r}"
    return TOOL_REGISTRY[name].fn(**args)
