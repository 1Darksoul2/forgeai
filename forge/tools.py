"""The tool registry. Each tool declares what must be true before it may be attached;
the generator enforces those gates in code, so a model cannot talk its way into
giving an HR agent a weather tool."""
from __future__ import annotations

import ast
import datetime as dt
import operator
import re

import requests

from .docs import Document
from .textutil import normalize


class ToolError(RuntimeError):
    pass


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {"round": round, "min": min, "max": max, "abs": abs}


def calculator(args: dict, docs: list[Document]) -> dict:
    expr = str(args.get("expression", "")).replace("^", "**").replace("×", "*")
    expr = re.sub(r"(?<=\d),(?=\d{3}\b)", "", expr)
    if not expr or len(expr) > 200:
        raise ToolError("expression missing or too long")

    def ev(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            a, b = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and (abs(b) > 12 or abs(a) > 1e9):
                raise ToolError("exponent too large")
            return _OPS[type(node.op)](a, b)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        raise ToolError("only arithmetic is allowed")

    try:
        value = ev(ast.parse(expr, mode="eval").body)
    except (SyntaxError, ZeroDivisionError, TypeError, OverflowError, ValueError) as e:
        raise ToolError(f"cannot evaluate '{expr}': {e}")
    return {"expression": expr, "result": round(value, 6) if isinstance(value, float) else value}


def csv_lookup(args: dict, docs: list[Document]) -> dict:
    tables = [d for d in docs if d.kind == "csv"]
    if not tables:
        raise ToolError("no CSV files are available")
    query = normalize(args.get("query", ""))
    filters = args.get("filters") or {}
    if not query and not filters:
        raise ToolError("provide 'query' and/or 'filters'")
    terms = [t for t in re.findall(r"[a-z0-9][a-z0-9.\-/]*", query) if len(t) > 1]
    scored = []
    for t in tables:
        if args.get("file") and args["file"] != t.name:
            continue
        cols = {c.lower(): c for c in t.columns}
        for row in t.rows:
            if any(k.lower() in cols and normalize(v) not in normalize(row.get(cols[k.lower()], ""))
                   for k, v in filters.items()):
                continue
            cells = [normalize(v) for v in row.values()]
            blob = " | ".join(cells)
            score = sum(1 for term in terms if re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", blob))
            # an exact identifier in the question outranks loose word matches
            score += sum(5 for c in cells if len(c) >= 4 and any(ch.isdigit() for ch in c)
                         and re.search(rf"(?<![a-z0-9]){re.escape(c)}(?![a-z0-9])", query))
            if score or (filters and not terms):
                scored.append((score, t.name, row))
    scored.sort(key=lambda x: -x[0])
    return {"matches": [{"file": f, "row": r} for _, f, r in scored[:6]], "total_matches": len(scored)}


def current_date(args: dict, docs: list[Document]) -> dict:
    now = dt.datetime.now(dt.timezone.utc)
    return {"date": now.strftime("%Y-%m-%d"), "weekday": now.strftime("%A"), "timezone": "UTC"}


def weather(args: dict, docs: list[Document]) -> dict:
    place = str(args.get("location", "")).strip()
    if not place:
        raise ToolError("provide 'location'")
    try:
        geo = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                           params={"name": place, "count": 1}, timeout=15).json()
        if not geo.get("results"):
            raise ToolError(f"unknown location: {place}")
        loc = geo["results"][0]
        data = requests.get("https://api.open-meteo.com/v1/forecast", params={
            "latitude": loc["latitude"], "longitude": loc["longitude"],
            "current": "temperature_2m,wind_speed_10m,precipitation",
            "daily": "temperature_2m_max,temperature_2m_min,wind_speed_10m_max,precipitation_sum",
            "forecast_days": 3, "timezone": "auto"}, timeout=15).json()
    except (requests.RequestException, ValueError) as e:
        raise ToolError(f"weather service unavailable: {type(e).__name__}")
    return {"location": f"{loc.get('name')}, {loc.get('country', '')}", "current": data.get("current"),
            "daily": data.get("daily"), "units": "Celsius, km/h, mm"}


REGISTRY = {
    "csv_lookup": {
        "fn": csv_lookup,
        "description": "Exact row lookup in the provided CSV tables (prices, part numbers, stock, specs).",
        "args": {"query": "words or identifiers to match", "filters": "optional {column: value}"},
        "needs_csv": True,
        # attached whenever the documents contain tables and the requirements touch their contents
        "triggers": None,
    },
    "calculator": {
        "fn": calculator,
        "description": "Evaluate an arithmetic expression (totals, pro-rata amounts, conversions).",
        "args": {"expression": "e.g. (12 * 450) * 0.9"},
        "needs_csv": False,
        "triggers": r"\b(calculat\w*|comput\w*|totals?|totall?ing|sum of|how much (will|would) .{0,30}cost"
                    r"|quot(e|es|ation|ations)|estimat\w*|pro[- ]?rat\w*|arithmetic|landed cost|add up|multipl\w*)\b",
    },
    "weather": {
        "fn": weather,
        "description": "Live weather and 3-day forecast for a place (open-meteo, keyless public API).",
        "args": {"location": "city or port name"},
        "needs_csv": False,
        "triggers": r"\b(weather|forecasts? (for|at) (the )?(port|city|site)|rain\w*|wind speed|temperature (at|in)"
                    r"|sea conditions|storms?)\b",
    },
    "current_date": {
        "fn": current_date,
        "description": "Today's date, for deadlines, validity periods and 'how long until' questions.",
        "args": {},
        "needs_csv": False,
        "triggers": r"\b(today'?s?|current date|as of now|deadlines?|days? (left|remaining|until)|how long until"
                    r"|expir\w*|still valid|overdue|due date|arriv\w* by|by when)\b",
    },
}


def run_tool(name: str, args: dict, docs: list[Document], allowed: list[str]) -> dict:
    if name not in allowed:
        raise ToolError(f"tool '{name}' is not attached to this agent")
    if not isinstance(args, dict):
        raise ToolError("args must be an object")
    return REGISTRY[name]["fn"](args, docs)
