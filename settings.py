"""Settings you can change while the bots run (from Telegram: /set, /reset, /config).

Changes are saved in data/settings.json and override config.toml / config-mm.toml.
Each bot re-reads the file every loop, so a change takes effect within seconds and
needs no restart (and no warm-up). /reset puts a setting back to its config-file value.
Every change is also appended to data/settings_history.csv, so results can later be
split by the settings in force.

    python settings.py                          # show overrides
    python settings.py set daily_loss 150
    python settings.py reset all
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

DATA = Path(__file__).parent / "data"
PATH = DATA / "settings.json"
HISTORY = DATA / "settings_history.csv"

# short name -> (bot, config field, kind, min, max, description)
#   bot "bot" = normal bot (config.toml), "mm" = market maker (config-mm.toml [mm])
#   kind "usd" | "pct" | "int" | "price"
SETTINGS: dict[str, tuple[str, str, str, float, float, str]] = {
    "daily_loss":   ("bot", "daily_loss_limit",   "usd",   0,    1000, "Normal bot: daily loss cap (0 = off)"),
    "daily_alert":  ("bot", "daily_loss_alert",   "usd",   0,    1000, "Normal bot: alert when today's loss passes this (0 = off)"),
    "fav_min":      ("bot", "fav_min_price",      "price", 0.5,  0.99, "Favourite rule: lowest price to buy at"),
    "fav_max":      ("bot", "fav_max_price",      "price", 0.5,  0.99, "Favourite rule: highest price to buy at"),
    "fav_left":     ("bot", "fav_min_seconds_left", "int", 0,    900,  "Favourite rule: min seconds left in the window"),
    "max_drawdown": ("bot", "max_drawdown_pct",   "pct",   0.05, 1.0,  "Normal bot: total stop, share of starting capital"),
    "min_edge":     ("bot", "min_edge",           "pct",   0.0,  0.5,  "Normal bot: min expected profit per $1 to buy"),
    "stake":        ("bot", "stake_usd",          "usd",   1,    50,   "Normal bot: max spent per trade"),
    "max_open":     ("bot", "max_open_positions", "int",   1,    20,   "Normal bot: max positions open at once"),
    "max_price":    ("bot", "max_entry_price",    "price", 0.5,  0.99, "Normal bot: never pay more than this per share"),
    "min_price":    ("bot", "min_entry_price",    "price", 0.01, 0.5,  "Normal bot: never buy below this per share"),
    "mm_drawdown":  ("mm",  "max_drawdown_pct",   "pct",   0.05, 1.0,  "Market maker: stop after losing this share of capital"),
    "mm_quote":     ("mm",  "quote_usd",          "usd",   1,    50,   "Market maker: cash per quote"),
    "mm_min_price": ("mm",  "min_buy_price",      "price", 0.05, 0.95, "Market maker: never buy a side priced below this"),
    "mm_max_price": ("mm",  "max_buy_price",      "price", 0.05, 0.99, "Market maker: never buy a side priced above this"),
    "mm_inventory": ("mm",  "max_inventory_usd",  "usd",   5,    200,  "Market maker: max loss per window if wrong"),
    "mm_window":    ("mm",  "max_window_usd",     "usd",   5,    200,  "Market maker: max spent per window"),
}

_cache: dict = {"mtime": None, "data": {}}


def overrides() -> dict:
    """{short name: value} currently in force; empty if none."""
    try:
        mtime = PATH.stat().st_mtime
    except OSError:
        return {}
    if mtime != _cache["mtime"]:
        try:
            _cache["data"] = {k: v for k, v in json.loads(PATH.read_text()).items() if k in SETTINGS}
        except (OSError, ValueError):
            return _cache["data"]
        _cache["mtime"] = mtime
    return _cache["data"]


def parse(name: str, text: str) -> float:
    """Validate a value typed in Telegram. Percentages take '8%' or '0.08'."""
    if name not in SETTINGS:
        raise ValueError(f"unknown setting '{name}'. Send /config to see the list.")
    _, _, kind, lo, hi, _ = SETTINGS[name]
    t = text.strip().replace("$", "").replace(",", "")
    try:
        v = float(t[:-1]) / 100 if t.endswith("%") else float(t)
    except ValueError:
        raise ValueError(f"'{text}' is not a number") from None
    if kind == "pct" and not t.endswith("%") and v > 1:
        v /= 100                                   # "8" means 8%
    if kind == "int":
        if v != int(v):
            raise ValueError(f"{name} must be a whole number")
        v = int(v)
    if not lo <= v <= hi:
        raise ValueError(f"{name} must be between {fmt(name, lo)} and {fmt(name, hi)}")
    return v


def fmt(name: str, v) -> str:
    kind = SETTINGS[name][2]
    if v is None:
        return "–"
    if name in ("daily_loss", "daily_alert") and not v:
        return "off"
    return {"usd": f"${v:,.2f}", "pct": f"{v * 100:g}%", "int": f"{int(v)}",
            "price": f"{v:.2f}"}[kind]


def _write(data: dict) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    tmp = PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, PATH)


def _history(name: str, old, new, who: str) -> None:
    new_file = not HISTORY.exists()
    with HISTORY.open("a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["ts", "setting", "old", "new", "by"])
        w.writerow([round(time.time()), name, "" if old is None else old, "" if new is None else new, who])


def set_value(name: str, value, who: str = "cli") -> None:
    data = dict(overrides())
    _history(name, data.get(name), value, who)
    data[name] = value
    _write(data)


def reset(name: str, who: str = "cli") -> list[str]:
    data = dict(overrides())
    names = list(data) if name == "all" else [name]
    for n in names:
        if n not in SETTINGS:
            raise ValueError(f"unknown setting '{n}'")
        if n in data:
            _history(n, data.pop(n), None, who)
    _write(data)
    return names


def apply(bot: str, target, base: dict) -> list[str]:
    """Set target's fields to override-or-config values. Returns human-readable changes.

    `base` holds the config-file values ({field: value}) captured at startup.
    """
    ov, changes = overrides(), []
    for name, (b, field, *_rest) in SETTINGS.items():
        if b != bot or field not in base:
            continue
        want = ov.get(name, base[field])
        if getattr(target, field) != want:
            changes.append(f"{name} {fmt(name, getattr(target, field))} -> {fmt(name, want)}"
                           + ("" if name in ov else " (config file)"))
            setattr(target, field, want)
    return changes


def base_of(bot: str, target) -> dict:
    return {f: getattr(target, f) for b, f, *_ in SETTINGS.values() if b == bot and hasattr(target, f)}


def current(bot: str, file_values: dict) -> dict:
    """{short name: (value in force, config-file value)} for display, given raw file values."""
    ov = overrides()
    return {n: (ov.get(n, file_values.get(f)), file_values.get(f))
            for n, (b, f, *_) in SETTINGS.items() if b == bot}


def main() -> None:
    a = sys.argv[1:]
    if len(a) == 3 and a[0] == "set":
        set_value(a[1], parse(a[1], a[2]))
    elif len(a) == 2 and a[0] == "reset":
        reset(a[1])
    elif a:
        sys.exit(__doc__)
    print(json.dumps(overrides(), indent=1) or "{}")


if __name__ == "__main__":
    main()
