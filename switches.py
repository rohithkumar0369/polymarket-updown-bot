"""ON/OFF switches for the two bots, kept in data/switches.json.

    {"bot": true, "mm": false}

OFF means: open no new trades (normal bot) or post no new quotes (market maker).
Positions already open still settle, and prices keep being collected, so turning a
bot back ON needs no warm-up. A missing file or key means ON.

Flip them from Telegram (/bot_off, /mm_on, ...) or here:

    python switches.py                  # show
    python switches.py mm off
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

PATH = Path(__file__).parent / "data" / "switches.json"
NAMES = {"bot": "Normal bot", "mm": "Market maker"}
_cache: dict = {"mtime": None, "data": {}}


def _read() -> dict:
    try:
        mtime = PATH.stat().st_mtime
    except OSError:
        return {}
    if mtime != _cache["mtime"]:
        try:
            _cache["data"] = json.loads(PATH.read_text())
        except (OSError, ValueError):
            return _cache["data"]           # half-written file: keep the last good read
        _cache["mtime"] = mtime
    return _cache["data"]


def is_on(name: str) -> bool:
    return bool(_read().get(name, True))


def set_on(name: str, on: bool) -> None:
    if name not in NAMES:
        raise ValueError(f"unknown switch {name!r}; use one of {list(NAMES)}")
    data = dict(_read())
    data[name] = bool(on)
    PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, PATH)                   # atomic, so a bot never reads half a file


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] in NAMES and sys.argv[2] in ("on", "off"):
        set_on(sys.argv[1], sys.argv[2] == "on")
    elif len(sys.argv) != 1:
        sys.exit(__doc__)
    for k, label in NAMES.items():
        print(f"{label}: {'ON' if is_on(k) else 'OFF'}")


if __name__ == "__main__":
    main()
