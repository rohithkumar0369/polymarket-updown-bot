"""Small read-only web page showing the paper bot's health and results.

    python dashboard.py                 # http://127.0.0.1:8787
    python dashboard.py --port 9000

It only listens on 127.0.0.1. On the server, open it through an SSH tunnel:

    ssh -N -L 8787:127.0.0.1:8787 deploy@<server>    # then browse http://localhost:8787

It reads data/paper/ and, where available, systemd and the service log. It never
places orders or changes any file.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import subprocess
import time
import tomllib
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import settings
import switches

HERE = Path(__file__).parent
DATA = HERE / "data" / "paper"
SERVICE = "polymarket-paper"
MODEL_UPDATE_TS = datetime(2026, 12, 5, 7, 11, tzinfo=timezone.utc).timestamp()  # 60s-TWAP model
SERVER_SINCE_TS = datetime(2026, 12, 17, 13, 33, tzinfo=timezone.utc).timestamp()  # moved to the server
EDGE_CHANGE_TS = datetime(2026, 12, 18, 5, 55, tzinfo=timezone.utc).timestamp()   # min_edge 0.05 -> 0.08
STRATEGY_TS = datetime(2026, 12, 18, 12, 18, tzinfo=timezone.utc).timestamp()     # favourite rule on


# ------------------------------------------------------------------ stats

def _f(x, default=0.0) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def stats(rows: list[dict]) -> dict:
    """Win rate vs break-even, P&L, t-stat and max drawdown for settled trades."""
    n = len(rows)
    pnl = [_f(r["pnl"]) for r in rows]
    out = {"n": n, "pnl": round(sum(pnl), 2)}
    if not n:
        return out
    m = sum(pnl) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in pnl) / (n - 1)) if n > 1 else 0.0
    eq = peak = dd = 0.0
    for x in pnl:
        eq += x
        peak = max(peak, eq)
        dd = max(dd, peak - eq)
    out.update(
        won=sum(r["outcome"] == r["side"] for r in rows) / n,
        breakeven=sum(_f(r["avg_price"]) for r in rows) / n,
        model=sum(_f(r["p_model"]) for r in rows) / n,
        staked=round(sum(_f(r["cost"]) for r in rows), 2),
        t=round(m / sd * math.sqrt(n), 2) if sd else None,
        max_dd=round(dd, 2),
    )
    return out


def summarize(trades: list[dict], now: float, server_since: float | None = None,
              open_positions: int = 0, markets: list[tuple[str, str]] = ()) -> dict:
    settled = [r for r in trades if r.get("outcome")]
    settled.sort(key=lambda r: _f(r["opened_at"]))

    def since(ts):
        return [r for r in settled if _f(r["opened_at"]) >= ts]

    segments = [("All trades", settled),
                ("Updated model (Dec 5 on)", since(MODEL_UPDATE_TS)),
                ("Favourite rule (Dec 18 on)", since(STRATEGY_TS)),
                ("Model, min edge 8% (Dec 18)", [r for r in since(EDGE_CHANGE_TS)
                                                 if _f(r["opened_at"]) < STRATEGY_TS]),
                ("Last 7 days", since(now - 7 * 86400)),
                ("Last 24 hours", since(now - 86400))]
    if server_since:
        segments.insert(2, ("On the server", since(server_since)))

    eq, curve = 0.0, []
    for r in settled:
        eq += _f(r["pnl"])
        curve.append([round(_f(r.get("settled_at") or r["opened_at"])), round(eq, 2)])

    days: dict[str, list[float]] = {}
    for r in settled:
        d = datetime.fromtimestamp(_f(r["opened_at"]), timezone.utc).strftime("%Y-%m-%d")
        days.setdefault(d, []).append(_f(r["pnl"]))

    # each coin + timeframe judged on its own, under the current settings only
    current = since(STRATEGY_TS)
    keys = sorted(set(markets) | {(r["asset"], r.get("timeframe") or "5m") for r in current},
                  key=lambda k: (k[1] != "5m", k))
    by_market = [{"name": f"{a.upper()} {tf}",
                  **stats([r for r in current if r["asset"] == a and (r.get("timeframe") or "5m") == tf])}
                 for a, tf in keys]

    recent = [{
        "opened": round(_f(r["opened_at"])),
        "asset": f'{r["asset"].upper()} {r.get("timeframe") or "5m"}', "side": r["side"],
        "price": round(_f(r["avg_price"]), 3), "model": round(_f(r["p_model"]), 3),
        "cost": round(_f(r["cost"]), 2), "outcome": r["outcome"], "pnl": round(_f(r["pnl"]), 2),
    } for r in settled[-25:][::-1]]

    return {
        "segments": [{"name": k, **stats(v)} for k, v in segments],
        "assets": [{"name": a.upper(), **stats([r for r in settled if r["asset"] == a])}
                   for a in sorted({r["asset"] for r in settled})],
        "markets": by_market,
        "curve": curve,
        "days": [{"day": d, "n": len(v), "pnl": round(sum(v), 2)} for d, v in sorted(days.items())][-30:],
        "recent": recent,
        "open": open_positions,
        "last_trade": round(_f(settled[-1]["opened_at"])) if settled else None,
    }


# ------------------------------------------------------------------ health

def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def service_info(service: str = SERVICE) -> dict:
    out = _run(["systemctl", "show", service, "-p", "ActiveState", "-p", "ActiveEnterTimestamp",
                "-p", "NRestarts", "-p", "MemoryCurrent", "-p", "UnitFileState"])
    kv = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
    started = None
    if kv.get("ActiveEnterTimestamp"):
        try:
            started = datetime.strptime(kv["ActiveEnterTimestamp"], "%a %Y-%m-%d %H:%M:%S %Z") \
                .replace(tzinfo=timezone.utc).timestamp()
        except ValueError:
            pass
    mem = kv.get("MemoryCurrent", "")
    return {"state": kv.get("ActiveState") or "unknown", "started": started,
            "enabled": kv.get("UnitFileState") != "disabled",
            "restarts": int(kv["NRestarts"]) if kv.get("NRestarts", "").isdigit() else None,
            "memory_mb": round(int(mem) / 2**20) if mem.isdigit() else None}


def log_lines(n: int = 40, service: str = SERVICE) -> list[str]:
    out = _run(["journalctl", "-u", service, "-n", str(n), "--no-pager", "-o", "cat"])
    return out.splitlines()[-n:]


def _last(lines: list[str], pattern: str) -> int:
    """Index of the last line matching pattern, or -1."""
    rx = re.compile(pattern)
    return max((i for i, line in enumerate(lines) if rx.search(line)), default=-1)


def health(svc: dict, logs: list[str], now: float, warmup_min: float = 20.0) -> dict:
    """One headline state: good / warning / critical, with a plain reason."""
    sig = DATA / "signals.csv"
    sig_age = now - sig.stat().st_mtime if sig.exists() else None
    backup = _last(logs, r"using Binance directly") > _last(logs, r"VistaPex spot prices are back")
    base = {"feed": "Binance backup" if backup else "VistaPex", "signals_age": sig_age}

    def state(level, label, reason):
        return {"level": level, "label": label, "reason": reason, **base}

    if svc["state"] not in ("active", "unknown"):
        return state("critical", "Stopped", f"the service is {svc['state']}")
    if not switches.is_on("bot"):
        return state("warning", "Switched off", "no new trades until switched on (open ones still settle)")
    if _last(logs, r"STOPPED") >= 0:
        return state("critical", "Stopped by loss limit", "the drawdown limit was reached")
    # the bot prints two status lines; the price one has "clean history" or "waiting"
    i = _last(logs, r"status \| .*(clean history|waiting for prices|STALE)")
    status = logs[i] if i >= 0 else ""
    if "STALE" in status:
        return state("warning", "Price feed down", "no fresh prices in the last status check")
    hist = [float(x) for x in re.findall(r"\((\d+)m clean history", status)]
    if logs and (not status or "waiting for prices" in status or (hist and min(hist) < warmup_min)):
        have = f" ({min(hist):.0f} of {warmup_min:.0f} min so far)" if hist else ""
        return state("warning", "Warming up", f"collecting price history before trading{have}")
    # it writes market data only for windows it isn't already in, so a few quiet
    # minutes are normal; two full 5-minute windows with nothing is not
    if sig_age is not None and sig_age > 720:
        return state("warning", "Quiet", f"no market data written for {sig_age / 60:.0f} min")
    return state("good", "Running", "watching markets and trading")


def mm_summary(rows: list[dict], capital: float, loss_limit: float) -> dict:
    """Market maker results: one row per settled 5-minute window it traded in."""
    pnl = [_f(r["pnl"]) for r in rows]
    n, total = len(pnl), sum(pnl)
    eq = peak = dd = 0.0
    for x in pnl:
        eq += x
        peak = max(peak, eq)
        dd = max(dd, peak - eq)
    sd = math.sqrt(sum((x - total / n) ** 2 for x in pnl) / (n - 1)) if n > 1 else 0.0
    held = sum(_f(r["up_shares"]) + _f(r["down_shares"]) for r in rows)
    return {"windows": n, "fills": sum(int(_f(r["fills"])) for r in rows),
            "volume": round(sum(_f(r["volume_usd"]) for r in rows), 2), "pnl": round(total, 2),
            "t": round(total / n / sd * math.sqrt(n), 2) if sd else None, "max_dd": round(dd, 2),
            "paired": 2 * sum(_f(r["paired"]) for r in rows) / held if held else None,
            "capital": capital, "equity": round(capital + total, 2),
            "stop_at": round(capital - loss_limit, 2), "stopped": total <= -loss_limit}


def mm_snapshot() -> dict | None:
    """The paper market maker (config-mm.toml), or None if it isn't set up here."""
    path = HERE / "config-mm.toml"
    try:
        raw = tomllib.loads(path.read_text()).get("mm", {})
    except (OSError, tomllib.TOMLDecodeError):
        return None
    capital = _f(raw.get("starting_capital_usd"), 100.0)
    dd = settings.current("mm", {"max_drawdown_pct": _f(raw.get("max_drawdown_pct"), 0.5)})["mm_drawdown"][0]
    limit = min(_f(raw.get("max_loss_usd"), math.inf), capital * dd)
    svc = service_info("polymarket-mm")
    if not svc["enabled"] and svc["state"] != "active":
        return None                      # switched off on purpose: don't show or alert on it
    f = HERE / str(raw.get("data_dir", "data/mm-paper")) / "windows.csv"
    rows = list(csv.DictReader(f.open(newline=""))) if f.exists() else []
    return {"service": svc, "logs": log_lines(12, "polymarket-mm"),
            "on": switches.is_on("mm"),
            **mm_summary(rows, capital, limit)}


def read_trades() -> list[dict]:
    if not (DATA / "trades.csv").exists():
        return []
    with open(DATA / "trades.csv", newline="") as f:
        return list(csv.DictReader(f))


def snapshot() -> dict:
    now = time.time()
    trades = read_trades()
    try:
        cfg = tomllib.loads((HERE / "config.toml").read_text())
    except (OSError, tomllib.TOMLDecodeError):
        cfg = {}
    capital = cfg.get("starting_capital_usd", 100.0)
    cfg = {**cfg, **{f: v for n, (b, f, *_r) in settings.SETTINGS.items()
                     if b == "bot" and (v := settings.overrides().get(n)) is not None}}
    try:                                               # open positions live in state.json
        open_positions = len(json.loads((DATA / "state.json").read_text()).get("open", []))
    except (OSError, ValueError):
        open_positions = 0
    svc = service_info()
    logs = log_lines()
    return {"now": now, "capital": capital, "service": svc, "mm": mm_snapshot(),
            "health": health(svc, logs, now, cfg.get("warmup_minutes", 20.0)),
            "logs": logs[-12:],
            **summarize(trades, now, SERVER_SINCE_TS if svc["started"] else None, open_positions,
                        [(a, tf) for a in cfg.get("assets", []) for tf in cfg.get("timeframes", [])])}


# ------------------------------------------------------------------ web

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/api/summary"):
            body, ctype = json.dumps(snapshot()).encode(), "application/json"
        elif self.path in ("/", "/index.html"):
            body, ctype = PAGE.encode(), "text/html; charset=utf-8"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):                       # keep the journal quiet
        pass


PAGE = (HERE / "dashboard.html").read_text() if (HERE / "dashboard.html").exists() else ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=int(os.environ.get("DASHBOARD_PORT", 8787)))
    args = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"dashboard on http://127.0.0.1:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
