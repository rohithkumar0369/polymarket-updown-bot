"""Backtest the probability model on past 5-minute windows.

Uses Binance 1-second prices (public, free) and the official result of each
window (from VistaPex). For every window it asks the model for P(Up) at several
moments, exactly as the live bot would with what it knew at that moment, then
scores those odds against what actually happened. Lower Brier / log loss is better.

Settlement rule (checked against 320 official results, 99.4% match): Up wins if
the average price over the last 60 seconds of the window is >= the average over
the 60 seconds before it opened (the official "open price").

    python backtest.py --days 3
    python backtest.py --days 7 --assets btc

Downloads are cached in data/backtest/, so re-runs are fast.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from model import prob_up, realized_vol, realized_vol_horizon

HERE = Path(__file__).parent
CACHE = HERE / "data" / "backtest"
BINANCE = "https://api.binance.com/api/v3/klines"
VISTAPEX = "https://prediction.vistapex.io/api/markets/"
DUR = 300
CHECKPOINTS = (20, 60, 120, 180, 240, 270)     # seconds into the window
MIN_SIGMA = 6e-5


@dataclass(frozen=True)
class Variant:
    name: str
    twap_w: float = 60.0           # closing average length used by the model
    horizon_s: float = 120.0       # volatility measured over changes this long
    lookback_s: float = 1800.0     # volatility lookback
    vol_mult: float = 1.0          # scale applied to the volatility estimate


VARIANTS = [
    Variant("live config before this change (30s close avg, 120s vol)", twap_w=30, horizon_s=120),
    Variant("60s close avg, 120s vol", twap_w=60, horizon_s=120),
    Variant("60s close avg, 60s vol", twap_w=60, horizon_s=60),
    Variant("60s close avg, 30s vol", twap_w=60, horizon_s=30),
    Variant("60s close avg, 240s vol", twap_w=60, horizon_s=240),
]


# ------------------------------------------------------------------ data

async def _klines_hour(c: httpx.AsyncClient, sem, asset: str, hour: int) -> dict[int, float]:
    path = CACHE / f"{asset}-1s-{hour}.json"
    if path.exists():
        return {int(k): v for k, v in json.loads(path.read_text()).items()}
    out: dict[int, float] = {}
    async with sem:
        for part in range(4):                            # 1000 rows per request
            t0 = hour + part * 900
            r = await c.get(BINANCE, params=dict(symbol=f"{asset.upper()}USDT", interval="1s",
                                                 startTime=t0 * 1000, endTime=(t0 + 900) * 1000 - 1,
                                                 limit=1000))
            r.raise_for_status()
            for row in r.json():
                out[int(row[0]) // 1000] = float(row[4])
    if hour + 3600 < time.time() - 60:                   # only cache complete hours
        path.write_text(json.dumps(out))
    return out


async def _result(c: httpx.AsyncClient, sem, asset: str, start: int, cache: dict):
    key = f"{asset}-{start}"
    if key in cache:
        return cache[key]
    async with sem:
        try:
            r = await c.get(VISTAPEX + f"{asset}-updown-5m-{start}")
            m = r.json()
            m = m.get("data", m) or {}
        except Exception:
            return None
    res, open_px = m.get("resolution"), m.get("cryptoOpenPrice")
    if res not in ("YES", "NO") or not open_px:
        return None
    cache[key] = [res == "YES", float(open_px)]
    return cache[key]


async def load(asset: str, days: float) -> tuple[list[float | None], int, list[tuple[int, bool, float]]]:
    """Per-second Binance closes (forward-filled) and resolved windows."""
    CACHE.mkdir(parents=True, exist_ok=True)
    end = int(time.time()) // DUR * DUR - DUR            # last fully settled-ish window
    first = end - int(days * 86400)
    t0 = (first - 2400) // 3600 * 3600                   # room for the volatility lookback
    hours = list(range(t0, end + 3600, 3600))
    sem = asyncio.Semaphore(6)
    rpath = CACHE / f"results-{asset}.json"
    rcache = json.loads(rpath.read_text()) if rpath.exists() else {}
    async with httpx.AsyncClient(timeout=30, headers={"User-Agent": "Mozilla/5.0"}) as c:
        parts = await asyncio.gather(*(_klines_hour(c, sem, asset, h) for h in hours))
        starts = list(range(first, end, DUR))
        results = await asyncio.gather(*(_result(c, sem, asset, s, rcache) for s in starts))
    rpath.write_text(json.dumps(rcache))
    ticks: dict[int, float] = {}
    for p in parts:
        ticks.update(p)
    px: list[float | None] = []
    last = None
    for t in range(t0, end + DUR):
        last = ticks.get(t, last)
        px.append(last)
    wins = [(s, r[0], r[1]) for s, r in zip(starts, results) if r]
    return px, t0, wins


# ------------------------------------------------------------------ model replay

def _sigma(px, t0, t, v: Variant) -> float:
    a = int(t - v.lookback_s) - t0
    samples = [px[i] for i in range(max(a, 0), int(t) - t0 + 1, 5) if px[i]]
    if v.horizon_s > 5:
        s = realized_vol_horizon(samples, 5.0, round(v.horizon_s / 5))
    else:
        s = realized_vol(samples, 5.0)
    return max(s * v.vol_mult, MIN_SIGMA)


def _avg(px, t0, a, b) -> float | None:
    xs = [px[i] for i in range(int(a) - t0, int(b) - t0) if px[i]]
    return sum(xs) / len(xs) if xs else None


def replay(px, t0, wins, v: Variant) -> list[tuple[int, float, bool]]:
    """(seconds into window, model P(Up), went up) for every window and checkpoint."""
    out = []
    for start, up, open_px in wins:
        pre = _avg(px, t0, start - 60, start)
        if not pre:
            continue
        basis = open_px / pre                            # Chainlink USD vs Binance USDT
        for e in CHECKPOINTS:
            now = start + e
            spot = px[now - t0]
            if not spot:
                continue
            left = DUR - e
            W = v.twap_w
            realized = None
            if left < W:
                realized = _avg(px, t0, start + DUR - W, now)
                realized = realized * basis if realized else None
            p = prob_up(spot=spot * basis, price_to_beat=open_px, seconds_left=left,
                        sigma_per_sqrt_s=_sigma(px, t0, now, v), twap_window_s=W,
                        realized_avg_in_window=realized)
            out.append((e, min(max(p, 1e-4), 1 - 1e-4), up))
    return out


def score(rows) -> tuple[float, float]:
    brier = sum((p - y) ** 2 for _, p, y in rows) / len(rows)
    ll = -sum(math.log(p if y else 1 - p) for _, p, y in rows) / len(rows)
    return brier, ll


def calibration(rows) -> str:
    bins = [(0, .1), (.1, .3), (.3, .45), (.45, .55), (.55, .7), (.7, .9), (.9, 1.01)]
    parts = []
    for lo, hi in bins:
        rs = [(p, y) for _, p, y in rows if lo <= p < hi]
        if len(rs) >= 20:
            parts.append(f"{lo:.0%}-{min(hi, 1):.0%}: said {sum(p for p, _ in rs) / len(rs):.0%} "
                         f"won {sum(y for _, y in rs) / len(rs):.0%} (n={len(rs)})")
    return "\n      ".join(parts)


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=float, default=3)
    ap.add_argument("--assets", nargs="+", default=["btc", "sol"])
    args = ap.parse_args()
    for asset in args.assets:
        px, t0, wins = await load(asset, args.days)
        ups = sum(w[1] for w in wins)
        print(f"\n{asset.upper()}: {len(wins)} resolved windows over {args.days:g} days "
              f"({ups / max(len(wins), 1):.0%} went Up)")
        base = None
        for v in VARIANTS:
            rows = replay(px, t0, wins, v)
            b, ll = score(rows)
            base = base or b
            late = [r for r in rows if r[0] >= 180]
            bl, _ = score(late)
            print(f"  {v.name:58s} Brier {b:.4f} ({(b / base - 1) * 100:+.1f}%) | log loss {ll:.4f}"
                  f" | last 2 min: Brier {bl:.4f}")
        best = min(VARIANTS, key=lambda v: score(replay(px, t0, wins, v))[0])
        print(f"  best: {best.name}\n    calibration (model said vs actually won):\n      "
              + calibration(replay(px, t0, wins, best)))


if __name__ == "__main__":
    asyncio.run(main())
