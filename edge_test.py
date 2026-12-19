"""Does any signal predict 5-minute results BETTER than the market's own price?

Uses every market price the paper runs recorded (signals.csv: best ask of Up and
Down every ~10s), the official result of each window, and Binance 1-second
prices with taker buy/sell volume at those same moments.

For each candidate signal it fits   P(Up) = logistic(a + b*logit(market) + c*signal)
on the earlier 70% of windows and scores it on the later 30% it has never seen.
If a signal carries information the market hasn't priced, out-of-sample log loss
drops below the market-only fit. A trading simulation (fees included) on the
unseen windows shows whether that would have made money.

    python edge_test.py
"""

from __future__ import annotations

import asyncio
import csv
import glob
import json
import math
import random
import statistics as st
import time
from pathlib import Path

import httpx

HERE = Path(__file__).parent
CACHE = HERE / "data" / "backtest"
BINANCE = "https://api.binance.com/api/v3/klines"
VISTAPEX = "https://prediction.vistapex.io/api/markets/"
FEE_RATE, BUILDER = 0.07, 0.005
MIN_EDGE = 0.05


# ------------------------------------------------------------------ data

def load_moments() -> list[dict]:
    files = sorted(set(glob.glob(str(HERE / "data" / "paper*" / "**" / "signals.csv"), recursive=True)))
    by: dict[tuple, dict] = {}
    for f in files:
        for r in csv.DictReader(open(f)):
            if "-5m-" not in r["slug"] or not r.get("best_ask"):
                continue
            by.setdefault((r["slug"], r["time"]), {})[r["side"]] = r
    out = []
    for (slug, t), v in by.items():
        if "Up" not in v or "Down" not in v:
            continue
        ua, da = float(v["Up"]["best_ask"]), float(v["Down"]["best_ask"])
        if not (0 < ua < 1 and 0 < da < 1) or ua + da > 1.08:
            continue
        u = v["Up"]
        out.append(dict(slug=slug, asset=slug.split("-")[0], t=float(t),
                        start=int(slug.rsplit("-", 1)[1]), left=float(u["seconds_left"]),
                        ua=ua, da=da, mkt=(ua + 1 - da) / 2, spot=float(u["spot"]),
                        ptb=float(u["price_to_beat"]), sigma=float(u["sigma"])))
    return out


async def _hour(c, sem, asset: str, hour: int) -> dict[int, tuple]:
    path = CACHE / f"{asset}-1sv-{hour}.json"
    if path.exists():
        return {int(k): tuple(v) for k, v in json.loads(path.read_text()).items()}
    out = {}
    async with sem:
        for part in range(4):
            t0 = hour + part * 900
            r = await c.get(BINANCE, params=dict(symbol=f"{asset.upper()}USDT", interval="1s",
                                                 startTime=t0 * 1000, endTime=(t0 + 900) * 1000 - 1,
                                                 limit=1000))
            r.raise_for_status()
            for k in r.json():   # close, volume, taker-buy volume
                out[int(k[0]) // 1000] = (float(k[4]), float(k[5]), float(k[9]))
    if hour + 3600 < time.time() - 60:
        path.write_text(json.dumps(out))
    return out


async def _result(c, sem, slug: str, cache: dict):
    if slug in cache:
        return
    async with sem:
        try:
            m = (await c.get(VISTAPEX + slug)).json()
            m = m.get("data", m) or {}
            if m.get("resolution") in ("YES", "NO"):
                cache[slug] = m["resolution"] == "YES"
        except Exception:
            pass


async def fetch(moments: list[dict]):
    CACHE.mkdir(parents=True, exist_ok=True)
    rpath = CACHE / "results-signals.json"
    results = json.loads(rpath.read_text()) if rpath.exists() else {}
    need = {(m["asset"], int(m["t"] - 300) // 3600 * 3600) for m in moments} | \
           {(m["asset"], int(m["t"]) // 3600 * 3600) for m in moments}
    sem = asyncio.Semaphore(6)
    async with httpx.AsyncClient(timeout=30, headers={"User-Agent": "Mozilla/5.0"}) as c:
        keys = sorted(need)
        parts = await asyncio.gather(*(_hour(c, sem, a, h) for a, h in keys))
        await asyncio.gather(*(_result(c, sem, s, results) for s in {m["slug"] for m in moments}))
    rpath.write_text(json.dumps(results))
    ticks: dict[str, dict[int, tuple]] = {}
    for (a, _), p in zip(keys, parts):
        ticks.setdefault(a, {}).update(p)
    return ticks, results


# ------------------------------------------------------------------ features

def features(m: dict, tk: dict[int, tuple]) -> dict | None:
    t = int(m["t"])

    def close(s):
        for k in range(s, s - 30, -1):
            if k in tk:
                return tk[k][0]
        return None

    now = close(t)
    if not now:
        return None
    f = {}
    sig = max(m["sigma"], 3e-5)
    for k in (10, 30, 60, 120):
        then = close(t - k)
        if not then:
            return None
        f[f"ret{k}"] = math.log(now / then) / (sig * math.sqrt(k))     # in standard deviations
    for k in (30, 60):
        v = sum(tk[s][1] for s in range(t - k + 1, t + 1) if s in tk)
        b = sum(tk[s][2] for s in range(t - k + 1, t + 1) if s in tk)
        f[f"flow{k}"] = (2 * b - v) / v if v > 0 else 0.0               # +1 all buys, -1 all sells
    return f


GROUPS = {
    "market only (recalibrated)": [],
    "+ momentum 10s": ["ret10"],
    "+ momentum 30s": ["ret30"],
    "+ momentum 60s": ["ret60"],
    "+ momentum 120s": ["ret120"],
    "+ buy/sell pressure 30s": ["flow30"],
    "+ buy/sell pressure 60s": ["flow60"],
    "+ everything": ["ret10", "ret30", "ret60", "ret120", "flow30", "flow60"],
}


# ------------------------------------------------------------------ stats (no numpy)

def logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def sigm(z: float) -> float:
    return 1 / (1 + math.exp(-max(min(z, 30), -30)))


def fit_logistic(X: list[list[float]], y: list[int], l2: float = 1e-3) -> list[float]:
    k = len(X[0])
    w = [0.0] * k
    for _ in range(30):                                   # Newton steps
        g = [l2 * wi for wi in w]
        H = [[(l2 if i == j else 0.0) for j in range(k)] for i in range(k)]
        for xi, yi in zip(X, y):
            p = sigm(sum(a * b for a, b in zip(w, xi)))
            d, s = p - yi, p * (1 - p)
            for i in range(k):
                g[i] += d * xi[i]
                for j in range(i, k):
                    H[i][j] += s * xi[i] * xi[j]
        for i in range(k):
            for j in range(i):
                H[i][j] = H[j][i]
        step = _solve(H, g)
        w = [a - b for a, b in zip(w, step)]
        if max(abs(s) for s in step) < 1e-8:
            break
    return w


def _solve(A, b):
    n = len(b)
    M = [row[:] + [bi] for row, bi in zip(A, b)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        for r in range(n):
            if r != c and M[c][c]:
                f = M[r][c] / M[c][c]
                M[r] = [a - f * b for a, b in zip(M[r], M[c])]
    return [M[i][n] / M[i][i] if M[i][i] else 0.0 for i in range(n)]


def design(rows, cols):
    return [[1.0, logit(r["mkt"])] + [r["f"][c] for c in cols] for r in rows]


def logloss(ps, ys):
    return -st.mean(math.log(min(max(p if y else 1 - p, 1e-6), 1)) for p, y in zip(ps, ys))


def boot_ci(test, p_a, p_b, n=500):
    """95% range of the log-loss improvement (a - b), resampling whole windows."""
    wins: dict[str, list[int]] = {}
    for i, r in enumerate(test):
        wins.setdefault(r["slug"], []).append(i)
    keys = list(wins)
    rnd = random.Random(0)
    diffs = []
    for _ in range(n):
        idx = [i for k in (rnd.choice(keys) for _ in keys) for i in wins[k]]
        ys = [test[i]["y"] for i in idx]
        diffs.append(logloss([p_a[i] for i in idx], ys) - logloss([p_b[i] for i in idx], ys))
    diffs.sort()
    return diffs[int(.025 * n)], diffs[int(.975 * n)]


def simulate(test, probs) -> tuple[int, float, float, float]:
    """First qualifying trade per window, either side, fees included. Returns
    (trades, win rate, return on cost, t-stat across windows)."""
    taken, rets, wins = set(), [], 0
    for r, p in sorted(zip(test, probs), key=lambda x: x[0]["t"]):
        if r["slug"] in taken or not 20 <= r["left"] <= 280:
            continue
        for side_p, ask, won in ((p, r["ua"], r["y"]), (1 - p, r["da"], 1 - r["y"])):
            if ask < 0.15 or ask > 0.85:
                continue
            cost = ask * (1 + BUILDER) / (1 - FEE_RATE * (1 - ask))    # per share actually kept
            if side_p / cost - 1 >= MIN_EDGE:
                taken.add(r["slug"])
                rets.append((won - cost) / cost)
                wins += won
                break
    if len(rets) < 2:
        return len(rets), 0.0, 0.0, 0.0
    t = st.mean(rets) / (st.stdev(rets) / math.sqrt(len(rets)))
    return len(rets), wins / len(rets), st.mean(rets), t


# ------------------------------------------------------------------ main

async def main() -> None:
    moments = load_moments()
    print(f"recorded market prices: {len(moments)} moments")
    ticks, results = await fetch(moments)
    rows = []
    for m in moments:
        if m["slug"] not in results or m["left"] < 20:
            continue
        f = features(m, ticks.get(m["asset"], {}))
        if f:
            rows.append({**m, "f": f, "y": int(results[m["slug"]])})
    slugs = sorted({r["slug"] for r in rows}, key=lambda s: int(s.rsplit("-", 1)[1]))
    cut = set(slugs[: int(len(slugs) * 0.7)])
    train = [r for r in rows if r["slug"] in cut]
    test = [r for r in rows if r["slug"] not in cut]
    print(f"usable: {len(rows)} moments in {len(slugs)} windows | fit on earliest "
          f"{len(cut)} windows ({len(train)} moments), test on the later "
          f"{len(slugs) - len(cut)} ({len(test)} moments)\n")
    ys = [r["y"] for r in test]
    raw = [r["mkt"] for r in test]
    print(f"  {'raw market price':30s} test log loss {logloss(raw, ys):.4f}  Brier "
          f"{st.mean((p - y) ** 2 for p, y in zip(raw, ys)):.4f}")
    base_p = None
    preds = {}
    for name, cols in GROUPS.items():
        w = fit_logistic(design(train, cols), [r["y"] for r in train])
        p = [sigm(sum(a * b for a, b in zip(w, x))) for x in design(test, cols)]
        preds[name] = p
        ll = logloss(p, ys)
        line = (f"  {name:30s} test log loss {ll:.4f}  Brier "
                f"{st.mean((a - y) ** 2 for a, y in zip(p, ys)):.4f}")
        if base_p is None:
            base_p = p
            line += f"   (market weight b = {w[1]:.2f}; 1.00 = market already right)"
        else:
            lo, hi = boot_ci(test, base_p, p)
            gain = logloss(base_p, ys) - ll
            sig = "REAL" if lo > 0 else "noise"
            line += (f"   gain {gain:+.4f} (95% range {lo:+.4f} to {hi:+.4f}: {sig})"
                     f" | weights {', '.join(f'{c}={v:+.2f}' for c, v in zip(cols, w[2:]))}")
        print(line)

    print("\nTrading simulation on the unseen windows (1 trade per window, fees included, "
          f"edge >= {MIN_EDGE:.0%}):")
    for name in ("market only (recalibrated)", "+ everything"):
        n, wr, roi, t = simulate(test, preds[name])
        print(f"  {name:30s} {n:4d} trades | won {wr:.0%} | return {roi:+.1%} per trade | t-stat {t:+.2f}")
    best = min((k for k in GROUPS if GROUPS[k]), key=lambda k: logloss(preds[k], ys))
    if best != "+ everything":
        n, wr, roi, t = simulate(test, preds[best])
        print(f"  {best:30s} {n:4d} trades | won {wr:.0%} | return {roi:+.1%} per trade | t-stat {t:+.2f}")


if __name__ == "__main__":
    asyncio.run(main())
