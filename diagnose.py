"""Feed diagnostic: is our price late, or scaled wrong, compared with what the market sees?

No orders are placed. Every second, for each asset, it records:
  - how late our price ticks arrive (our clock minus the exchange's timestamp),
  - how old the order book is,
  - the price the market's odds imply: the spot at which our model would agree
    with the market's mid price, and how far that is from our price.

The lead/lag test then asks: is the market's implied price closest to our price
now, or to our price some seconds LATER? If later, the market sees moves before
we do and every "edge" we find is just our lag.

    python bot.py --diagnose                # 30 minutes, then prints the report
    python bot.py --diagnose --minutes 60
    python bot.py --diagnose-report [file]  # re-print the report for a saved run
"""

from __future__ import annotations

import asyncio
import bisect
import csv
import logging
import math
import statistics
import time
from datetime import datetime
from pathlib import Path

from model import prob_up

log = logging.getLogger("diagnose")

LAGS_S = [-10, -5, -2, 0, 1, 2, 3, 5, 8, 10, 15, 20, 30]
MIN_HISTORY_S = 300          # price history for volatility; also lets the price scale settle
MAX_SPREAD = 0.10            # ignore books whose bid/ask gap is too wide to read a mid
FIELDS = ["time", "asset", "timeframe", "slug", "seconds_left", "spot", "price_to_beat",
          "sigma", "p_model", "market_up", "up_bid", "up_ask", "implied_spot", "offset_bp",
          "market_sigma", "tick_lag_ms", "since_last_tick_s", "book_age_s", "basis"]


def implied_spot(p_target: float, *, spot: float, ptb: float, left: float,
                 sigma: float, window_s: float) -> float | None:
    """The spot price at which the model's P(Up) equals the market's.
    None if the market's odds are outside what a ±2% move could explain."""
    def f(x: float) -> float:
        return prob_up(spot=x, price_to_beat=ptb, seconds_left=left,
                       sigma_per_sqrt_s=sigma, twap_window_s=window_s)

    lo, hi = spot * 0.98, spot * 1.02
    if not f(lo) <= p_target <= f(hi):
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        if f(mid) < p_target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def implied_sigma(p_target: float, *, spot: float, ptb: float, left: float,
                  window_s: float) -> float | None:
    """The volatility at which the model's P(Up) equals the market's.
    None when the price is too close to the open for the odds to say anything."""
    if abs(spot / ptb - 1) < 5e-5:
        return None

    def f(s: float) -> float:
        return prob_up(spot=spot, price_to_beat=ptb, seconds_left=left,
                       sigma_per_sqrt_s=s, twap_window_s=window_s)

    lo, hi = 1e-6, 2e-3               # more volatility pulls the odds toward 50%
    ahead = spot > ptb
    if not min(f(lo), f(hi)) <= p_target <= max(f(lo), f(hi)):
        return None
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        if (f(mid) > p_target) == ahead:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)


def book_mid(book) -> tuple[float | None, float | None, float | None]:
    bid = max((float(l.price) for l in book.bids), default=None)
    ask = min((float(l.price) for l in book.asks), default=None)
    if bid is None or ask is None or ask - bid > MAX_SPREAD or ask < bid:
        return None, bid, ask
    return (bid + ask) / 2, bid, ask


class Diagnoser:
    def __init__(self, bot, out_dir: Path, minutes: float, source: str):
        self.bot, self.cfg, self.feed = bot, bot.cfg, bot.feed
        self.minutes = minutes
        out_dir.mkdir(parents=True, exist_ok=True)
        self.path = out_dir / f"{source}-{datetime.now():%Y%m%d-%H%M}.csv"
        self.rows: list[dict] = []
        # volatility over h-second changes needs ~3h of prices (see realized_vol_horizon)
        # and sample under the same conditions the bot trades in: after its warm-up
        self.min_history_s = max(MIN_HISTORY_S, 3 * bot.cfg.vol_horizon_seconds + 60,
                                 bot.cfg.warmup_minutes * 60)

    async def run(self) -> str:
        cfg = self.cfg
        feed_task = asyncio.create_task(self.feed.run())
        t_end = time.time() + self.minutes * 60
        last_status = time.time()
        log.info("DIAGNOSE (no orders) for %.0f min | assets %s | timeframes %s | writing %s",
                 self.minutes, cfg.assets, cfg.timeframes, self.path)
        log.info("collecting %d s of prices first (for volatility)", self.min_history_s)
        try:
            with self.path.open("w", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=FIELDS)
                writer.writeheader()
                while time.time() < t_end:
                    if feed_task.done():
                        feed_task.result()
                    now = time.time()
                    for asset in cfg.assets:
                        for tf in cfg.timeframes:
                            try:
                                row = await self.sample(asset, tf, now)
                            except Exception as e:
                                log.debug("sample %s %s failed: %s", asset, tf, e)
                                row = None
                            if row:
                                self.rows.append(row)
                                writer.writerow(row)
                    fh.flush()
                    if now - last_status > 120:
                        last_status = now
                        for line in quick_status(self.rows):
                            log.info("so far | %s", line)
                    await asyncio.sleep(max(0.0, 1.0 - (time.time() - now)))
        finally:
            feed_task.cancel()
        return "\n".join(report(self.rows, str(self.path)))

    async def sample(self, asset: str, tf: str, now: float) -> dict | None:
        from bot import PRICE_GAP_S, WINDOW_SECONDS

        cfg, sym = self.cfg, f"{asset}/usd"
        if not self.feed.is_fresh(sym):
            return None
        series = self.feed.series[sym]
        since = series.clean_since(PRICE_GAP_S)
        clean = now - since if since is not None else 0.0
        if clean < self.min_history_s:
            return None
        dur = WINDOW_SECONDS[tf]
        start = int(now // dur) * dur
        end, W = start + dur, cfg.twap_w(tf)
        left = end - now
        # Before the closing average starts, the odds depend only on the spot,
        # so they can be turned back into a price. Skip the first seconds too.
        if left <= W + 5 or now - start < 5:
            return None
        win = await self.bot.get_window(asset, tf, start)
        if win is None:
            return None
        ptb = win.price_to_beat or series.twap(start - W, start)
        if not ptb:
            return None
        book = await self.bot.client.get_order_book(asset_id=win.up_id)
        mid, bid, ask = book_mid(book)
        if mid is None or not 0.03 < mid < 0.97:
            return None
        # read our price at the moment the book arrived, so both are compared at one instant
        now = time.time()
        left = end - now
        if left <= W + 5:
            return None
        spot = series.last
        lookback = min(cfg.vol_lookback_minutes * 60, clean)
        sigma = max(series.sigma(lookback, horizon_s=cfg.vol_horizon_seconds), cfg.min_sigma)
        p_model = prob_up(spot=spot, price_to_beat=ptb, seconds_left=left,
                          sigma_per_sqrt_s=sigma, twap_window_s=W)
        imp = implied_spot(mid, spot=spot, ptb=ptb, left=left, sigma=sigma, window_s=W)
        if imp is None:
            return None
        msig = implied_sigma(mid, spot=spot, ptb=ptb, left=left, window_s=W)
        lag = self.feed.lag.recent(sym, 10.0, now)
        book_ts = getattr(book, "timestamp", None)
        if book_ts and book_ts > 1e12:
            book_ts /= 1000.0
        basis = getattr(self.feed, "basis", {}).get(sym)
        return {
            "time": round(now, 3), "asset": asset, "timeframe": tf, "slug": win.slug,
            "seconds_left": round(left, 1), "spot": round(spot, 6), "price_to_beat": round(ptb, 6),
            "sigma": f"{sigma:.3e}", "p_model": round(p_model, 4), "market_up": round(mid, 4),
            "up_bid": bid, "up_ask": ask, "implied_spot": round(imp, 6),
            "offset_bp": round((imp / spot - 1) * 1e4, 3),
            "market_sigma": "" if msig is None else f"{msig:.3e}",
            "tick_lag_ms": "" if lag is None else round(lag * 1000),
            "since_last_tick_s": round(now - series.last_time, 2),
            "book_age_s": "" if not book_ts else round(now - float(book_ts), 2),
            "basis": "" if basis is None else f"{basis:.6f}",
        }


# ------------------------------------------------------------------ analysis

def _num(row: dict, key: str) -> float | None:
    v = row.get(key)
    if v in (None, ""):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def lead_lag(rows: list[dict]) -> dict[int, float]:
    """Median gap (bp) between the market's implied price at t and OUR price at t+k.
    The k with the smallest gap is how far the market is ahead of our feed."""
    by_asset: dict[str, list[tuple[float, float]]] = {}
    for r in rows:
        by_asset.setdefault(r["asset"], []).append((_num(r, "time"), _num(r, "spot")))
    for v in by_asset.values():
        v.sort()
    out = {}
    for k in LAGS_S:
        errs = []
        for r in rows:
            pts = by_asset[r["asset"]]
            t = _num(r, "time") + k
            i = bisect.bisect_left(pts, (t, -math.inf))
            best = min((pts[j] for j in (i - 1, i) if 0 <= j < len(pts)),
                       key=lambda p: abs(p[0] - t), default=None)
            if best is None or abs(best[0] - t) > 1.5:
                continue
            errs.append(abs(math.log(_num(r, "implied_spot") / best[1])) * 1e4)
        if len(errs) >= 30:
            out[k] = statistics.median(errs)
    return out


def _market_sigma(r: dict) -> float | None:
    """Saved value, or worked out from the row (runs recorded before it was saved)."""
    if r.get("market_sigma") not in (None, ""):
        return _num(r, "market_sigma")
    if "market_sigma" in r:
        return None
    W = 60.0           # both timeframes settle on a 60s average (see config.toml)
    try:
        return implied_sigma(_num(r, "market_up"), spot=_num(r, "spot"),
                             ptb=_num(r, "price_to_beat"), left=_num(r, "seconds_left"),
                             window_s=W)
    except (TypeError, ValueError):
        return None


def quick_status(rows: list[dict]) -> list[str]:
    lines = []
    for asset in sorted({r["asset"] for r in rows}):
        rs = [r for r in rows if r["asset"] == asset]
        lags = [x for x in (_num(r, "tick_lag_ms") for r in rs) if x is not None]
        offs = [_num(r, "offset_bp") for r in rs]
        lines.append(f"{asset.upper()}: {len(rs)} samples | tick delay median "
                     f"{statistics.median(lags):.0f} ms | market's price vs ours: median "
                     f"{statistics.median(offs):+.1f} bp, typical size "
                     f"{statistics.median([abs(o) for o in offs]):.1f} bp" if lags else
                     f"{asset.upper()}: {len(rs)} samples")
    return lines or ["no usable samples yet"]


def report(rows: list[dict], path: str = "") -> list[str]:
    out = [f"FEED DIAGNOSTIC{' | ' + path if path else ''}"]
    if len(rows) < 60:
        return out + [f"only {len(rows)} usable samples; run longer (30+ min)."]
    t0, t1 = min(_num(r, "time") for r in rows), max(_num(r, "time") for r in rows)
    out.append(f"{len(rows)} samples over {(t1 - t0) / 60:.0f} min (1 bp = 0.01% of the price)")
    verdicts = []

    out.append("")
    out.append("1. How late our price ticks arrive (needs your Mac clock in sync):")
    for asset in sorted({r["asset"] for r in rows}):
        rs = [r for r in rows if r["asset"] == asset]
        lags = [x for x in (_num(r, "tick_lag_ms") for r in rs) if x is not None]
        quiet = [x for x in (_num(r, "since_last_tick_s") for r in rs) if x is not None]
        if lags:
            med = statistics.median(lags)
            out.append(f"   {asset.upper()}: median {med:.0f} ms, 90% under {_pct(lags, .9):.0f} ms"
                       f" | time since last tick: median {statistics.median(quiet):.1f}s")
            if med > 1000:
                verdicts.append(f"{asset.upper()} ticks arrive ~{med / 1000:.1f}s late.")
    ages = [x for x in (_num(r, "book_age_s") for r in rows) if x is not None]
    if ages:
        out.append(f"   order book age: median {statistics.median(ages):.1f}s, "
                   f"90% under {_pct(ages, .9):.1f}s (1s resolution)")

    out.append("")
    out.append("2. Where the market's odds put the price, vs our price (+ = market thinks higher):")
    for asset in sorted({r["asset"] for r in rows}):
        rs = [r for r in rows if r["asset"] == asset]
        offs = [_num(r, "offset_bp") for r in rs]
        size = statistics.median([abs(o) for o in offs])
        gap = statistics.median([abs(_num(r, "p_model") - _num(r, "market_up")) for r in rs])
        # A wrong price scale shifts the offset the same way whichever side is leading;
        # wrong volatility flips its sign with the leading side. Averaging the two
        # sides' medians cancels the volatility part and leaves the scale part.
        above = [_num(r, "offset_bp") for r in rs if _num(r, "spot") > _num(r, "price_to_beat")]
        below = [_num(r, "offset_bp") for r in rs if _num(r, "spot") < _num(r, "price_to_beat")]
        scale = (statistics.median(above) + statistics.median(below)) / 2 if above and below else None
        out.append(f"   {asset.upper()}: typical size {size:.1f} bp | when above the open "
                   f"{statistics.median(above) if above else float('nan'):+.1f} bp, below "
                   f"{statistics.median(below) if below else float('nan'):+.1f} bp | model vs market "
                   f"odds differ by {gap * 100:.1f} points (median)")
        if scale is not None:
            out.append(f"         -> price scale error {scale:+.1f} bp (the part that doesn't depend "
                       f"on which side is leading)")
            if abs(scale) > 1.5:
                verdicts.append(f"{asset.upper()}: our price sits {abs(scale):.1f} bp "
                                f"{'below' if scale > 0 else 'above'} the market's "
                                f"(a scale/basis error, not noise).")

    out.append("")
    out.append("3. Volatility: what the market's odds imply vs what the model uses:")
    for asset in sorted({r["asset"] for r in rows}):
        rs = [r for r in rows if r["asset"] == asset]
        ratios = [m / _num(r, "sigma") for r in rs
                  if (m := _market_sigma(r)) and _num(r, "sigma")]
        if len(ratios) < 30:
            continue
        med = statistics.median(ratios)
        ahead = [(_num(r, "offset_bp") > 0) == (_num(r, "spot") > _num(r, "price_to_beat"))
                 for r in rs if abs(_num(r, "offset_bp")) > 0.3]
        out.append(f"   {asset.upper()}: market / model = {med:.2f}x (middle half "
                   f"{_pct(ratios, .25):.2f}-{_pct(ratios, .75):.2f}) | market more sure of the "
                   f"leading side in {sum(ahead) / max(len(ahead), 1):.0%} of disagreements")
        if med < 0.9 or med > 1.1:
            verdicts.append(f"{asset.upper()}: the model's volatility is {1 / med:.2f}x the market's "
                            f"-> it {'overrates' if med < 1 else 'underrates'} the side that is behind.")

    out.append("")
    out.append("4. Lead/lag: gap between the market's implied price NOW and our price k seconds later")
    out.append("   (smallest gap = how far ahead of our feed the market is):")
    for asset in sorted({r["asset"] for r in rows}):
        ll = lead_lag([r for r in rows if r["asset"] == asset])
        if not ll:
            continue
        best = min(ll, key=ll.get)
        out.append(f"   {asset.upper()}: " + "  ".join(
            f"{k:+d}s:{v:.1f}{'*' if k == best else ''}" for k, v in ll.items()))
        if best > 0 and 0 in ll and ll[best] < 0.9 * ll[0]:
            verdicts.append(f"{asset.upper()}: the market is ~{best}s ahead of our price "
                            f"(gap shrinks {ll[0]:.1f} -> {ll[best]:.1f} bp when we wait {best}s).")

    out.append("")
    out.append("VERDICT")
    feed_issues = [v for v in verdicts if "volatility" not in v]
    if verdicts:
        out += [f" - {v}" for v in verdicts]
        if feed_issues:
            out.append(" -> The market sees the price before we do (or more accurately). Our "
                       "'edge' is mostly that gap; this strategy can't win on this feed.")
        else:
            out.append(" -> The price feed is fine; the model's odds are off. Adjust "
                       "vol_horizon_seconds in config.toml and re-run --diagnose.")
    else:
        out.append(" - Our price is on time and matches the market's view.")
        out.append(" -> The disagreement is about odds (volatility / model shape), not the price. "
                   "That part is fixable; compare 'model vs market odds' above.")
    return out


def load_rows(path: Path) -> list[dict]:
    with path.open() as fh:
        return [r for r in csv.DictReader(fh) if r.get("implied_spot")]
