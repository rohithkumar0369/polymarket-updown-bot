"""Paper market maker v2: Polymarket's own data, model fair value, skew, toxic-flow pause.

    python bot.py --market-make          # when config-mm.toml has engine = "polymarket"

Differences from mm.py (v1, VistaPex data, quotes around the book midpoint):

* Data straight from Polymarket's public market stream (order books + every trade) and
  Binance's public spot stream. No account, no orders: this is a simulation.
* Fair value from the same probability model as the normal bot (spot vs the window's
  opening 60s TWAP, volatility, time left). Quotes sit a half-spread either side of it.
* Inventory skew: holding more Up lowers both quotes (keener to sell Up, less keen to
  buy more), and vice versa.
* Toxic-flow pause: after several fills on the same side in a short time, that side
  stops quoting for a while. Fast spot moves pull all quotes.
* Post-only: a quote never crosses the book, so it never pays a taker fee.
* Fills are simulated from real trades: a quote waits behind the size already at its
  price and fills only when trades eat through that queue, or when price trades
  through it. Order placement and cancels take `latency_s`.
* Maker rebates (a share of taker fees) are estimated and reported separately; the
  headline P&L leaves them out.

Prices: Up and Down are two tokens whose books mirror each other (an Up bid at p is
the same as a Down ask at 1-p). Everything here is expressed on the Up side.
"""

from __future__ import annotations

import asyncio
import csv
import json
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import websockets

import settings
import switches
from model import prob_up, taker_fee_usd
from price_feed import PriceSeries

log = logging.getLogger("mm2")
EPS = 1e-9
WINDOW_S = {"5m": 300, "15m": 900}
POLY_WS = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
BINANCE_WS = "wss://stream.binance.com:9443/stream?streams="
BINANCE_REST = "https://api.binance.com/api/v3/klines"


@dataclass
class MM2Config:
    timeframes: list = field(default_factory=lambda: ["15m", "5m"])
    starting_capital_usd: float = 500.0
    max_drawdown_pct: float = 0.5
    max_loss_usd: float = math.inf
    data_dir: str = "data/mm-poly"
    quote_usd: float = 5.0            # cash per quote
    max_inventory_usd: float = 15.0   # max loss per window if the result goes against us
    # Only ever buy a side inside this price band. In 1,682 fills (Dec 18), buying the
    # cheap side (<0.45) lost 29% of what it spent; the favoured side (0.60-0.90) made 7%.
    min_buy_price: float = 0.65
    max_buy_price: float = 0.90
    # Stop buying in a window once this much is spent there. Windows with 5+ fills lost
    # heavily (price whipping through the quotes); windows with 1-4 fills made money.
    max_window_usd: float = 15.0
    # record every open window's best Up bid/ask to data/tape/prices.csv this often (0 = off);
    # used to test exit rules for the normal bot on complete price paths
    tape_s: float = 5.0
    # Margin scales with how far fair value would move if spot ticked this many basis points
    # against the quote: cancels take latency_s to land, and fills in that gap were the main
    # loss (Dec 20). Each side quotes max(half_spread, that shift) away from fair. 0 = off.
    risk_move_bp: float = 3.0
    # Markets not to quote, as "coin-timeframe" (e.g. "sol-15m"). They stay tracked, so the
    # price tape keeps recording them, but no quotes go out.
    paused_markets: list = field(default_factory=list)
    half_spread: float = 0.02         # quote this far either side of fair value
    skew: float = 0.03                # shift quotes this much at full inventory
    start_after_s: float = 10.0
    stop_before_s: float = 60.0
    latency_s: float = 0.3            # place/cancel delay (server near Polymarket)
    pull_move_bp: float = 3.0         # pull quotes when spot moves this many bp...
    pull_window_s: float = 2.0        # ...within this many seconds
    toxic_fills: int = 3              # this many same-side fills...
    toxic_window_s: float = 30.0      # ...within this many seconds...
    toxic_pause_s: float = 60.0       # ...pause that side this long
    vol_lookback_s: float = 1800.0
    vol_horizon_s: float = 30.0
    min_sigma: float = 6e-5
    twap_window_s: float = 60.0
    tick: float = 0.01
    poll_s: float = 0.25

    @classmethod
    def from_dict(cls, d: dict) -> "MM2Config":
        return cls(**{k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__})

    @property
    def loss_limit(self) -> float:
        return min(self.max_loss_usd, self.starting_capital_usd * self.max_drawdown_pct)


# ---------------------------------------------------------------- books

class Book:
    """One token's order book: {price: size} per side."""

    def __init__(self):
        self.bids: dict[float, float] = {}
        self.asks: dict[float, float] = {}

    def snapshot(self, bids, asks) -> None:
        self.bids = {round(float(l["price"]), 4): float(l["size"]) for l in bids}
        self.asks = {round(float(l["price"]), 4): float(l["size"]) for l in asks}

    def change(self, side: str, price: float, size: float) -> None:
        book = self.bids if side.upper() == "BUY" else self.asks
        p = round(price, 4)
        if size <= EPS:
            book.pop(p, None)
        else:
            book[p] = size

    def best_bid(self):
        return max(self.bids) if self.bids else None

    def best_ask(self):
        return min(self.asks) if self.asks else None


def up_view(up: Book, down: Book) -> tuple[float | None, float | None]:
    """Best bid / ask for Up, merging the Down book's mirror (Up bid p == Down ask 1-p)."""
    bids = [x for x in (up.best_bid(), None if down.best_ask() is None else 1 - down.best_ask())
            if x is not None]
    asks = [x for x in (up.best_ask(), None if down.best_bid() is None else 1 - down.best_bid())
            if x is not None]
    return (round(max(bids), 4) if bids else None, round(min(asks), 4) if asks else None)


def queue_at(up: Book, down: Book, side: str, p: float) -> float:
    """Size already resting at Up price p on our side (we join behind it)."""
    p, q = round(p, 4), round(1 - p, 4)
    if side == "bid":
        return up.bids.get(p, 0.0) + down.asks.get(q, 0.0)
    return up.asks.get(p, 0.0) + down.bids.get(q, 0.0)


def trade_on_up(is_up_token: bool, taker_side: str, price: float) -> tuple[str, float]:
    """A trade as seen on the Up side: ('sell', p) hits Up bids at p; ('buy', p) lifts Up asks."""
    buy = taker_side.upper() == "BUY"
    if is_up_token:
        return ("buy" if buy else "sell"), price
    return ("sell" if buy else "buy"), round(1 - price, 4)   # buying Down = selling Up


# ---------------------------------------------------------------- quotes

@dataclass
class Quote:
    side: str                  # "bid" = buy Up; "ask" = sell Up, i.e. buy Down at 1-price
    price: float
    size: float
    live_from: float
    queue_ahead: float
    live_until: float = math.inf
    filled: float = 0.0
    fair0: float | None = None     # diagnostics: fair value and spot when the quote was priced
    spot0: float | None = None

    @property
    def remaining(self) -> float:
        return max(self.size - self.filled, 0.0)

    def live(self, t: float) -> bool:
        return self.live_from <= t < self.live_until and self.remaining > EPS


def fill_from_trade(q: Quote, taker: str, price: float, size: float, t: float) -> float:
    """Shares of q filled by one real trade (taker 'buy'/'sell' at Up price). Mutates q."""
    if not q.live(t):
        return 0.0
    if q.side == "bid" and taker == "sell":
        better = price < q.price - EPS          # traded below us: we were ahead of that level
        same = abs(price - q.price) < EPS
    elif q.side == "ask" and taker == "buy":
        better = price > q.price + EPS
        same = abs(price - q.price) < EPS
    else:
        return 0.0
    if better:
        got = min(q.remaining, size)
    elif same:
        q.queue_ahead -= size
        got = min(q.remaining, max(0.0, -q.queue_ahead))
        q.queue_ahead = max(q.queue_ahead, 0.0) if got <= EPS else 0.0
    else:
        return 0.0
    q.filled += got
    return got


def quote_prices(fair: float, inv: float, best_bid, best_ask, m: MM2Config,
                 half_bid: float | None = None, half_ask: float | None = None) -> tuple:
    """(bid, ask) on the Up book, or None for a side. inv in [-1, 1]: + = long Up.

    half_bid / half_ask widen one side beyond m.half_spread (never narrow it)."""
    r = fair - m.skew * max(-1.0, min(1.0, inv))
    t = m.tick
    bid = math.floor((r - max(m.half_spread, half_bid or 0.0)) / t + EPS) * t
    ask = math.ceil((r + max(m.half_spread, half_ask or 0.0)) / t - EPS) * t
    if best_ask is not None:
        bid = min(bid, best_ask - t)             # post-only: never cross
    if best_bid is not None:
        ask = max(ask, best_bid + t)
        bid = min(bid, best_bid + t)             # at most one tick better than the best bid
    if best_ask is not None:
        ask = max(ask, best_ask - t)             # at most one tick better than the best ask
    bid = round(bid, 2) if 0.02 <= bid <= 0.98 else None
    ask = round(ask, 2) if 0.02 <= ask <= 0.98 else None
    if bid is not None and ask is not None and bid >= ask - EPS:
        return None, None
    return bid, ask


# ---------------------------------------------------------------- windows

@dataclass
class Window:
    asset: str
    tf: str
    slug: str
    start: int
    end: int
    up_id: str
    down_id: str
    fee_rate: float
    rebate_rate: float
    up: Book = field(default_factory=Book)
    down: Book = field(default_factory=Book)
    quotes: list = field(default_factory=list)
    up_sh: float = 0.0
    down_sh: float = 0.0
    cost: float = 0.0
    fills: int = 0
    volume_usd: float = 0.0
    rebate: float = 0.0
    recent: list = field(default_factory=list)       # (time, side) of our fills
    paused: dict = field(default_factory=dict)       # side -> until
    settled: bool = False
    open_px: float | None = None
    recovered: bool = False          # rebuilt from fills.csv after a restart: settle only
    last_requote: float = 0.0

    def loss_if(self, winner: str) -> float:
        return self.cost - (self.up_sh if winner == "Up" else self.down_sh)

    def pnl_if(self, winner: str) -> float:
        return (self.up_sh if winner == "Up" else self.down_sh if winner == "Down"
                else 0.5 * (self.up_sh + self.down_sh)) - self.cost


class PolyMarketMaker:
    def __init__(self, assets: list[str], m: MM2Config, out_dir: Path):
        self.assets, self.m, self.dir = assets, m, out_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.spot = {a: PriceSeries(max_age_s=2 * 3600) for a in assets}
        self.windows: dict[str, Window] = {}
        self.by_token: dict[str, tuple[Window, bool]] = {}
        self.total = sum(float(r["pnl"]) for r in self._rows("windows.csv"))
        self.http = httpx.AsyncClient(timeout=15)
        # one Polymarket connection per coin: a single one overflows when markets get busy
        self.subscribed: dict[str, set[str]] = {a: set() for a in assets}
        self.ws: dict[str, object] = {}
        self.stopped = False
        self.requoted_at: dict[str, float] = {}
        self._sigma: dict[str, tuple[float, float]] = {}
        self.seen = self.ignored = 0
        self.recover()

    def recover(self) -> None:
        """Rebuild positions that were open when the process last stopped.

        Every fill is written to fills.csv at once, but a window only reaches windows.csv
        when it settles. Fills whose window never settled (a restart in between) are
        rebuilt here so they still settle and count, instead of silently vanishing.
        """
        done = {r["slug"] for r in self._rows("windows.csv")}
        n = 0
        for f in self._rows("fills.csv"):
            slug = f["slug"]
            if slug in done:
                continue
            w = self.windows.get(slug)
            if w is None:
                parts = slug.split("-")                  # btc-updown-15m-1797594300
                if len(parts) != 4 or parts[2] not in WINDOW_S:
                    continue
                start = int(parts[3])
                w = self.windows[slug] = Window(parts[0], parts[2], slug, start,
                                                start + WINDOW_S[parts[2]], "", "", 0.0, 0.0,
                                                recovered=True)
                n += 1
            sh, usd = float(f["shares"]), float(f["usd"])
            if f["side"] == "bid":
                w.up_sh += sh
            else:
                w.down_sh += sh
            w.cost += usd
            w.volume_usd += usd
            w.fills += 1
        if n:
            log.info("recovered %d unsettled window(s) from fills.csv after a restart", n)

    # ---- files
    def _rows(self, name):
        p = self.dir / name
        return list(csv.DictReader(p.open())) if p.exists() else []

    def _append(self, name, row):
        p = self.dir / name
        new = not p.exists()
        with p.open("a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)

    def tape(self, now: float) -> None:
        """One row per open window: the price path, kept outside the run folder."""
        rows = []
        for w in self.windows.values():
            if w.recovered or not w.start <= now < w.end:
                continue
            bb, ba = up_view(w.up, w.down)
            if bb is None and ba is None:
                continue
            rows.append([round(now, 1), w.slug, round(w.end - now), "" if bb is None else bb,
                         "" if ba is None else ba, self.spot[w.asset].last or ""])
        if not rows:
            return
        d = Path(__file__).parent / "data" / "tape"
        d.mkdir(parents=True, exist_ok=True)
        f = d / "prices.csv"
        new = not f.exists()
        with f.open("a", newline="") as fh:
            wr = csv.writer(fh)
            if new:
                wr.writerow(["time", "slug", "seconds_left", "up_bid", "up_ask", "spot"])
            wr.writerows(rows)

    @property
    def equity(self) -> float:
        return self.m.starting_capital_usd + self.total

    def cash_in_use(self) -> float:
        return sum(w.cost for w in self.windows.values() if not w.settled)

    # ---- spot prices (Binance)
    async def prefill(self) -> None:
        """Last ~16 minutes of 1s prices, so volatility is ready at once."""
        for a in self.assets:
            try:
                r = await self.http.get(BINANCE_REST, params={"symbol": f"{a.upper()}USDT",
                                                              "interval": "1s", "limit": 1000})
                for k in r.json():
                    self.spot[a].add(k[0] / 1000 + 1, float(k[4]))
            except Exception as e:
                log.warning("could not prefill %s prices: %s", a, e)

    async def run_binance(self) -> None:
        url = BINANCE_WS + "/".join(f"{a}usdt@bookTicker" for a in self.assets)
        backoff = 1.0
        while True:
            try:
                async with websockets.connect(url, ping_interval=20, max_size=2**20) as ws:
                    log.info("Binance spot feed connected")
                    backoff, last = 1.0, {}
                    async for raw in ws:
                        d = json.loads(raw).get("data") or {}
                        a = str(d.get("s", "")).lower().removesuffix("usdt")
                        if a in self.spot:
                            now = time.time()
                            mid = (float(d["b"]) + float(d["a"])) / 2
                            s = self.spot[a]
                            if now - last.get(a, 0) >= 0.2 or not s.px:   # keep 5 points/s...
                                s.add(now, mid)
                                last[a] = now
                            else:
                                s.px[-1] = mid                            # ...but always the latest price
                            # react to spot moves at once, not on the next loop
                            ref = self.requoted_at.get(a)
                            if ref is None or abs(mid / ref - 1) * 1e4 >= 1.0:
                                self.requoted_at[a] = mid
                                for w in list(self.windows.values()):
                                    if w.asset == a and not w.settled and not w.recovered \
                                            and w.start <= now < w.end:
                                        self.requote(w, now)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                log.warning("Binance feed dropped (%s); reconnecting in %.0fs", e, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 30)

    # ---- Polymarket market stream
    async def run_polymarket(self, asset: str) -> None:
        backoff, first = 1.0, True
        while True:
            try:
                # a deep receive queue absorbs bursts; with the default (16) the library
                # stops reading and Polymarket drops us as a "slow consumer"
                # No compression: inflating 8,000+ messages a second fragments native memory
                # (RSS grew ~5 MB/min with flat Python object counts) and costs CPU.
                async with websockets.connect(POLY_WS, ping_interval=None, max_size=2**22,
                                              max_queue=4096, compression=None) as ws:
                    self.ws[asset], self.subscribed[asset] = ws, set()
                    await self._subscribe(asset)
                    (log.info if first else log.debug)("Polymarket market feed connected (%s)",
                                                       asset.upper())
                    first, backoff = False, 1.0
                    pinger = asyncio.create_task(self._ping(ws))
                    try:
                        async for raw in ws:
                            if raw == "PONG":
                                continue
                            self.handle(json.loads(raw), time.time())
                    finally:
                        pinger.cancel()
                # a clean close is us refreshing the subscription: reconnect at once
            except asyncio.CancelledError:
                raise
            except Exception as e:
                log.warning("Polymarket %s feed dropped (%s); reconnecting in %.0fs",
                            asset.upper(), e, backoff)
                self.ws.pop(asset, None)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 30)

    @staticmethod
    async def _ping(ws):
        while True:
            await asyncio.sleep(10)
            await ws.send("PING")

    async def _subscribe(self, asset: str | None = None) -> None:
        if asset is None:
            for a in self.assets:
                await self._subscribe(a)
            return
        ws, subscribed = self.ws.get(asset), self.subscribed[asset]
        want = {t for w in self.windows.values()
                if w.asset == asset and not w.settled and not w.recovered and time.time() < w.end
                for t in (w.up_id, w.down_id)}
        old = sorted(subscribed - want)
        if ws is not None and old:
            # finished markets still stream thousands of updates: stop receiving them
            await ws.send(json.dumps({"assets_ids": old, "operation": "unsubscribe"}))
            subscribed -= set(old)
        new = sorted(want - subscribed)
        if not new or ws is None:
            return
        msg = ({"assets_ids": new, "type": "market"} if not subscribed
               else {"assets_ids": new, "operation": "subscribe"})
        await ws.send(json.dumps(msg))
        subscribed |= set(new)

    def handle(self, msg, now: float) -> None:
        for ev in (msg if isinstance(msg, list) else [msg]):
            kind = ev.get("event_type") or ev.get("type")
            if kind == "book":
                hit = self.by_token.get(str(ev.get("asset_id")))
                if hit:
                    w, is_up = hit
                    (w.up if is_up else w.down).snapshot(ev.get("bids", []), ev.get("asks", []))
            elif kind == "price_change":
                for c in ev.get("price_changes", []):
                    hit = self.by_token.get(str(c.get("asset_id")))
                    self.seen += 1
                    if not hit:
                        self.ignored += 1
                    if hit:
                        w, is_up = hit
                        (w.up if is_up else w.down).change(c["side"], float(c["price"]), float(c["size"]))
            elif kind == "last_trade_price":
                hit = self.by_token.get(str(ev.get("asset_id")))
                if hit:
                    w, is_up = hit
                    taker, p = trade_on_up(is_up, str(ev.get("side", "")), float(ev["price"]))
                    try:
                        ts = float(ev.get("timestamp") or 0)
                        self._ev_lag = now - (ts / 1000 if ts > 1e11 else ts) if ts else None
                    except (TypeError, ValueError):
                        self._ev_lag = None
                    self._fill_src = "trade"
                    self.on_trade(w, taker, p, float(ev.get("size") or 0), now)
                    self._fill_src, self._ev_lag = "crossed", None

    # ---- fills
    def on_trade(self, w: Window, taker: str, price: float, size: float, now: float) -> None:
        for q in w.quotes:
            got = fill_from_trade(q, taker, price, size, now)
            if got > EPS:
                self.record_fill(w, q, got, now)
                size -= got
                if size <= EPS:
                    break

    def check_crossed(self, w: Window, now: float) -> None:
        """A resting quote the book has moved through would have traded."""
        bb, ba = up_view(w.up, w.down)
        for q in w.quotes:
            if not q.live(now):
                continue
            if (q.side == "bid" and ba is not None and ba <= q.price - EPS) or \
               (q.side == "ask" and bb is not None and bb >= q.price + EPS):
                got = q.remaining
                q.filled += got
                self.record_fill(w, q, got, now)

    def record_fill(self, w: Window, q: Quote, got: float, now: float) -> None:
        pay = q.price if q.side == "bid" else 1 - q.price     # we pay this per share (maker: no fee)
        usd = pay * got
        if q.side == "bid":
            w.up_sh += got
        else:
            w.down_sh += got
        w.cost += usd
        w.fills += 1
        w.volume_usd += usd
        w.rebate += w.rebate_rate * taker_fee_usd(got, pay, w.fee_rate)
        w.recent = [(t, s) for t, s in w.recent if now - t <= self.m.toxic_window_s] + [(now, q.side)]
        same = [s for _, s in w.recent if s == q.side]
        if len(same) >= self.m.toxic_fills:
            w.paused[q.side] = now + self.m.toxic_pause_s
            log.info("  %s: %d %s fills in %.0fs, pausing that side %.0fs", w.slug, len(same),
                     q.side, self.m.toxic_window_s, self.m.toxic_pause_s)
        fair = self.fair(w, now)
        log.info("  FILL %s %s %.2f sh @ %.2f (fair %s) | holding Up %.2f / Down %.2f | %ds left",
                 w.slug, "buy Up" if q.side == "bid" else "buy Down", got, pay,
                 "-" if fair is None else f"{fair:.3f}", w.up_sh, w.down_sh, w.end - now)
        s_ = self.spot[w.asset]
        placed = q.live_from - self.m.latency_s
        self._append("fills_debug.csv", {
            "time": round(now, 2), "slug": w.slug, "side": q.side, "up_price": q.price,
            "source": getattr(self, "_fill_src", "crossed"),
            "quote_age_s": round(now - placed, 2),
            "cancel_sent_s_ago": "" if q.live_until == math.inf else round(now - (q.live_until - self.m.latency_s), 2),
            "fair_at_quote": "" if q.fair0 is None else round(q.fair0, 4),
            "fair_now": "" if fair is None else round(fair, 4),
            "spot_at_quote": q.spot0 or "", "spot_now": s_.last or "",
            "spot_age_s": "" if not s_.last_time else round(now - s_.last_time, 2),
            "since_requote_s": round(now - w.last_requote, 2) if w.last_requote else "",
            "trade_event_lag_s": "" if getattr(self, "_ev_lag", None) is None else round(self._ev_lag, 2),
            "loop_lag_s": round(getattr(self, "loop_lag", 0.0), 2)})
        self._append("fills.csv", {
            "time": round(now, 2), "slug": w.slug, "side": q.side, "up_price": q.price,
            "paid_per_share": round(pay, 4), "shares": round(got, 4), "usd": round(usd, 4),
            "fair_up": "" if fair is None else round(fair, 4), "seconds_left": round(w.end - now, 1)})

    # ---- fair value
    def sigma(self, a: str) -> float:
        """30-minute volatility; recomputed at most every 5s (it barely moves faster)."""
        now = time.time()
        t, v = self._sigma.get(a, (0.0, None))
        if v is None or now - t > 5:
            v = max(self.spot[a].sigma(self.m.vol_lookback_s, 5.0, self.m.vol_horizon_s),
                    self.m.min_sigma)
            self._sigma[a] = (now, v)
        return v

    def fair(self, w: Window, now: float, shift_bp: float = 0.0) -> float | None:
        """Chance of Up. shift_bp asks "what if spot were this many basis points higher"."""
        s = self.spot[w.asset]
        if w.open_px is None:
            if now < w.start + 1 or s.max_gap(w.start - self.m.twap_window_s, w.start) > 5:
                return None
            w.open_px = s.twap(w.start - self.m.twap_window_s, w.start)
        if w.open_px is None or s.last is None or now - (s.last_time or 0) > 5:
            return None
        left = w.end - now
        W = self.m.twap_window_s
        realized = s.twap(w.end - W, now) if left < W else None
        return prob_up(spot=s.last * (1 + shift_bp / 1e4), price_to_beat=w.open_px, seconds_left=left,
                       sigma_per_sqrt_s=self.sigma(w.asset), twap_window_s=W,
                       realized_avg_in_window=realized)

    def moving(self, a: str, now: float) -> bool:
        s = self.spot[a]
        then = s.value_at(now - self.m.pull_window_s)
        return s.last is None or then is None or abs(s.last / then - 1) * 1e4 >= self.m.pull_move_bp

    # ---- quoting
    def requote(self, w: Window, now: float) -> None:
        self.check_crossed(w, now)
        w.last_requote = now
        m = self.m
        want = {"bid": None, "ask": None}
        fair = self.fair(w, now)
        if (fair is not None and w.start + m.start_after_s <= now <= w.end - m.stop_before_s
                and self.total > -m.loss_limit and switches.is_on("mm")
                and f"{w.asset}-{w.tf}" not in m.paused_markets
                and not self.moving(w.asset, now)):
            bb, ba = up_view(w.up, w.down)
            inv = (w.loss_if("Down") - w.loss_if("Up")) / max(m.max_inventory_usd, EPS)
            half_bid = half_ask = None
            if m.risk_move_bp > 0:
                lo, hi = self.fair(w, now, -m.risk_move_bp), self.fair(w, now, m.risk_move_bp)
                if lo is not None and hi is not None:
                    half_bid, half_ask = fair - lo, hi - fair     # the hit a small adverse tick does
            bid, ask = quote_prices(fair, inv, bb, ba, m, half_bid, half_ask)
            # never buy the cheap (losing) side or an almost-certain one: price band only
            if bid is not None and not m.min_buy_price - EPS <= bid <= m.max_buy_price + EPS:
                bid = None                                   # bid = buying Up at `bid`
            if ask is not None and not m.min_buy_price - EPS <= 1 - ask <= m.max_buy_price + EPS:
                ask = None                                   # ask = buying Down at 1 - ask
            if w.cost + m.quote_usd > m.max_window_usd + EPS:
                bid = ask = None                             # this window has had its share
            cash_ok = self.cash_in_use() + 2 * m.quote_usd <= self.equity
            if bid is not None and cash_ok and w.loss_if("Down") + m.quote_usd <= m.max_inventory_usd \
                    and now >= w.paused.get("bid", 0):
                want["bid"] = bid
            if ask is not None and cash_ok and w.loss_if("Up") + m.quote_usd <= m.max_inventory_usd \
                    and now >= w.paused.get("ask", 0):
                want["ask"] = ask
        for side in ("bid", "ask"):
            active = [q for q in w.quotes if q.side == side and q.live_until == math.inf
                      and q.remaining > EPS]
            target = want[side]
            keep = [q for q in active if target is not None and abs(q.price - target) < EPS]
            for q in active:
                if q not in keep:
                    q.live_until = now + m.latency_s          # cancel in flight: still hittable
            if target is not None and not keep:
                pay = target if side == "bid" else 1 - target
                size = round(m.quote_usd / pay, 2)
                # everything still fillable (including cancels in flight) counts against the
                # window cap, so two quotes can never both fill past it
                resting = sum(q.remaining * (q.price if q.side == "bid" else 1 - q.price)
                              for q in w.quotes if q.remaining > EPS and q.live_until > now)
                if w.cost + resting + size * pay > m.max_window_usd + 0.01:
                    continue
                w.quotes.append(Quote(side, target, size, live_from=now + m.latency_s,
                                      queue_ahead=queue_at(w.up, w.down, side, target),
                                      fair0=fair, spot0=self.spot[w.asset].last))
        w.quotes = [q for q in w.quotes if q.remaining > EPS and q.live_until > now - 5]

    # ---- markets
    async def discover(self, now: float) -> None:
        for tf in self.m.timeframes:
            dur = WINDOW_S[tf]
            for start in (int(now // dur) * dur, int(now // dur) * dur + dur):
                if start - now > 90:          # only the next window, shortly before it opens
                    continue
                for a in self.assets:
                    slug = f"{a}-updown-{tf}-{start}"
                    if slug in self.windows:
                        continue
                    w = await self._load(a, tf, slug, start, dur)
                    if w:
                        self.windows[slug] = w
                        self.by_token[w.up_id] = (w, True)
                        self.by_token[w.down_id] = (w, False)
        await self._subscribe()

    async def _load(self, a, tf, slug, start, dur) -> Window | None:
        try:
            r = await self.http.get("https://gamma-api.polymarket.com/markets", params={"slug": slug})
            g = r.json()
            g = g[0] if isinstance(g, list) and g else None
        except Exception as e:
            log.debug("market %s not available: %s", slug, e)
            return None
        if not g:
            return None
        ids = json.loads(g["clobTokenIds"]) if isinstance(g.get("clobTokenIds"), str) else g["clobTokenIds"]
        outs = json.loads(g["outcomes"]) if isinstance(g.get("outcomes"), str) else g["outcomes"]
        lab = {str(o).lower(): str(i) for o, i in zip(outs, ids)}
        fs = g.get("feeSchedule") or {}
        return Window(asset=a, tf=tf, slug=slug, start=start, end=start + dur,
                      up_id=lab["up"], down_id=lab["down"],
                      fee_rate=float(fs.get("rate") or 0.0) if g.get("feesEnabled") else 0.0,
                      rebate_rate=float(fs.get("rebateRate") or 0.0))

    async def settle(self, now: float) -> None:
        for slug, w in list(self.windows.items()):
            if w.settled or now < w.end + 30:
                continue
            if w.fills == 0:
                w.settled = True
                continue
            if now - getattr(w, "_checked", 0) < 30:
                continue
            w._checked = now
            try:
                # finished markets only come back when asked for explicitly
                g = (await self.http.get("https://gamma-api.polymarket.com/markets",
                                         params={"slug": slug, "closed": "true"})).json()[0]
            except Exception:
                continue
            prices = json.loads(g["outcomePrices"]) if isinstance(g.get("outcomePrices"), str) \
                else g.get("outcomePrices") or []
            outs = json.loads(g["outcomes"]) if isinstance(g.get("outcomes"), str) else g["outcomes"]
            winner = next((str(o).capitalize() for o, p in zip(outs, prices) if float(p) >= 0.99), None)
            if not g.get("closed") or not winner:
                continue
            w.settled = True
            pnl = w.pnl_if(winner)
            self.total += pnl
            paired = min(w.up_sh, w.down_sh)
            log.info("SETTLED %s %s | fills %d | Up %.2f / Down %.2f (%.2f paired) | cost $%.2f | "
                     "P&L $%+.2f (+ est. rebate $%.2f) | total $%+.2f", slug, winner, w.fills, w.up_sh,
                     w.down_sh, paired, w.cost, pnl, w.rebate, self.total)
            self._append("windows.csv", {
                "slug": slug, "asset": w.asset, "timeframe": w.tf, "winner": winner, "fills": w.fills,
                "up_shares": round(w.up_sh, 4), "down_shares": round(w.down_sh, 4),
                "paired": round(paired, 4), "cost": round(w.cost, 4), "volume_usd": round(w.volume_usd, 4),
                "est_rebate": round(w.rebate, 4), "pnl": round(pnl, 4)})
            if self.total <= -self.m.loss_limit and not self.stopped:
                self.stopped = True
                log.warning("mm STOPPED: lost $%.2f of its $%.2f capital (limit $%.2f); no more quotes",
                            -self.total, self.m.starting_capital_usd, self.m.loss_limit)
        for slug in [s for s, w in self.windows.items() if w.settled and now - w.end > 1800]:
            w = self.windows.pop(slug)
            self.by_token.pop(w.up_id, None)
            self.by_token.pop(w.down_id, None)

    def status(self) -> None:
        rows = self._rows("windows.csv")
        pnl = sum(float(r["pnl"]) for r in rows)
        reb = sum(float(r.get("est_rebate") or 0) for r in rows)
        vol = sum(float(r["volume_usd"]) for r in rows)
        log.info("mm | %d windows with fills | %d fills | $%.2f traded | P&L $%+.2f (est. rebates "
                 "$%.2f more) | sigma %s", len(rows), sum(int(r["fills"]) for r in rows), vol, pnl, reb,
                 " ".join(f"{a.upper()} {self.sigma(a):.1e}" for a in self.assets))
        try:
            rss = int(open("/proc/self/statm").read().split()[1]) * 4096 / 2**20
        except (OSError, ValueError, IndexError):
            rss = 0.0
        log.info("mm | feed: %d tokens subscribed, %d windows in memory, %d book updates "
                 "(%.0f%% for finished markets), memory %.0f MB",
                 sum(len(v) for v in self.subscribed.values()), len(self.windows), self.seen,
                 100 * self.ignored / max(self.seen, 1), rss)
        self.seen = self.ignored = 0
        if log.isEnabledFor(logging.DEBUG) or rss > 110:      # what is holding the memory?
            import collections, gc
            top = collections.Counter(type(o).__name__ for o in gc.get_objects()).most_common(6)
            log.info("mm | objects: %s | quotes %d | spot points %d | book levels %d",
                     ", ".join(f"{k} {v}" for k, v in top),
                     sum(len(w.quotes) for w in self.windows.values()),
                     sum(len(x.ts) for x in self.spot.values()),
                     sum(len(w.up.bids) + len(w.up.asks) + len(w.down.bids) + len(w.down.asks)
                         for w in self.windows.values()))
        log.info("mm | capital $%.2f -> $%.2f | stop at $%.2f%s", self.m.starting_capital_usd,
                 self.equity, self.m.starting_capital_usd - self.m.loss_limit,
                 " | STOPPED (loss limit reached)" if self.total <= -self.m.loss_limit else "")

    async def run(self) -> None:
        base = settings.base_of("mm", self.m)
        for c in settings.apply("mm", self.m, base):
            log.info("setting from Telegram/settings.json: %s", c)
        log.info("PAPER MARKET MAKER v2 (Polymarket data) | %s %s | quote $%.2f | buys only at "
                 "%.2f-%.2f | half-spread %.2f | skew %.2f | latency %.2fs | writing %s", self.assets,
                 self.m.timeframes, self.m.quote_usd, self.m.min_buy_price, self.m.max_buy_price,
                 self.m.half_spread, self.m.skew, self.m.latency_s, self.dir)
        log.info("mm capital $%.2f -> $%.2f | stops quoting at $%.2f (-$%.2f)", self.m.starting_capital_usd,
                 self.equity, self.m.starting_capital_usd - self.m.loss_limit, self.m.loss_limit)
        await self.prefill()
        tasks = [asyncio.create_task(self.run_binance())] + \
            [asyncio.create_task(self.run_polymarket(a)) for a in self.assets]
        last_status = last_discover = last_tape = 0.0
        try:
            while True:
                for t in tasks:
                    if t.done():
                        t.result()
                now = time.time()
                for c in settings.apply("mm", self.m, base):
                    log.warning("SETTING CHANGED: %s", c)
                if now - last_discover > 5:
                    last_discover = now
                    await self.discover(now)
                for w in list(self.windows.values()):
                    if not w.settled and not w.recovered and w.start <= now < w.end + 2:
                        self.requote(w, now)
                if self.m.tape_s > 0 and now - last_tape >= self.m.tape_s:
                    last_tape = now
                    self.tape(now)
                await self.settle(now)
                if now - last_status > 300:
                    last_status = now
                    self.status()
                t_sleep = time.time()
                want_sleep = max(0.0, self.m.poll_s - (t_sleep - now))
                await asyncio.sleep(want_sleep)
                # how late the loop woke up: a busy event loop means stale quotes
                late = time.time() - t_sleep - want_sleep
                self.loop_lag = max(late, getattr(self, "loop_lag", 0.0) * 0.9)
        finally:
            for t in tasks:
                t.cancel()
            await self.http.aclose()
            self.status()


async def run(cfg) -> None:
    m = MM2Config.from_dict(cfg.mm)
    await PolyMarketMaker(cfg.assets, m, Path(__file__).parent / m.data_dir).run()
