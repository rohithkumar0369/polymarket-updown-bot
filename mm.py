"""Paper market maker for the 5-minute Up/Down markets. No orders are sent.

Instead of paying the spread (taker), it quotes on both sides of the Up book and
tries to earn it:
  - a bid on Up       = "buy Up at b"
  - an ask on Up      = "sell Up at a", done as "buy Down at 1 - a"
If both fill, the pair is worth exactly $1 at settlement whatever happens, so
the profit is a - b. If only one side fills, it holds a bet until the result.

Fill simulation (VistaPex gives us the order book, not a trade feed), chosen to
be realistic-to-pessimistic:
  - New quotes and cancels take `latency_s` to happen (VistaPex signs every
    order). While a cancel is in flight the old quote can still be hit, which is
    how makers get "picked off" when the price jumps.
  - A quote fills completely when the market trades through it (best ask drops
    to our bid, or our price level vanishes while the last trade printed there).
  - At an unchanged price, size disappearing from our level while the last
    trade is at our price is counted as trades: first the queue ahead of us,
    then us. Size that vanishes otherwise is assumed cancelled.
  - Never filled by trades that don't move the book, which real makers also
    earn from, so the result leans pessimistic.

    python bot.py --market-make           # paper only
    python bot.py --mm-summary
"""

from __future__ import annotations

import asyncio
import csv
import logging
import math
import statistics as st
import time
from dataclasses import dataclass, field
from pathlib import Path

import settings
import switches

log = logging.getLogger("mm")
DUR = 300
EPS = 1e-9


@dataclass
class MMConfig:
    quote_usd: float = 5.0            # cash committed per quote
    max_inventory_usd: float = 15.0   # max loss per window if the result goes against us
    start_after_s: float = 20.0       # quote from this many seconds into the window
    stop_before_s: float = 60.0       # ...until this long before the end (closing average)
    latency_s: float = 1.0            # time to place or cancel an order via VistaPex
    improve_min_spread: float = 0.03  # step one tick inside when the spread is this wide
    pull_move_bp: float = 3.0         # pull quotes if Binance moved this much...
    pull_window_s: float = 3.0        # ...within this many seconds
    max_loss_usd: float = math.inf    # optional hard cap in USD (the capital rule below also applies)
    starting_capital_usd: float = 100.0   # its own paper capital, separate from the taker bot
    max_drawdown_pct: float = 0.5     # stop quoting after losing this share of its capital
    data_dir: str = "data/mm-paper"   # where windows.csv / fills.csv go (relative to the repo)
    builder_fee: float | None = None  # None = use the market's VistaPex builder fee
    tick: float = 0.01
    poll_s: float = 1.0

    @classmethod
    def from_dict(cls, d: dict) -> "MMConfig":
        known = {k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__}
        return cls(**known)

    @property
    def loss_limit(self) -> float:
        return min(self.max_loss_usd, self.starting_capital_usd * self.max_drawdown_pct)


def load_config(path: Path):
    """The market maker's own config file (config-mm.toml): assets, [vistapex], [mm]."""
    import tomllib
    from types import SimpleNamespace
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    return SimpleNamespace(assets=list(raw.get("assets", ["btc", "sol"])),
                           vistapex=dict(raw.get("vistapex", {})),
                           mm=dict(raw.get("mm", {})), source="vistapex",
                           engine=str(raw.get("engine", "vistapex")))


@dataclass
class Quote:
    side: str                 # "bid" (buy Up) or "ask" (sell Up = buy Down)
    price: float              # on the Up book
    size: float               # shares
    live_from: float
    live_until: float = math.inf
    queue_ahead: float = 0.0
    filled: float = 0.0

    @property
    def remaining(self) -> float:
        return max(self.size - self.filled, 0.0)

    def live(self, now: float) -> bool:
        return self.live_from <= now < self.live_until and self.remaining > EPS


def level_size(levels, price: float) -> float:
    return sum(float(l.size) for l in levels if abs(float(l.price) - price) < EPS)


def fill_quote(q: Quote, bids, asks, last_trade: float | None, prev_size: float | None,
               new_trade: bool = False) -> float:
    """Shares of this quote filled by the new book snapshot. Mutates queue_ahead.
    `bids`/`asks` are the Up book (any order); prev_size is our level's size last time;
    new_trade = the last trade price changed since the previous snapshot (a fresh print)."""
    bb = max((float(l.price) for l in bids), default=None)
    ba = min((float(l.price) for l in asks), default=None)
    p, rem = q.price, q.remaining
    if rem <= EPS:
        return 0.0
    if q.side == "bid":
        if ba is not None and ba <= p + EPS:
            return rem                                     # a seller crossed down to us
        if bb is None or bb < p - EPS:
            # our price isn't in the visible book (level gone, or we're inside the spread):
            # filled only by a fresh trade at or below us. A stale last price proves nothing.
            return rem if new_trade and last_trade is not None and last_trade <= p + EPS else 0.0
        same_level = abs(bb - p) < EPS
    else:
        if bb is not None and bb >= p - EPS:
            return rem
        if ba is None or ba > p + EPS:
            return rem if new_trade and last_trade is not None and last_trade >= p - EPS else 0.0
        same_level = abs(ba - p) < EPS
    if not same_level or prev_size is None:
        return 0.0                                         # someone improved past us; we wait
    now_size = level_size(bids if q.side == "bid" else asks, p)
    traded = prev_size - now_size
    if traded <= EPS or last_trade is None or abs(last_trade - p) > EPS:
        return 0.0
    q.queue_ahead -= traded
    if q.queue_ahead >= 0:
        return 0.0
    got = min(-q.queue_ahead, rem)
    q.queue_ahead = 0.0
    return got


@dataclass
class WindowState:
    asset: str
    slug: str
    start: int
    up_id: str
    fee_rate: float
    builder: float
    quotes: list[Quote] = field(default_factory=list)
    up_sh: float = 0.0
    down_sh: float = 0.0
    cost: float = 0.0
    fills: int = 0
    volume_usd: float = 0.0
    taker_fees: float = 0.0           # fees the takers who hit us paid (a rebate pool, not ours)
    prev_sizes: dict = field(default_factory=dict)
    prev_trade: float | None = None
    last_mid: float | None = None
    settled: bool = False
    pending_markouts: list = field(default_factory=list)

    @property
    def end(self) -> int:
        return self.start + DUR

    def loss_if(self, winner: str) -> float:
        """What this window loses if `winner` wins (negative = a profit)."""
        return self.cost - (self.up_sh if winner == "Up" else self.down_sh)


def pnl_if(w: WindowState, winner: str) -> float:
    payout = {"Up": w.up_sh, "Down": w.down_sh, "Invalid": 0.5 * (w.up_sh + w.down_sh)}[winner]
    return payout - w.cost


class PaperMarketMaker:
    def __init__(self, cfg, mmcfg: MMConfig, client, feed, out_dir: Path):
        self.cfg, self.m, self.client, self.feed = cfg, mmcfg, client, feed
        self.dir = out_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.windows: dict[str, WindowState] = {}
        self.total = sum(float(r["pnl"]) for r in self._rows("windows.csv"))
        self.markouts: dict[int, list[float]] = {10: [], 30: []}
        self.stopped = False

    # ---- files

    def _rows(self, name: str) -> list[dict]:
        p = self.dir / name
        return list(csv.DictReader(p.open())) if p.exists() else []

    def _append(self, name: str, row: dict) -> None:
        p = self.dir / name
        new = not p.exists()
        with p.open("a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)

    # ---- main loop

    async def run(self) -> None:
        base = settings.base_of("mm", self.m)
        for c in settings.apply("mm", self.m, base):
            log.info("setting from Telegram/settings.json: %s", c)
        feed_task = asyncio.create_task(self.feed.run())
        last_status = time.time()
        log.info("PAPER MARKET MAKER | assets %s | quote $%.2f per side | max inventory $%.0f | "
                 "latency %.1fs | quoting %ds..%ds into each 5m window | writing %s",
                 self.cfg.assets, self.m.quote_usd, self.m.max_inventory_usd, self.m.latency_s,
                 self.m.start_after_s, DUR - self.m.stop_before_s, self.dir)
        log.info("mm capital $%.2f -> $%.2f | stops quoting at $%.2f (-$%.2f)",
                 self.m.starting_capital_usd, self.m.starting_capital_usd + self.total,
                 self.m.starting_capital_usd - self.m.loss_limit, self.m.loss_limit)
        try:
            while True:
                if feed_task.done():
                    feed_task.result()
                for c in settings.apply("mm", self.m, base):
                    log.warning("SETTING CHANGED: %s", c)
                    if c.startswith("mm_drawdown") and self.total > -self.m.loss_limit:
                        self.stopped = False             # limit raised: allowed to quote again
                now = time.time()
                for asset in self.cfg.assets:
                    try:
                        await self.step(asset, now)
                    except Exception:
                        log.exception("market making step failed for %s", asset)
                await self.settle(now)
                if now - last_status > 300:
                    last_status = now
                    self.status()
                await asyncio.sleep(max(0.0, self.m.poll_s - (time.time() - now)))
        finally:
            feed_task.cancel()
            self.status()

    async def window(self, asset: str, start: int) -> WindowState | None:
        slug = f"{asset}-updown-5m-{start}"
        if slug in self.windows:
            return self.windows[slug]
        try:
            mk = await self.client.get_market(slug=slug)
        except Exception as e:
            log.debug("market %s not available: %s", slug, e)
            return None
        if not mk.state.accepting_orders:
            return None
        fs = mk.trading.fee_schedule
        w = WindowState(asset=asset, slug=slug, start=start, up_id=mk.outcomes.yes.token_id,
                        fee_rate=float(fs.rate) if fs else 0.0,
                        builder=self.m.builder_fee if self.m.builder_fee is not None
                        else float(mk.trading.extra_fee_rate or 0.0))
        self.windows[slug] = w
        return w

    @property
    def equity(self) -> float:
        return self.m.starting_capital_usd + self.total

    def cash_in_use(self) -> float:
        """Cash tied up in shares of windows that haven't settled yet."""
        return sum(w.cost for w in self.windows.values() if not w.settled)

    def _moving(self, asset: str, now: float) -> bool:
        series = self.feed.series.get(f"{asset}/usd")
        raw = getattr(series, "raw", series)
        if raw is None or raw.last is None:
            return True
        then = raw.value_at(now - self.m.pull_window_s)
        return then is None or abs(raw.last / then - 1) * 1e4 >= self.m.pull_move_bp

    async def step(self, asset: str, now: float) -> None:
        start = int(now // DUR) * DUR
        for slug, w in list(self.windows.items()):         # finish older windows' in-flight quotes
            if w.asset == asset and w.start < start and not w.settled and any(
                    q.live_until > w.end for q in w.quotes):
                for q in w.quotes:
                    q.live_until = min(q.live_until, w.end)
        w = await self.window(asset, start)
        if w is None:
            return
        book = await self.client.get_order_book(asset_id=w.up_id)
        bids, asks = list(book.bids), list(book.asks)
        if not bids or not asks:
            return
        bb = max(float(l.price) for l in bids)
        ba = min(float(l.price) for l in asks)
        mid = (bb + ba) / 2
        w.last_mid = mid
        ltp = book.last_trade_price
        new_trade = (ltp is not None and w.prev_trade is not None and abs(ltp - w.prev_trade) > EPS)
        self._process_fills(w, bids, asks, ltp, new_trade, mid, now)
        w.prev_trade = ltp
        self._markouts(w, mid, now)

        quoting = (start + self.m.start_after_s <= now <= w.end - self.m.stop_before_s
                   and self.total > -self.m.loss_limit and switches.is_on("mm")
                   and not self._moving(asset, now))
        want: dict[str, float | None] = {"bid": None, "ask": None}
        if quoting:
            t = self.m.tick
            inside = ba - bb >= self.m.improve_min_spread - EPS
            bid = round(bb + t, 2) if inside else bb
            ask = round(ba - t, 2) if inside else ba
            add = self.m.quote_usd * (1 + w.builder)
            if bid < ask - EPS and self.cash_in_use() + 2 * add > self.equity:
                bid = ask = None      # out of cash: every open window's shares are paid for
            if bid is not None and bid < ask - EPS:
                cap = self.m.max_inventory_usd
                # buying Up adds to the loss if Down wins, and vice versa
                if w.loss_if("Down") + add <= cap and bid >= 0.02:
                    want["bid"] = bid
                if w.loss_if("Up") + add <= cap and ask <= 0.98:
                    want["ask"] = ask
        self._reconcile(w, want, bids, asks, now)
        w.prev_sizes = {("bid", float(l.price)): level_size(bids, float(l.price)) for l in bids}
        w.prev_sizes.update({("ask", float(l.price)): level_size(asks, float(l.price)) for l in asks})

    def _reconcile(self, w: WindowState, want: dict, bids, asks, now: float) -> None:
        lat = self.m.latency_s
        for side in ("bid", "ask"):
            active = [q for q in w.quotes if q.side == side and q.live_until == math.inf
                      and q.remaining > EPS]
            target = want[side]
            keep = [q for q in active if target is not None and abs(q.price - target) < EPS]
            for q in active:
                if q not in keep:
                    q.live_until = now + lat                  # cancel takes time; still hittable
            if target is not None and not keep:
                cost_per_share = target if side == "bid" else 1 - target
                size = round(self.m.quote_usd / cost_per_share, 2)
                ahead = level_size(bids if side == "bid" else asks, target)
                w.quotes.append(Quote(side, target, size, live_from=now + lat, queue_ahead=ahead))
        w.quotes = [q for q in w.quotes if q.remaining > EPS and q.live_until > now - 5]

    def _process_fills(self, w: WindowState, bids, asks, last_trade, new_trade, mid, now) -> None:
        for q in w.quotes:
            if not q.live(now):
                continue
            got = fill_quote(q, bids, asks, last_trade, w.prev_sizes.get((q.side, q.price)),
                             new_trade)
            if got <= EPS:
                continue
            q.filled += got
            price = q.price if q.side == "bid" else 1 - q.price   # what we pay per share
            usd = price * got * (1 + w.builder)
            if q.side == "bid":
                w.up_sh += got
            else:
                w.down_sh += got
            w.cost += usd
            w.fills += 1
            w.volume_usd += price * got
            w.taker_fees += w.fee_rate * got * price * (1 - price)
            w.pending_markouts.append((now, q.side, q.price, got))
            log.info("  FILL %s %s %s %.2f sh @ %.2f (%s) | holding Up %.2f / Down %.2f | %ds left",
                     w.slug, q.side.upper(), "buy Up" if q.side == "bid" else "buy Down",
                     got, price, "Up book %.2f/%.2f" % (min(float(l.price) for l in asks) if asks else 0,
                                                        max(float(l.price) for l in bids) if bids else 0),
                     w.up_sh, w.down_sh, w.end - now)
            self._append("fills.csv", {
                "time": round(now, 2), "slug": w.slug, "side": q.side, "up_price": q.price,
                "paid_per_share": round(price, 4), "shares": round(got, 4), "usd": round(usd, 4),
                "mid": round(mid, 4), "seconds_left": round(w.end - now, 1)})

    def _markouts(self, w: WindowState, mid: float, now: float) -> None:
        """How the mid moved after each fill: negative = we were picked off."""
        keep = []
        for (t, side, price, sh, *done) in w.pending_markouts:
            done = set(done[0]) if done else set()
            for h in (10, 30):
                if h not in done and now - t >= h:
                    edge = (mid - price) if side == "bid" else (price - mid)
                    self.markouts[h].append(edge)
                    done.add(h)
            if len(done) < 2 and now < w.end:
                keep.append((t, side, price, sh, tuple(done)))
        w.pending_markouts = keep

    async def settle(self, now: float) -> None:
        for slug, w in list(self.windows.items()):
            if w.settled or now < w.end + 20:
                continue
            if w.fills == 0:
                w.settled = True
                continue
            try:
                mk = await self.client.get_market(slug=slug)
            except Exception:
                continue
            if not mk.winner:
                continue
            w.settled = True
            pnl = pnl_if(w, mk.winner)
            pairs = min(w.up_sh, w.down_sh)
            self.total += pnl
            if self.total <= -self.m.loss_limit and not self.stopped:
                self.stopped = True
                log.warning("mm STOPPED: lost $%.2f of its $%.2f capital (limit $%.2f); no more quotes",
                            -self.total, self.m.starting_capital_usd, self.m.loss_limit)
            log.info("SETTLED %s %s | fills %d | Up %.2f sh, Down %.2f sh (%.2f paired) | cost $%.2f"
                     " | P&L $%+.2f | total $%+.2f", slug, mk.winner, w.fills, w.up_sh, w.down_sh,
                     pairs, w.cost, pnl, self.total)
            self._append("windows.csv", {
                "slug": slug, "winner": mk.winner, "fills": w.fills, "up_shares": round(w.up_sh, 4),
                "down_shares": round(w.down_sh, 4), "paired": round(pairs, 4), "cost": round(w.cost, 4),
                "volume_usd": round(w.volume_usd, 4), "taker_fees_paid_to_us": round(w.taker_fees, 4),
                "pnl": round(pnl, 4)})
        for slug in [s for s, w in self.windows.items() if w.settled and time.time() - w.end > 3600]:
            del self.windows[slug]

    def status(self) -> None:
        for line in summary_lines(self.dir, self.markouts):
            log.info("mm | %s", line)
        log.info("mm | capital $%.2f -> $%.2f | stop at $%.2f%s", self.m.starting_capital_usd,
                 self.m.starting_capital_usd + self.total,
                 self.m.starting_capital_usd - self.m.loss_limit,
                 " | STOPPED (loss limit reached)" if self.total <= -self.m.loss_limit else "")


def summary_lines(out_dir: Path, markouts: dict | None = None) -> list[str]:
    p = out_dir / "windows.csv"
    rows = list(csv.DictReader(p.open())) if p.exists() else []
    if not rows:
        return ["no settled windows with fills yet"]
    f = lambda r, k: float(r[k])
    pnl = sum(f(r, "pnl") for r in rows)
    vol = sum(f(r, "volume_usd") for r in rows)
    fills = sum(int(r["fills"]) for r in rows)
    paired = sum(f(r, "paired") for r in rows)
    held = sum(f(r, "up_shares") + f(r, "down_shares") for r in rows)
    rebate = sum(float(r.get("taker_fees_paid_to_us") or r.get("est_rebate") or 0) for r in rows)
    per = [f(r, "pnl") for r in rows]
    t = st.mean(per) / (st.stdev(per) / math.sqrt(len(per))) if len(per) > 2 and st.stdev(per) else 0.0
    lines = [
        f"{len(rows)} windows with fills | {fills} fills | ${vol:,.2f} traded | "
        f"P&L ${pnl:+.2f} ({pnl / vol * 100 if vol else 0:+.2f}% of volume) | t-stat {t:+.2f}",
        f"{2 * paired / held * 100 if held else 0:.0f}% of shares paired off (locked spread) | "
        f"worst window ${min(per):+.2f}, best ${max(per):+.2f} | "
        f"fees takers paid on our fills ${rebate:.2f} (only matters if a maker rebate exists)",
    ]
    if markouts and markouts.get(10):
        lines.append("after a fill the mid moved %+.4f (10s) / %+.4f (30s) in our favour on average "
                     "(negative = picked off)" % (st.mean(markouts[10]),
                                                  st.mean(markouts[30]) if markouts[30] else 0.0))
    return lines
