"""Polymarket BTC/SOL Up/Down bot.

Strategy in one sentence: estimate the real probability that price finishes
the window higher than it started, compare it with what the order book is
charging (after fees), and buy only when the gap is big enough.

Run:
    python bot.py            # paper trading (default, no money involved)
    python bot.py --live     # real orders; needs POLYMARKET_PRIVATE_KEY
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import csv
import json
import logging
import math
import os
import statistics
import sys
import time
import tomllib
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from decimal import ROUND_DOWN, Decimal
from pathlib import Path

from polymarket import AsyncPublicClient, AsyncSecureClient

import settings
import switches
from model import SellPlan, buy_shares_kept, plan_buy, plan_sell, prob_up, taker_fee_usd
from price_feed import ChainlinkFeed

log = logging.getLogger("bot")
HERE = Path(__file__).parent
WINDOW_SECONDS = {"5m": 300, "15m": 900}
UNRESOLVED_FALLBACK_S = 20 * 60     # use our own TWAP if Polymarket hasn't resolved by then
PRICE_GAP_S = 30.0                  # a longer silence in the feed means it was down
SETTLE_MAX_GAP_S = 10.0             # self-settle only from continuous ticks


# --------------------------------------------------------------------- config

@dataclass
class Config:
    assets: list[str]
    timeframes: list[str]
    min_edge: float
    max_entry_price: float
    skip_first_seconds: float
    skip_last_seconds: float
    prob_floor: float
    prob_ceiling: float
    vol_lookback_minutes: float
    warmup_minutes: float
    min_sigma: float
    stake_usd: float
    max_open_positions: int
    daily_loss_limit: float
    one_trade_per_window: bool
    default_fee_rate: float
    poll_seconds: float
    auto_redeem: bool
    # early exits (defaults keep older config files working)
    exit_enabled: bool = True
    exit_min_edge: float = 0.03
    stop_loss_prob: float = 0.0
    exit_skip_last_seconds: float = 5.0
    # never buy below this price: cheap long shots are where model errors look like edge
    min_entry_price: float = 0.15
    # hard stop: never lose more than this share of the starting capital, in total
    starting_capital_usd: float = 100.0
    max_drawdown_pct: float = 0.25
    # Chainlink TWAP length used for settlement, per timeframe
    twap_window_5m: float = 60.0
    twap_window_15m: float = 60.0
    source: str = "polymarket"           # "vistapex" or "polymarket"
    # measure volatility from price changes over this many seconds (5 = old behaviour)
    vol_horizon_seconds: float = 30.0
    # [vistapex] table: api_base_url, ws_url, app_origin, ...
    vistapex: dict = field(default_factory=dict)
    # [mm] table: paper market maker settings (see mm.py)
    mm: dict = field(default_factory=dict)
    # "model": buy when the model's odds beat the price by min_edge (no edge found, Dec 18).
    # "favourite": buy the side priced fav_min_price..fav_max_price once per window with at
    #   least fav_min_seconds_left to go (heavy favourites won more often than priced).
    strategy: str = "model"
    fav_min_price: float = 0.90
    fav_max_price: float = 0.95
    fav_min_seconds_left: float = 240.0
    # alert (Telegram) when today's loss passes this; never stops trading. 0 = no alert
    daily_loss_alert: float = 0.0

    @classmethod
    def load(cls, path: Path) -> "Config":
        with open(path, "rb") as f:
            raw = tomllib.load(f)
        if "twap_window_seconds" in raw:
            raw.pop("twap_window_seconds")
            log.warning("config: twap_window_seconds is replaced by twap_window_5m / "
                        "twap_window_15m (defaults 30 / 60)")
        cfg = cls(**raw)
        bad = [tf for tf in cfg.timeframes if tf not in WINDOW_SECONDS]
        if bad:
            raise SystemExit(f"Unsupported timeframes {bad}; use any of {list(WINDOW_SECONDS)}")
        return cfg

    def twap_w(self, tf: str) -> float:
        return self.twap_window_5m if tf == "5m" else self.twap_window_15m


# ------------------------------------------------------------- data classes

@dataclass
class Window:
    asset: str
    timeframe: str
    slug: str
    start: int
    end: int
    up_id: str
    down_id: str
    condition_id: str | None
    fee_rate: float
    min_order_size: float
    accepting_orders: bool
    v2: bool = False          # V2 markets use position ids and CONDITIONAL-V2 balances
    price_to_beat: float | None = None   # official open, when the source provides it
    extra_fee_rate: float = 0.0          # e.g. VistaPex builder fee, fraction of notional
    min_order_usd: float = 0.0           # minimum USD per buy (VistaPex market buys: $1)


@dataclass
class Position:
    mode: str
    slug: str
    asset: str
    timeframe: str
    side: str                 # "Up" or "Down"
    asset_id: str
    condition_id: str | None
    window_start: int
    window_end: int
    opened_at: float
    price_to_beat: float
    spot_at_entry: float
    p_model: float
    avg_price: float
    shares: float             # shares still held (after buy fee and any sells)
    cost: float               # USD spent
    fee_usd: float
    expected_edge: float
    order_id: str = ""
    outcome: str = ""         # winning side once known ("" if fully sold first)
    pnl: float = 0.0
    settled_by: str = ""      # "polymarket", "estimated" or "sold"
    settled_at: float = 0.0
    shares_sold: float = 0.0  # shares sold before resolution
    exit_usd: float = 0.0     # USD received from those sells, after fees
    exit_reason: str = ""     # "edge" or "stop" for the last sell


# ------------------------------------------------------------------- ledger

class Ledger:
    """Open positions (persisted in state.json) and settled trades (trades.csv)."""

    def __init__(self, mode: str):
        self.dir = HERE / "data" / mode
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state_file = self.dir / "state.json"
        self.trades_file = self.dir / "trades.csv"
        self.signals_file = self.dir / "signals.csv"
        self.open: list[Position] = []
        self.traded_slugs: set[str] = set()
        if self.state_file.exists():
            s = json.loads(self.state_file.read_text())
            self.open = [Position(**p) for p in s.get("open", [])]
            self.traded_slugs = set(s.get("traded_slugs", []))

    def save(self) -> None:
        recent = sorted(self.traded_slugs, key=lambda s: int(s.rsplit("-", 1)[-1]))[-500:]
        self.state_file.write_text(json.dumps(
            {"open": [asdict(p) for p in self.open], "traded_slugs": recent}, indent=2))

    def add(self, pos: Position) -> None:
        self.open.append(pos)
        self.traded_slugs.add(pos.slug)
        self.save()

    def close(self, pos: Position) -> None:
        self.open.remove(pos)
        self._append_csv(self.trades_file, asdict(pos))
        self.save()

    def signal(self, row: dict) -> None:
        self._append_csv(self.signals_file, row)

    @staticmethod
    def _append_csv(path: Path, row: dict) -> None:
        fields = list(row)
        if path.exists():
            with open(path, newline="") as f:
                reader = csv.DictReader(f)
                old_fields = list(reader.fieldnames or [])
                rows = list(reader) if old_fields != fields else None
            if rows is not None:
                # columns changed (e.g. after an upgrade): rewrite with the union
                fields = old_fields + [k for k in fields if k not in old_fields]
                with open(path, "w", newline="") as out:
                    w = csv.DictWriter(out, fieldnames=fields, restval="")
                    w.writeheader()
                    w.writerows(rows)
        new = not path.exists()
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, restval="")
            if new:
                w.writeheader()
            w.writerow(row)

    def settled_rows(self) -> list[dict]:
        if not self.trades_file.exists():
            return []
        with open(self.trades_file, newline="") as f:
            return list(csv.DictReader(f))

    def pnl_total(self) -> float:
        return sum(float(r["pnl"]) for r in self.settled_rows())

    def pnl_today(self) -> float:
        today = datetime.now(timezone.utc).date()
        return sum(float(r["pnl"]) for r in self.settled_rows()
                   if datetime.fromtimestamp(float(r["settled_at"]), timezone.utc).date() == today)

    def summary(self) -> str:
        rows = self.settled_rows()
        if not rows:
            return "no settled trades yet"
        pnl = sum(float(r["pnl"]) for r in rows)
        cost = sum(float(r["cost"]) for r in rows)
        wins = sum(1 for r in rows if float(r["pnl"]) > 0)
        sold = sum(1 for r in rows if r.get("settled_by") == "sold")
        exp = sum(float(r["expected_edge"]) * float(r["cost"]) for r in rows)
        return (f"{len(rows)} trades ({sold} exited early) | win rate {wins / len(rows):.0%} | "
                f"P&L ${pnl:+.2f} on ${cost:.2f} risked ({pnl / cost:+.1%}) | "
                f"model expected ${exp:+.2f}")


# ---------------------------------------------------------------- execution

def _d(x: float, places: str = "0.01") -> Decimal:
    return Decimal(str(x)).quantize(Decimal(places), rounding=ROUND_DOWN)


class PaperExecutor:
    """Pretends the planned fill happened exactly as the order book showed."""
    mode = "paper"

    async def buy(self, client, win: Window, side_id: str, plan, cfg: Config):
        log.debug("  paper buy: filled at the displayed book, no latency or slippage")
        return {"order_id": f"paper-{int(time.time() * 1000)}",
                "shares": plan.shares_net, "cost": plan.total_cost,
                "matched": plan.shares_bought, "usd": plan.notional}

    async def sell(self, client, win: Window, pos: Position, plan: SellPlan, cfg: Config):
        log.debug("  paper sell: filled at the displayed bids, no latency or slippage")
        return {"order_id": f"paper-{int(time.time() * 1000)}",
                "shares": plan.shares_sold, "usd": plan.net_usd,
                "gross": plan.gross_usd, "fee": plan.fee_usd}

    async def held_shares(self, client, win: Window, asset_id: str) -> float | None:
        return None

    async def redeem(self, client, pos: Position):
        return None


class LiveExecutor:
    mode = "live"

    async def buy(self, client: AsyncSecureClient, win: Window, side_id: str, plan, cfg: Config):
        amount = _d(plan.notional)
        if amount <= 0:
            return None
        log.info("  -> Polymarket BUY $%s FAK | max price %.3f, max spend $%s | asset %s...",
                 amount, plan.worst_price, _d(cfg.stake_usd), side_id[:12])
        resp = await client.place_market_order(
            asset_id=side_id,
            side="BUY",
            amount=amount,                    # USD notional, before fees
            max_spend=_d(cfg.stake_usd),      # hard cap including fees
            max_price=Decimal(str(plan.worst_price)),
            order_type="FAK",                 # fill what's there, cancel the rest
        )
        if not resp.ok:
            log.warning("  <- Polymarket rejected BUY: %s %s", resp.code, resp.message)
            return None
        log.info("  <- Polymarket order %s status=%s | making $%.2f, taking %.4f sh | %d trade(s)",
                 resp.order_id, resp.status, resp.making_amount, resp.taking_amount,
                 len(getattr(resp, "trade_ids", ()) or ()))
        if resp.status == "delayed":          # some markets add a short matching delay
            log.info("  order delayed by the exchange; polling for up to 15s")
            filled = await self._wait_delayed(client, resp.order_id)
            if not filled:
                log.info("  delayed order %s never matched", resp.order_id)
                return None
            matched, price = filled
            cost = matched * price
        else:
            # BUY: we give USD (making) and take shares (taking). These are matched
            # amounts; the buy fee is then taken out of the shares.
            cost, matched = float(resp.making_amount), float(resp.taking_amount)
        if matched <= 0:
            log.info("  order %s accepted but nothing matched", resp.order_id)
            return None
        # Estimate shares kept after the fee. The bot replaces this with the real
        # token balance once the fill settles (see Bot._reconcile_shares).
        shares = buy_shares_kept(matched, cost / matched, win.fee_rate)
        return {"order_id": resp.order_id, "shares": shares, "cost": cost,
                "matched": matched, "usd": cost,
                "order": resp if resp.status != "delayed" else None}

    async def sell(self, client: AsyncSecureClient, win: Window, pos: Position,
                   plan: SellPlan, cfg: Config):
        qty = plan.shares_sold
        held = await self.held_shares(client, win, pos.asset_id)
        if held is not None:
            qty = min(qty, held)              # never try to sell more than we hold
        shares = _d(qty)
        if shares <= 0:
            return None
        if held is not None and held < plan.shares_sold:
            log.info("  wallet holds %.4f sh, planned to sell %.4f; selling what is held",
                     held, plan.shares_sold)
        log.info("  -> Polymarket SELL %s sh FAK | min price %.3f | asset %s...",
                 shares, plan.worst_price, pos.asset_id[:12])
        resp = await client.place_market_order(
            asset_id=pos.asset_id,
            side="SELL",
            shares=shares,
            min_price=Decimal(str(plan.worst_price)),   # never sell below the planned bid
            order_type="FAK",
        )
        if not resp.ok:
            log.warning("  <- Polymarket rejected SELL: %s %s", resp.code, resp.message)
            return None
        log.info("  <- Polymarket order %s status=%s | making %.4f sh, taking $%.2f | %d trade(s)",
                 resp.order_id, resp.status, resp.making_amount, resp.taking_amount,
                 len(getattr(resp, "trade_ids", ()) or ()))
        if resp.status == "delayed":
            log.info("  order delayed by the exchange; polling for up to 15s")
            filled = await self._wait_delayed(client, resp.order_id)
            if not filled:
                log.info("  delayed order %s never matched", resp.order_id)
                return None
            sold, price = filled
            gross = sold * price
        else:
            # SELL: we give shares (making) and take USD (taking), before the fee.
            sold, gross = float(resp.making_amount), float(resp.taking_amount)
        if sold <= 0:
            log.info("  order %s accepted but nothing matched", resp.order_id)
            return None
        fee = taker_fee_usd(sold, gross / sold, win.fee_rate)   # sell fee is charged in USD
        return {"order_id": resp.order_id, "shares": sold, "usd": gross - fee,
                "gross": gross, "fee": fee,
                "order": resp if resp.status != "delayed" else None}

    async def held_shares(self, client: AsyncSecureClient, win: Window, asset_id: str) -> float | None:
        """Shares of this outcome token in the wallet, or None if the read fails."""
        try:
            bal = await client.get_balance_allowance(
                asset_type="CONDITIONAL-V2" if win.v2 else "CONDITIONAL", asset_id=asset_id)
            return bal.balance / 1e6          # outcome tokens have 6 decimals
        except Exception as e:
            log.warning("could not read token balance: %s", e)
            return None

    @staticmethod
    async def _wait_delayed(client, order_id: str):
        for _ in range(10):
            await asyncio.sleep(1.5)
            try:
                o = await client.get_order(order_id=order_id)
            except Exception:
                continue
            if o.size_matched > 0 and o.status.lower() not in ("live", "delayed"):
                return float(o.size_matched), float(o.price)
            if o.status.lower() in ("canceled", "cancelled", "unmatched"):
                return None
        return None

    async def redeem(self, client: AsyncSecureClient, pos: Position):
        if not pos.condition_id:
            return
        try:
            handle = await client.redeem_positions(condition_id=pos.condition_id)
            await asyncio.wait_for(handle.wait(), timeout=120)
            log.info("redeemed %s", pos.slug)
        except Exception as e:
            log.warning("redeem failed for %s (redeem it on polymarket.com): %s", pos.slug, e)


# ---------------------------------------------------------------------- bot

class Bot:
    def __init__(self, cfg: Config, client, executor, feed=None):
        self.cfg = cfg
        self.client = client
        self.exec = executor
        self.feed = feed or ChainlinkFeed([f"{a}/usd" for a in cfg.assets])
        self.ledger = Ledger(executor.mode)
        self.windows: dict[str, Window | None] = {}
        self.last_signal_log: dict[str, float] = {}
        self.blocked_logged: set[str] = set()
        self._bg: set[asyncio.Task] = set()              # running share reconciliations
        self.rewarming: set[str] = set()                 # symbols re-warming after a gap

    # ---- market discovery

    async def get_window(self, asset: str, tf: str, start: int) -> Window | None:
        slug = f"{asset}-updown-{tf}-{start}"
        if slug in self.windows:
            return self.windows[slug]
        try:
            m = await self.client.get_market(slug=slug)
        except Exception as e:
            log.debug("market %s not available: %s", slug, e)
            return None                                  # retry on the next loop
        outs = [m.outcomes.yes, m.outcomes.no]
        by_label = {o.label.strip().lower(): o for o in outs}
        if "up" not in by_label or "down" not in by_label:
            log.warning("%s: unexpected outcomes %s", slug, [o.label for o in outs])
            self.windows[slug] = None
            return None
        v2 = str(getattr(m.version, "value", m.version) or "").lower() == "v2"
        pick = (lambda o: o.position_id) if v2 else (lambda o: o.token_id)
        fs = m.trading.fee_schedule
        fee = float(fs.rate) if (m.trading.fees_enabled and fs) else (
            0.0 if m.trading.fees_enabled is False else self.cfg.default_fee_rate)
        win = Window(
            asset=asset, timeframe=tf, slug=slug, start=start,
            end=start + WINDOW_SECONDS[tf],
            up_id=str(pick(by_label["up"])), down_id=str(pick(by_label["down"])),
            condition_id=str(m.condition_id) if m.condition_id else None,
            fee_rate=fee,
            min_order_size=float(m.trading.minimum_order_size or 5),
            accepting_orders=bool(m.state.accepting_orders),
            v2=v2,
            price_to_beat=getattr(m, "price_to_beat", None),
            extra_fee_rate=float(getattr(m.trading, "extra_fee_rate", 0.0) or 0.0),
            min_order_usd=float(getattr(m.trading, "minimum_order_usd", 0.0) or 0.0),
        )
        self.windows[slug] = win
        if len(self.windows) > 200:                      # keep the cache small
            for k in sorted(self.windows, key=lambda s: int(s.rsplit("-", 1)[-1]))[:100]:
                del self.windows[k]
        return win

    # ---- risk

    def loss_limit(self) -> float:
        return self.cfg.starting_capital_usd * self.cfg.max_drawdown_pct

    def stopped_out(self) -> bool:
        """Realized losses have reached the drawdown limit: no more trades, ever."""
        return self.ledger.pnl_total() <= -self.loss_limit() + 1e-9

    def loss_room(self) -> float:
        """USD that can still be put at risk. Open positions count as if they all
        lose, so the total loss can never pass the limit."""
        at_risk = sum(max(p.cost - p.exit_usd, 0.0) for p in self.ledger.open)
        return self.loss_limit() + self.ledger.pnl_total() - at_risk

    def can_open(self) -> tuple[bool, str]:
        if not switches.is_on("bot"):
            return False, "switched off"
        if self.stopped_out():
            return False, "drawdown limit reached"
        if len(self.ledger.open) >= self.cfg.max_open_positions:
            return False, "max open positions"
        if self.cfg.daily_loss_limit > 0 and self.ledger.pnl_today() <= -self.cfg.daily_loss_limit:
            return False, "daily loss limit hit"       # 0 = no daily cap
        return True, ""

    # ---- one market, one tick

    async def evaluate(self, asset: str, tf: str, now: float, sigma: float) -> None:
        cfg = self.cfg
        dur = WINDOW_SECONDS[tf]
        start = int(now // dur) * dur
        end = start + dur
        elapsed, left = now - start, end - now
        if elapsed < cfg.skip_first_seconds or left < cfg.skip_last_seconds:
            return
        slug = f"{asset}-updown-{tf}-{start}"
        if cfg.one_trade_per_window and slug in self.ledger.traded_slugs:
            return

        win = await self.get_window(asset, tf, start)
        if win is None or not win.accepting_orders:
            return
        series = self.feed.series[f"{asset}/usd"]
        # official open if the source gives one, else rebuild it from our own ticks
        ptb = win.price_to_beat or series.twap(start - cfg.twap_w(tf), start)
        if ptb is None:
            return                     # we weren't watching when this window opened
        spot = series.last
        p_up = self._p_up(asset, tf, ptb, end, now, sigma)

        # never stake more than the drawdown limit still allows
        budget = min(cfg.stake_usd, self.loss_room())
        if budget < max(win.min_order_usd, 0.01):
            if slug not in self.blocked_logged:
                self.blocked_logged.add(slug)
                log.info("%s skipped: only $%.2f of loss room left before the %.0f%% drawdown stop",
                         slug, max(self.loss_room(), 0.0), cfg.max_drawdown_pct * 100)
            return

        fav = cfg.strategy == "favourite"
        if fav and left < cfg.fav_min_seconds_left:
            return
        best = None
        for side, side_id, p in (("Up", win.up_id, self._cap(p_up)),
                                 ("Down", win.down_id, self._cap(1 - p_up))):
            try:
                book = await self.client.get_order_book(asset_id=side_id)
            except Exception as e:
                log.debug("book %s %s failed: %s", slug, side, e)
                continue
            asks = [(float(l.price), float(l.size)) for l in book.asks]
            best_ask = min((a[0] for a in asks), default=None)
            if fav:
                # the price decides, not the model: buy only a side already priced as a
                # heavy favourite, and never pay above fav_max_price
                if best_ask is None or not cfg.fav_min_price <= best_ask <= cfg.fav_max_price:
                    self._maybe_log_signal(slug, now, left, ptb, spot, sigma, side, p, best_ask, None)
                    continue
                plan = plan_buy(asks, p_win=1.0, budget_usd=budget, fee_rate=win.fee_rate,
                                min_edge=-1.0, max_price=cfg.fav_max_price,
                                extra_fee_rate=win.extra_fee_rate)
            else:
                buyable = [a for a in asks if a[0] >= cfg.min_entry_price]
                plan = plan_buy(buyable, p_win=p, budget_usd=budget, fee_rate=win.fee_rate,
                                min_edge=cfg.min_edge, max_price=cfg.max_entry_price,
                                extra_fee_rate=win.extra_fee_rate)
            self._maybe_log_signal(slug, now, left, ptb, spot, sigma, side, p, best_ask, plan)
            min_size = max(win.min_order_size, float(book.min_order_size or 0))
            big_enough = (plan.shares_bought >= min_size
                          and plan.notional + 1e-9 >= win.min_order_usd)
            if big_enough and (best is None or
                               plan.expected_value(p) > best[3].expected_value(best[2])):
                best = (side, side_id, p, plan, best_ask)

        if best is None:
            return
        ok, why = self.can_open()
        if not ok:
            if slug not in self.blocked_logged:
                self.blocked_logged.add(slug)
                log.info("signal on %s skipped: %s", slug, why)
            return

        side, side_id, p, plan, best_ask = best
        log.info("ORDER %s %s | %s %s vs open %s (%+.3f%%) | %.0fs left | sigma %.1e",
                 slug, side, asset.upper(), f"{spot:,.2f}", f"{ptb:,.2f}",
                 (spot / ptb - 1) * 100, left, sigma)
        log.info("  %s %.1f%% vs ask %.3f-%.3f (%d level%s) | edge %+.1f%% | buy $%.2f -> ~%.2f sh"
                 " | fees: taker ~$%.3f (taken in shares) + builder $%.3f | all-in $%.2f",
                 "favourite rule; model says" if cfg.strategy == "favourite" else "model",
                 p * 100, best_ask, plan.worst_price, plan.levels_used,
                 "" if plan.levels_used == 1 else "s", plan.edge(p) * 100, plan.notional,
                 plan.shares_net, plan.fee_usd, plan.extra_fee_usd, plan.total_cost)
        self.ledger.traded_slugs.add(slug)           # never retry the same window
        t0 = time.perf_counter()
        fill = await self.exec.buy(self.client, win, side_id, plan, cfg)
        took = time.perf_counter() - t0
        if not fill:
            log.info("  NOT FILLED %s %s after %.2fs; this window is skipped", slug, side, took)
            self.ledger.save()
            return
        cost, shares = fill["cost"], fill["shares"]
        matched = fill.get("matched", shares)        # shares matched before the buy fee
        usd = fill.get("usd", cost)                  # USD paid for them, before extra fees
        avg = usd / matched if matched else 0.0
        pos = Position(
            mode=self.exec.mode, slug=slug, asset=asset, timeframe=tf, side=side,
            asset_id=side_id, condition_id=win.condition_id,
            window_start=start, window_end=end, opened_at=now,
            price_to_beat=ptb, spot_at_entry=spot, p_model=p,
            avg_price=cost / shares if shares else 0.0, shares=shares, cost=cost,
            fee_usd=plan.fee_usd, expected_edge=(shares * p - cost) / cost if cost else 0.0,
            order_id=fill["order_id"])
        self.ledger.add(pos)
        log.info("  FILLED [%s] %s in %.2fs | %.2f sh @ %.4f (planned %.4f, slip %+.4f) -> %.2f sh kept"
                 " | cost $%.2f all-in | edge after fill %+.1f%% | open %d/%d",
                 self.exec.mode, fill["order_id"], took, matched, avg, plan.avg_price,
                 avg - plan.avg_price, shares, cost, pos.expected_edge * 100,
                 len(self.ledger.open), cfg.max_open_positions)
        self._start_reconcile(pos, win, fill)

    # ---- model

    def _p_up(self, asset: str, tf: str, ptb: float, end: float, now: float, sigma: float) -> float:
        """Model probability that the window ending at `end` resolves Up."""
        cfg = self.cfg
        series = self.feed.series[f"{asset}/usd"]
        W = cfg.twap_w(tf)
        realized = series.twap(end - W, now) if now > end - W else None
        return prob_up(spot=series.last, price_to_beat=ptb, seconds_left=end - now,
                       sigma_per_sqrt_s=sigma, twap_window_s=W,
                       realized_avg_in_window=realized)

    def _cap(self, p_side: float) -> float:
        """Odds used for one side. Capped so a favourite is never treated as certain,
        but never raised: lifting a long shot to a floor would invent edge on it."""
        return min(max(p_side, 0.0), self.cfg.prob_ceiling)

    # ---- early exits

    async def manage_exits(self, asset: str, now: float, sigma: float) -> None:
        """Sell open positions when the bids pay more than holding is worth,
        or (optionally) when the model's odds for our side fall below stop_loss_prob."""
        cfg = self.cfg
        if not cfg.exit_enabled:
            return
        for pos in list(self.ledger.open):
            if pos.asset != asset or pos.shares <= 0:
                continue
            if now < pos.opened_at or pos.window_end - now < cfg.exit_skip_last_seconds:
                continue
            win = await self.get_window(pos.asset, pos.timeframe, pos.window_start)
            if win is None or not win.accepting_orders:
                continue
            p_up = self._p_up(asset, pos.timeframe, pos.price_to_beat, pos.window_end, now, sigma)
            p_win = self._cap(p_up if pos.side == "Up" else 1 - p_up)
            stop = cfg.stop_loss_prob > 0 and p_win < cfg.stop_loss_prob
            try:
                book = await self.client.get_order_book(asset_id=pos.asset_id)
            except Exception as e:
                log.debug("book %s %s failed: %s", pos.slug, pos.side, e)
                continue
            bids = [(float(l.price), float(l.size)) for l in book.bids]
            plan = plan_sell(bids, shares=pos.shares, p_win=p_win, fee_rate=win.fee_rate,
                             min_edge=cfg.exit_min_edge, force=stop,
                             extra_fee_rate=win.extra_fee_rate)
            if plan.shares_sold <= 0:
                continue
            min_size = max(win.min_order_size, float(getattr(book, "min_order_size", 0) or 0))
            closes_all = plan.shares_sold >= pos.shares - 1e-9
            if plan.shares_sold < min_size and not closes_all:
                continue                   # too small to sell on its own; keep holding
            reason = "stop" if stop else "edge"
            spot = self.feed.series[f"{asset}/usd"].last
            best_bid = max((b[0] for b in bids), default=0.0)
            log.info("EXIT %s %s (%s) | %s %s vs open %s (%+.3f%%) | %.0fs left | model %.1f%%",
                     pos.slug, pos.side, reason, pos.asset.upper(), f"{spot:,.2f}",
                     f"{pos.price_to_beat:,.2f}", (spot / pos.price_to_beat - 1) * 100,
                     pos.window_end - now, p_win * 100)
            log.info("  bids %.3f-%.3f (%d level%s) | holding is worth %.3f/sh, selling nets %.3f/sh"
                     " after fees | sell %.2f of %.2f sh, floor %.3f",
                     best_bid, plan.worst_price, plan.levels_used,
                     "" if plan.levels_used == 1 else "s", p_win,
                     plan.net_usd / plan.shares_sold, plan.shares_sold, pos.shares, plan.worst_price)
            t0 = time.perf_counter()
            fill = await self.exec.sell(self.client, win, pos, plan, cfg)
            took = time.perf_counter() - t0
            if not fill:
                log.info("  NOT SOLD %s %s after %.2fs; still holding %.2f sh",
                         pos.slug, pos.side, took, pos.shares)
                continue
            sold, net = fill["shares"], fill["usd"]
            gross, fee = fill.get("gross", net), fill.get("fee", 0.0)
            basis = pos.cost / (pos.shares + pos.shares_sold)     # all-in cost per share
            log.info("  SOLD [%s] %s in %.2fs | %.2f sh @ %.4f (planned %.4f, slip %+.4f)"
                     " | gross $%.2f - fees $%.2f = net $%.2f | cost basis $%.2f -> %+.2f on this exit"
                     " | %.2f sh left",
                     self.exec.mode, fill["order_id"], took, sold, gross / sold if sold else 0.0,
                     plan.avg_price, (gross / sold if sold else 0.0) - plan.avg_price,
                     gross, fee, net, sold * basis, net - sold * basis, max(pos.shares - sold, 0.0))
            self._apply_sell(pos, sold, net, reason, now)
            if pos in self.ledger.open:
                self._start_reconcile(pos, win, fill)

    def _apply_sell(self, pos: Position, sold: float, usd: float, reason: str, now: float) -> None:
        pos.shares = max(pos.shares - sold, 0.0)
        pos.shares_sold += sold
        pos.exit_usd += usd
        pos.exit_reason = reason
        log.debug("  position %s: -%.4f sh, +$%.4f | %.4f sh left", pos.slug, sold, usd, pos.shares)
        if pos.shares < 0.01:                            # nothing meaningful left
            pos.shares = 0.0
            pos.outcome, pos.settled_by, pos.settled_at = "", "sold", now
            pos.pnl = pos.exit_usd - pos.cost
            self.ledger.close(pos)
            log.info("CLOSED %s %s early: $%+.2f | today $%+.2f",
                     pos.slug, pos.side, pos.pnl, self.ledger.pnl_today())
        else:
            self.ledger.save()

    # ---- live share reconciliation

    def _start_reconcile(self, pos: Position, win: Window, fill: dict) -> None:
        if self.exec.mode != "live":
            return
        task = asyncio.create_task(self._reconcile_shares(pos, win, fill.get("order")))
        self._bg.add(task)
        task.add_done_callback(self._bg.discard)

    async def _reconcile_shares(self, pos: Position, win: Window, order) -> None:
        """After a live fill settles, replace the estimated share count with the
        wallet's real token balance. This is the number we sell and get paid on."""
        if order is not None:
            try:
                await self.client.wait_for_order_fill_settlement(order, timeout_s=60)
            except Exception as e:
                log.warning("settlement wait for %s: %s (checking balance anyway)", pos.slug, e)
        else:
            await asyncio.sleep(10)
        held = await self.exec.held_shares(self.client, win, pos.asset_id)
        if held is None or pos not in self.ledger.open:
            return
        if abs(held - pos.shares) > 0.005:
            log.info("%s %s: wallet holds %.4f shares (estimated %.4f); using wallet balance",
                     pos.slug, pos.side, held, pos.shares)
        if held < 0.01 and pos.shares_sold > 0:
            self._apply_sell(pos, 0.0, 0.0, pos.exit_reason, time.time())
            return
        if held > 0:
            pos.shares = held
            self.ledger.save()

    def _maybe_log_signal(self, slug, now, left, ptb, spot, sigma, side, p, best_ask, plan):
        key = f"{slug}:{side}"
        if now - self.last_signal_log.get(key, 0) < 10:   # at most every 10s per side
            return
        self.last_signal_log[key] = now
        self.ledger.signal({
            "time": round(now, 1), "slug": slug, "side": side,
            "seconds_left": round(left), "price_to_beat": round(ptb, 4),
            "spot": round(spot, 4), "sigma": f"{sigma:.3e}",
            "p_model": round(p, 4), "best_ask": best_ask,
            "edge_at_stake": round(plan.edge(p), 4) if plan is not None and plan.notional else "",
        })

    # ---- settlement

    async def settle(self, now: float) -> None:
        for pos in list(self.ledger.open):
            if now < pos.window_end + 15:
                continue
            winner, how = await self._official_winner(pos.slug), "polymarket"
            if winner is None and now > pos.window_end + UNRESOLVED_FALLBACK_S:
                winner, how = self._estimated_winner(pos), "estimated"
            if winner is None:
                continue
            pos.outcome, pos.settled_by, pos.settled_at = winner, how, now
            # winner pays $1/share, loser $0; a 50/50 (Invalid) settlement pays $0.50 to both
            payout = 1.0 if winner == pos.side else (0.5 if winner == "Invalid" else 0.0)
            pos.pnl = pos.exit_usd + pos.shares * payout - pos.cost
            self.ledger.close(pos)
            tag = "WON " if winner == pos.side else ("VOID" if winner == "Invalid" else "LOST")
            log.info("%s %s %s: $%+.2f (%s) | today $%+.2f",
                     tag, pos.slug, pos.side, pos.pnl, how, self.ledger.pnl_today())
            if winner == pos.side and pos.shares > 0 and self.cfg.auto_redeem:
                await self.exec.redeem(self.client, pos)

    async def _official_winner(self, slug: str) -> str | None:
        try:
            m = await self.client.get_market(slug=slug)
        except Exception:
            return None
        return market_winner(m)

    def _estimated_winner(self, pos: Position) -> str | None:
        s = self.feed.series[f"{pos.asset}/usd"]
        W = self.cfg.twap_w(pos.timeframe)
        # Only from continuous, real ticks across the closing average and past the
        # end. With the feed down, the "price" is just the last tick, frozen; two
        # trades were once settled the wrong way from that. Otherwise keep waiting
        # for the official result.
        if (s.last_time is None or s.last_time < pos.window_end
                or s.max_gap(pos.window_end - W, pos.window_end) > SETTLE_MAX_GAP_S):
            return None
        close = s.twap(pos.window_end - W, pos.window_end)
        if close is None:
            return None
        return "Up" if close >= pos.price_to_beat else "Down"

    # ---- main loop

    async def run(self) -> None:
        cfg = self.cfg
        base = settings.base_of("bot", cfg)          # config.toml values, for /reset
        for c in settings.apply("bot", cfg, base):
            log.info("setting from Telegram/settings.json: %s", c)
        feed_task = asyncio.create_task(self.feed.run())
        if cfg.strategy == "favourite":
            log.info("mode=%s assets=%s timeframes=%s stake=$%.2f | strategy: favourite (buy at "
                     "%.2f-%.2f with %ds+ left) | daily loss cap %s", self.exec.mode, cfg.assets,
                     cfg.timeframes, cfg.stake_usd, cfg.fav_min_price, cfg.fav_max_price,
                     cfg.fav_min_seconds_left,
                     f"${cfg.daily_loss_limit:.0f}" if cfg.daily_loss_limit > 0 else "off")
        else:
            log.info("mode=%s assets=%s timeframes=%s stake=$%.2f min_edge=%.0f%%",
                     self.exec.mode, cfg.assets, cfg.timeframes, cfg.stake_usd, cfg.min_edge * 100)
        log.info("warming up: collecting %d min of prices before trading", cfg.warmup_minutes)
        last_status = 0.0
        try:
            while True:
                if feed_task.done():
                    feed_task.result()
                for c in settings.apply("bot", cfg, base):
                    log.warning("SETTING CHANGED: %s", c)
                now = time.time()
                for asset in cfg.assets:
                    sym = f"{asset}/usd"
                    series = self.feed.series[sym]
                    if not self.feed.is_fresh(sym):
                        continue
                    # only data since the last outage counts: re-warm after any gap
                    since = series.clean_since(PRICE_GAP_S)
                    clean = now - since if since is not None else 0.0
                    if clean < cfg.warmup_minutes * 60:
                        if since is not None and series.history_seconds() > clean + 1:
                            if sym not in self.rewarming:
                                self.rewarming.add(sym)
                                log.warning("%s: price feed had a gap; re-warming %d min "
                                            "before trading again", asset.upper(), cfg.warmup_minutes)
                        continue
                    if sym in self.rewarming:
                        self.rewarming.discard(sym)
                        log.info("%s: re-warmed, trading again", asset.upper())
                    lookback = min(cfg.vol_lookback_minutes * 60, clean)
                    sigma = max(series.sigma(lookback, horizon_s=cfg.vol_horizon_seconds),
                                cfg.min_sigma)
                    try:
                        await self.manage_exits(asset, now, sigma)
                    except Exception:
                        log.exception("error managing exits for %s", asset)
                    for tf in cfg.timeframes:
                        try:
                            await self.evaluate(asset, tf, now, sigma)
                        except Exception:
                            log.exception("error evaluating %s %s", asset, tf)
                await self.settle(now)
                if self.stopped_out() and not self.ledger.open:
                    total = self.ledger.pnl_total()
                    log.warning("STOPPED: total loss $%.2f reached the %.0f%% drawdown limit "
                                "($%.2f of $%.2f). No more trades. %s",
                                -total, cfg.max_drawdown_pct * 100, self.loss_limit(),
                                cfg.starting_capital_usd, self.ledger.summary())
                    return
                if now - last_status > 300:
                    last_status = now
                    self._status()
                await asyncio.sleep(cfg.poll_seconds)
        finally:
            feed_task.cancel()

    def _status(self) -> None:
        parts = []
        for a in self.cfg.assets:
            s = self.feed.series[f"{a}/usd"]
            if s.last:
                sym = f"{a}/usd"
                since = s.clean_since(PRICE_GAP_S)
                warm = (s.last_time - since) / 60 if since is not None else 0.0
                state = "" if self.feed.is_fresh(sym) else ", STALE: feed down"
                parts.append(f"{a.upper()} {s.last:,.2f} ({warm:.0f}m clean history{state})")
        cfg, total = self.cfg, self.ledger.pnl_total()
        log.info("status | %s | open %d | %s", " | ".join(parts) or "waiting for prices",
                 len(self.ledger.open), self.ledger.summary())
        log.info("status | capital $%.2f -> $%.2f (%+.1f%%) | stop at $%.2f (-%.0f%%) | "
                 "$%.2f of loss room left",
                 cfg.starting_capital_usd, cfg.starting_capital_usd + total,
                 total / cfg.starting_capital_usd * 100,
                 cfg.starting_capital_usd - self.loss_limit(), cfg.max_drawdown_pct * 100,
                 max(self.loss_room(), 0.0))


def market_winner(m) -> str | None:
    """'Up', 'Down', 'Invalid' (50/50) or None while unresolved."""
    if not m.state.closed:
        return None
    if getattr(m, "winner", None):                   # VistaPex reports it directly
        return m.winner
    for o in (m.outcomes.yes, m.outcomes.no):
        if o.price is not None and float(o.price) >= 0.99:
            return o.label.strip().capitalize()
    return None


# ---------------------------------------------------------------- calibration

async def calibration_report(ledger: Ledger, client, cfg: Config) -> str:
    """Model odds vs market price against real outcomes, from signals.csv.

    Brier score = mean squared error of a probability (lower is better). The
    market's probability is the best ask, which sits half a spread above fair,
    so the comparison slightly favours the model.
    """
    if not ledger.signals_file.exists():
        return "no signals.csv yet; run the bot first"
    with open(ledger.signals_file, newline="") as f:
        rows = list(csv.DictReader(f))
    now = time.time()
    ended = set()
    for r in rows:
        parts = r["slug"].split("-")                 # btc-updown-5m-1794927300
        if len(parts) != 4 or parts[2] not in WINDOW_SECONDS:
            continue
        if int(parts[3]) + WINDOW_SECONDS[parts[2]] < now - 60:
            ended.add(r["slug"])
    winners: dict[str, str] = {}
    for slug in sorted(ended):
        try:
            w = market_winner(await client.get_market(slug=slug))
        except Exception:
            w = None
        if w:
            winners[slug] = w

    # 1) Calibration on every market the bot watched. Each (window, side) counts
    #    once: its 10s samples are averaged first, so long windows don't dominate.
    per_ws: dict[tuple[str, str], list[tuple[float, float]]] = collections.defaultdict(list)
    for r in rows:
        w = winners.get(r["slug"])
        try:
            p, ask = float(r["p_model"]), float(r["best_ask"])
        except (TypeError, ValueError):
            continue
        if not w or not 0 < ask < 1:
            continue
        y = 0.5 if w == "Invalid" else float(w == r["side"])
        per_ws[(r["slug"], r["side"])].append(((p - y) ** 2, (ask - y) ** 2))
    if not per_ws:
        return f"no resolved windows yet ({len(ended)} ended, {len(winners)} resolved)"
    b_model = sum(sum(e[0] for e in v) / len(v) for v in per_ws.values()) / len(per_ws)
    b_mkt = sum(sum(e[1] for e in v) / len(v) for v in per_ws.values()) / len(per_ws)
    lines = [
        f"Calibration on {len(winners)} resolved windows (every market watched, traded or not)",
        f"  Brier score (lower is better): model {b_model:.4f} | market {b_mkt:.4f}"
        f"  -> {'market' if b_mkt <= b_model else 'model'} is better calibrated",
    ]
    lines += ["", *trade_report(ledger.settled_rows())]
    return "\n".join(lines)


def trade_report(rows: list[dict]) -> list[str]:
    """Did the trades the bot actually took win more often than their price?

    `avg_price` is cost per share kept, fees included, so it is the win rate a
    trade needs to break even. Edge means: actual win rate clearly above it.
    """
    rows = [r for r in rows if r.get("outcome") in ("Up", "Down", "Invalid")]
    if not rows:
        return ["Trades: none settled yet"]

    def line(rs: list[dict], label: str) -> str:
        n = len(rs)
        model = sum(float(r["p_model"]) for r in rs) / n
        paid = sum(float(r["avg_price"]) for r in rs) / n
        won = sum(0.5 if r["outcome"] == "Invalid" else float(r["outcome"] == r["side"])
                  for r in rs) / n
        pnl = sum(float(r["pnl"]) for r in rs)
        cost = sum(float(r["cost"]) for r in rs)
        return (f"  {label:10} n={n:4} | model said {model:5.1%} | paid {paid:5.1%} | "
                f"won {won:5.1%} | P&L ${pnl:+8.2f} ({pnl / cost:+.1%})")

    out = ["Trades (paid = break-even win rate, fees included)", line(rows, "all")]
    by_tf: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        by_tf[r["timeframe"]].append(r)
    if len(by_tf) > 1:
        out += [line(v, k) for k, v in sorted(by_tf.items())]

    # trades in the same 5-minute slot move together: test on slots, not trades
    slots: dict[int, float] = collections.defaultdict(float)
    for r in rows:
        slots[int(float(r["window_start"])) // 300] += float(r["pnl"])
    s = list(slots.values())
    if len(s) >= 2 and statistics.pstdev(s) > 0:
        t = statistics.mean(s) / (statistics.pstdev(s) / math.sqrt(len(s)))
        verdict = ("looks like a real edge" if t >= 2 else
                   "consistent with luck; no evidence of edge yet" if t > -2 else
                   "losing more than luck explains")
        out.append(f"  t-stat over {len(s)} independent time slots: {t:+.2f} -> {verdict}")
        out.append("  (about +2 or more, over 100+ trades, before trusting it)")
    return out


# --------------------------------------------------------------------- main

async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", action="store_true", help="place real orders (default: paper)")
    ap.add_argument("--config", default=None,
                    help="settings file (default config.toml; config-mm.toml with --market-make)")
    ap.add_argument("--summary", action="store_true", help="print results so far and exit")
    ap.add_argument("--calibration", action="store_true",
                    help="compare the model's odds with the market's on resolved windows, then exit")
    ap.add_argument("--source", choices=["vistapex", "polymarket"],
                    help="where prices, books and orders come from (default: config 'source')")
    ap.add_argument("--vistapex-login", action="store_true",
                    help="save your VistaPex (Privy) login for live trading, then exit")
    ap.add_argument("--diagnose", action="store_true",
                    help="no trading: measure whether our price feed is late or mis-scaled "
                         "versus the market, then print a report")
    ap.add_argument("--minutes", type=float, default=30.0, help="how long --diagnose runs")
    ap.add_argument("--diagnose-report", nargs="?", const="latest", metavar="FILE",
                    help="re-print the report for a saved diagnostic run (default: newest)")
    ap.add_argument("--market-make", action="store_true",
                    help="paper market maker: quote both sides instead of taking (no orders sent)")
    ap.add_argument("--mm-summary", action="store_true", help="print paper market maker results")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpcore", "websockets"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if args.market_make or args.mm_summary:
        # the market maker has its own settings file, capital and data folder
        import mm
        cfg = mm.load_config(Path(args.config or HERE / "config-mm.toml"))
        mcfg = mm.MMConfig.from_dict(cfg.mm)
        if args.mm_summary:
            print("\n".join(mm.summary_lines(HERE / mcfg.data_dir)))
            return
        if args.live:
            sys.exit("--market-make is paper only for now; drop --live.")
        if cfg.engine == "polymarket":                 # v2: Polymarket's own data (mm_poly.py)
            import mm_poly
            await mm_poly.run(cfg)
        else:
            await run_vistapex(cfg, live=False, login=False, market_make=True)
        return

    cfg = Config.load(Path(args.config or HERE / "config.toml"))
    source = args.source or cfg.source
    if args.vistapex_login:
        source = "vistapex"
    if args.diagnose_report:
        import diagnose
        if args.diagnose_report == "latest":
            files = sorted((HERE / "data" / "diagnostics").glob("*.csv"),
                           key=lambda f: f.stat().st_mtime)
            if not files:
                sys.exit("No diagnostic runs yet. Run: python bot.py --diagnose")
            path = files[-1]
        else:
            path = Path(args.diagnose_report)
        print("\n".join(diagnose.report(diagnose.load_rows(path), str(path))))
        return
    if args.summary:
        mode = ("vistapex" if source == "vistapex" else "live") if args.live else "paper"
        print(f"[{mode}]", Ledger(mode).summary())
        return
    if args.calibration:
        mode = ("vistapex" if source == "vistapex" else "live") if args.live else "paper"
        if source == "vistapex":
            import vistapex as vx
            url = str(cfg.vistapex.get("api_base_url") or "").rstrip("/")
            if not url:
                sys.exit("Set [vistapex] api_base_url in config.toml.")
            client = vx.VistapexClient(vx.VistapexAPI(url))
        else:
            client = AsyncPublicClient()
        try:
            print(f"[{mode}]", await calibration_report(Ledger(mode), client, cfg))
        finally:
            await client.close()
        return

    if args.diagnose and args.live:
        sys.exit("--diagnose never trades; drop --live.")
    if source == "vistapex":
        await run_vistapex(cfg, live=args.live, login=args.vistapex_login,
                           diagnose_minutes=args.minutes if args.diagnose else None,
                           market_make=args.market_make)
        return

    if args.live:
        key = os.environ.get("POLYMARKET_PRIVATE_KEY")
        if not key:
            sys.exit("Set POLYMARKET_PRIVATE_KEY (and POLYMARKET_WALLET_ADDRESS) to trade live.")
        client = await AsyncSecureClient.create(
            private_key=key, wallet=os.environ.get("POLYMARKET_WALLET_ADDRESS") or None)
        try:
            bal = await client.get_balance_allowance(asset_type="COLLATERAL")
            log.info("LIVE TRADING | wallet balance: %.2f pUSD", bal.balance / 1e6)
        except Exception as e:
            log.warning("could not read balance: %s", e)
        executor = LiveExecutor()
    else:
        client = AsyncPublicClient()
        executor = PaperExecutor()

    try:
        if args.diagnose:
            await run_diagnose(Bot(cfg, client, executor), args.minutes, "polymarket")
        else:
            await Bot(cfg, client, executor).run()
    finally:
        await client.close()


async def run_diagnose(bot: "Bot", minutes: float, source: str) -> None:
    import diagnose
    d = diagnose.Diagnoser(bot, HERE / "data" / "diagnostics", minutes, source)
    try:
        text = await d.run()
    except (KeyboardInterrupt, asyncio.CancelledError):
        text = "\n".join(diagnose.report(d.rows, str(d.path)))
        print("\n" + text)
        raise
    print("\n" + text)


async def run_vistapex(cfg: Config, *, live: bool, login: bool,
                       diagnose_minutes: float | None = None, market_make: bool = False) -> None:
    import vistapex as vx

    vcfg = cfg.vistapex
    api_url = str(vcfg.get("api_base_url") or "").rstrip("/")
    if not api_url:
        sys.exit("Set [vistapex] api_base_url in config.toml (the VistaPex API, e.g. https://api.<domain>).")
    ws_url = str(vcfg.get("ws_url") or api_url.replace("https://", "wss://").replace("http://", "ws://"))
    api = vx.VistapexAPI(api_url)
    session = None
    if live or login:
        session = vx.PrivySession(HERE / "data" / "vistapex" / "session.json",
                                  app_origin=str(vcfg.get("app_origin") or ""),
                                  privy_auth_url=str(vcfg.get("privy_auth_url") or vx.PRIVY_AUTH_URL))
        if vcfg.get("wallet_address"):
            session.data["wallet_address"] = vcfg["wallet_address"]
    client = vx.VistapexClient(api, session, max_book_age_s=float(vcfg.get("max_book_age_s", 5)))
    try:
        if login:
            await vx.interactive_login(session, api)
            return
        if live:
            if not session.data.get("refresh_token"):
                sys.exit("No VistaPex login saved. Run: python bot.py --vistapex-login")
            try:
                bal = await client.balance()
                log.info("LIVE TRADING via VistaPex | cash: $%.2f",
                         float(bal.get("cashUsd") or bal.get("usd") or 0))
            except Exception as e:
                sys.exit(f"Could not use the saved VistaPex login: {e}")
            executor = vx.VistapexExecutor()
        else:
            executor = PaperExecutor()
        feed = vx.VistapexFeed(ws_url, [f"{a}/usd" for a in cfg.assets])
        if market_make:
            import mm
            mcfg = mm.MMConfig.from_dict(cfg.mm)
            await mm.PaperMarketMaker(cfg, mcfg, client, feed, HERE / mcfg.data_dir).run()
            return
        bot = Bot(cfg, client, executor, feed=feed)
        if diagnose_minutes is not None:
            await run_diagnose(bot, diagnose_minutes, "vistapex")
        else:
            await bot.run()
    finally:
        await client.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nstopped.")
