"""Offline tests: math, TWAP, order-book walking, and a full paper-trade cycle
against a fake Polymarket client. Run with:  python -m pytest -q
"""

import asyncio
import math
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import bot as botmod                                   # noqa: E402
from model import plan_buy, plan_sell, prob_up, realized_vol, taker_fee_usd  # noqa: E402
from price_feed import PriceSeries                     # noqa: E402


# ------------------------------------------------------------------ model

def test_fee_matches_polymarket_example():
    # Polymarket docs: 100 shares at 50c in crypto (rate 0.072) -> $1.80
    assert taker_fee_usd(100, 0.50, 0.072) == pytest.approx(1.80)


def test_prob_up_basic_shape():
    kw = dict(price_to_beat=100.0, seconds_left=300, sigma_per_sqrt_s=1e-4)
    assert prob_up(spot=100.0, **kw) == pytest.approx(0.5)
    assert prob_up(spot=100.2, **kw) > 0.5 > prob_up(spot=99.8, **kw)
    # same lead is worth more with less time left
    assert prob_up(spot=100.1, price_to_beat=100, seconds_left=90, sigma_per_sqrt_s=1e-4) > \
           prob_up(spot=100.1, price_to_beat=100, seconds_left=600, sigma_per_sqrt_s=1e-4)


def test_prob_up_is_calibrated_against_twap_settlement():
    """Monte Carlo: simulate random walks, settle on a 60s average exactly like
    Polymarket, and check the formula's probabilities match observed frequencies."""
    rng = random.Random(7)
    sigma, W, dt = 2e-4, 60, 1.0
    for seconds_left, lead in [(240, 0.002), (120, 0.001), (45, 0.0005)]:
        spot, ptb = 100 * (1 + lead), 100.0
        # for seconds_left < W, part of the closing average already happened at `spot`
        realized = spot if seconds_left < W else None
        p = prob_up(spot=spot, price_to_beat=ptb, seconds_left=seconds_left,
                    sigma_per_sqrt_s=sigma, twap_window_s=W, realized_avg_in_window=realized)
        wins, n = 0, 6000
        for _ in range(n):
            s, path = spot, []
            for _ in range(int(seconds_left)):
                s *= math.exp(sigma * math.sqrt(dt) * rng.gauss(0, 1))
                path.append(s)
            tail = path[-W:] if seconds_left >= W else [spot] * int(W - seconds_left) + path
            wins += sum(tail) / len(tail) >= ptb
        assert wins / n == pytest.approx(p, abs=0.025), (seconds_left, p, wins / n)


def test_realized_vol_recovers_true_sigma():
    rng = random.Random(1)
    true_sigma, step = 1.5e-4, 5.0
    px = [100.0]
    for _ in range(2000):
        px.append(px[-1] * math.exp(true_sigma * math.sqrt(step) * rng.gauss(0, 1)))
    assert realized_vol(px, step) == pytest.approx(true_sigma, rel=0.06)


def test_plan_buy_respects_edge_budget_and_price_cap():
    asks = [(0.55, 4), (0.50, 6), (0.60, 100), (0.95, 100)]
    plan = plan_buy(asks, p_win=0.62, budget_usd=10, fee_rate=0.072, min_edge=0.05, max_price=0.9)
    # 0.50 level: edge (0.62*(1-0.036)-0.50)/0.50 = 19.5% ok
    # 0.55 level: (0.62*0.9676-0.55)/0.55 = 9.1% ok ; 0.60 level: (0.62*0.9712-0.60)/0.60 = 0.36% -> stop
    assert plan.levels_used == 2 and plan.worst_price == 0.55
    assert plan.notional == pytest.approx(0.50 * 6 + 0.55 * 4)
    assert plan.notional <= 10
    assert plan.shares_net < plan.shares_bought          # buy fee taken in shares
    assert plan.edge(0.62) > 0.05

    nothing = plan_buy(asks, p_win=0.50, budget_usd=10, fee_rate=0.072, min_edge=0.05, max_price=0.9)
    assert nothing.notional == 0

    capped = plan_buy([(0.93, 50)], p_win=0.99, budget_usd=10, fee_rate=0.072, min_edge=0.01, max_price=0.9)
    assert capped.notional == 0


def test_plan_sell_only_sells_levels_that_beat_holding():
    bids = [(0.30, 100), (0.70, 4), (0.66, 3)]
    # holding is worth 0.60/share; 0.70 nets 0.70-0.072*0.7*0.3=0.6849 >= 0.618 ok,
    # 0.66 nets 0.6430 ok, 0.30 nets 0.2849 -> stop
    plan = plan_sell(bids, shares=10, p_win=0.60, fee_rate=0.072, min_edge=0.03)
    assert plan.levels_used == 2 and plan.shares_sold == pytest.approx(7)
    assert plan.worst_price == 0.66
    assert plan.gross_usd == pytest.approx(0.70 * 4 + 0.66 * 3)
    assert plan.net_usd == pytest.approx(plan.gross_usd - taker_fee_usd(4, 0.7, 0.072)
                                         - taker_fee_usd(3, 0.66, 0.072))

    # bids below model value -> hold
    assert plan_sell(bids, shares=10, p_win=0.80, fee_rate=0.072, min_edge=0.03).shares_sold == 0
    # never sells more than held
    assert plan_sell([(0.9, 100)], shares=6, p_win=0.5, fee_rate=0.072,
                     min_edge=0.03).shares_sold == pytest.approx(6)
    # stop-loss sells into every bid regardless of value
    forced = plan_sell(bids, shares=10, p_win=0.80, fee_rate=0.072, min_edge=0.03, force=True)
    assert forced.shares_sold == pytest.approx(10) and forced.worst_price == 0.30


def test_plan_buy_budget_limits_size():
    plan = plan_buy([(0.40, 1000)], p_win=0.6, budget_usd=5, fee_rate=0.072, min_edge=0.05, max_price=0.9)
    assert plan.notional == pytest.approx(5.0)
    assert plan.shares_bought == pytest.approx(12.5)


# ------------------------------------------------------------------- TWAP

def test_twap_step_function():
    s = PriceSeries()
    s.add(0, 100)
    s.add(30, 110)
    s.add(45, 90)
    # [0,60]: 100 for 30s, 110 for 15s, 90 for 15s
    assert s.twap(0, 60) == pytest.approx((100 * 30 + 110 * 15 + 90 * 15) / 60)
    assert s.twap(-10, 60) is None                    # no data that far back
    assert s.value_at(44) == 110 and s.value_at(45) == 90


def test_gap_detection():
    s = PriceSeries()
    for t in list(range(0, 100)) + list(range(400, 500)):    # 300s outage
        s.add(t, 100)
    assert s.max_gap(0, 99) == 1
    assert s.max_gap(50, 450) == pytest.approx(301)
    assert s.max_gap(-10, 50) == float("inf")                 # no data that far back
    assert s.clean_since(30) == 400
    assert s.clean_since(1000) == 0


def test_out_of_order_ticks_are_inserted():
    s = PriceSeries()
    for t, p in [(0, 1), (20, 3), (10, 2)]:
        s.add(t, p)
    assert s.ts == [0, 10, 20] and s.px == [1, 2, 3]


# ------------------------------------------------------- full paper cycle

class FakeClient:
    """Mimics the parts of the polymarket SDK the bot uses."""

    def __init__(self, up_asks, down_asks, up_bids=(), down_bids=()):
        self.books = {"UP": up_asks, "DOWN": down_asks}
        self.bids = {"UP": list(up_bids), "DOWN": list(down_bids)}
        self.min_order_size = 5
        self.closed = False
        self.winner = None

    def _market(self):
        def outcome(label, tid):
            price = None if self.winner is None else (1.0 if label == self.winner else 0.0)
            return NS(label=label, token_id=tid, position_id=None, price=price)
        return NS(
            version=None, condition_id="0xabc",
            outcomes=NS(yes=outcome("Up", "UP"), no=outcome("Down", "DOWN")),
            trading=NS(fees_enabled=True, fee_schedule=NS(rate=0.072), minimum_order_size=5),
            state=NS(accepting_orders=not self.closed, closed=self.closed),
        )

    async def get_market(self, slug):
        return self._market()

    async def get_order_book(self, asset_id):
        asks = [NS(price=p, size=s) for p, s in self.books[asset_id]]
        bids = [NS(price=p, size=s) for p, s in sorted(self.bids[asset_id])]  # lowest first
        return NS(asks=asks, bids=bids, min_order_size=self.min_order_size)


def make_bot(tmp_path, client):
    cfg = botmod.Config.load(ROOT / "config.toml")
    cfg.assets, cfg.timeframes = ["btc"], ["5m"]
    cfg.stake_usd = 5.0                                  # independent of the user's config.toml
    cfg.strategy = "model"                            # these tests cover the model rule
    botmod.HERE = tmp_path                               # keep test data out of the repo
    return botmod.Bot(cfg, client, botmod.PaperExecutor())


def seed_prices(series, start, now, ptb, spot):
    for t in range(int(start) - 1200, int(start)):
        series.add(t, ptb * (1 + 0.0001 * math.sin(t / 7)))   # ~1 hr of wiggle, averages ~ptb
    for t in range(int(start), int(now) + 1):
        series.add(t, spot)


def test_paper_trade_opens_and_settles(tmp_path):
    client = FakeClient(up_asks=[(0.55, 50)], down_asks=[(0.50, 50)])
    b = make_bot(tmp_path, client)
    now = (time.time() // 300) * 300 + 200                   # 100s left in a 5m window
    start = int(now // 300) * 300
    series = b.feed.series["btc/usd"]
    seed_prices(series, start, now, ptb=100_000, spot=100_080)  # BTC up $80 with 100s left

    sigma = max(series.sigma(1800), b.cfg.min_sigma)
    asyncio.run(b.evaluate("btc", "5m", now, sigma))
    assert len(b.ledger.open) == 1
    pos = b.ledger.open[0]
    assert pos.side == "Up" and pos.p_model > 0.75 and pos.cost <= b.cfg.stake_usd + 1e-9

    # same window again -> no second trade
    asyncio.run(b.evaluate("btc", "5m", now + 2, sigma))
    assert len(b.ledger.open) == 1

    # market resolves Up
    client.closed, client.winner = True, "Up"
    asyncio.run(b.settle(start + 300 + 30))
    assert not b.ledger.open
    rows = b.ledger.settled_rows()
    assert rows[0]["outcome"] == "Up"
    assert float(rows[0]["pnl"]) == pytest.approx(pos.shares - pos.cost)
    assert (tmp_path / "data" / "paper" / "signals.csv").exists()


def test_no_trade_when_market_price_is_fair(tmp_path):
    client = FakeClient(up_asks=[(0.97, 50)], down_asks=[(0.06, 50)])
    b = make_bot(tmp_path, client)
    now = (time.time() // 300) * 300 + 200
    start = int(now // 300) * 300
    series = b.feed.series["btc/usd"]
    seed_prices(series, start, now, ptb=100_000, spot=100_080)
    asyncio.run(b.evaluate("btc", "5m", now, max(series.sigma(1800), b.cfg.min_sigma)))
    assert b.ledger.open == []


def _open_up_position(tmp_path, client):
    b = make_bot(tmp_path, client)
    b.cfg.exit_enabled = True                    # independent of the user's config.toml
    now = (time.time() // 300) * 300 + 150                   # 150s left in a 5m window
    start = int(now // 300) * 300
    series = b.feed.series["btc/usd"]
    seed_prices(series, start, now, ptb=100_000, spot=100_080)
    sigma = max(series.sigma(1800), b.cfg.min_sigma)
    asyncio.run(b.evaluate("btc", "5m", now, sigma))
    assert len(b.ledger.open) == 1
    return b, b.ledger.open[0], now, start, sigma


def test_holds_when_bids_are_below_model_value(tmp_path):
    client = FakeClient(up_asks=[(0.55, 50)], down_asks=[(0.50, 50)], up_bids=[(0.50, 100)])
    b, pos, now, start, sigma = _open_up_position(tmp_path, client)
    asyncio.run(b.manage_exits("btc", now + 2, sigma))
    assert b.ledger.open == [pos] and pos.shares_sold == 0


def test_paper_exit_sells_when_price_turns(tmp_path):
    client = FakeClient(up_asks=[(0.55, 50)], down_asks=[(0.50, 50)])
    b, pos, now, start, sigma = _open_up_position(tmp_path, client)
    cost, shares = pos.cost, pos.shares
    # BTC drops below the line: Up is now unlikely, but someone still bids 0.50
    series = b.feed.series["btc/usd"]
    for t in range(int(now) + 1, int(now) + 30):
        series.add(t, 99_900)
    client.bids["UP"] = [(0.50, 100)]
    asyncio.run(b.manage_exits("btc", now + 29, sigma))
    assert b.ledger.open == []
    row = b.ledger.settled_rows()[0]
    assert row["settled_by"] == "sold" and row["exit_reason"] == "edge"
    expected = shares * 0.5 - taker_fee_usd(shares, 0.5, 0.072)
    assert float(row["exit_usd"]) == pytest.approx(expected)
    assert float(row["pnl"]) == pytest.approx(expected - cost)


def test_stop_loss_sells_and_partial_sell_pnl(tmp_path):
    client = FakeClient(up_asks=[(0.55, 50)], down_asks=[(0.50, 50)])
    b, pos, now, start, sigma = _open_up_position(tmp_path, client)
    series = b.feed.series["btc/usd"]
    for t in range(int(now) + 1, int(now) + 30):
        series.add(t, 99_900)
    b.cfg.stop_loss_prob = 0.30
    held = pos.shares
    client.bids["UP"] = [(0.05, 5)]                          # only 5 shares bid, at a bad price
    asyncio.run(b.manage_exits("btc", now + 29, sigma))
    assert b.ledger.open == [pos]                            # partial sell
    assert pos.shares == pytest.approx(held - 5) and pos.exit_reason == "stop"
    got = 5 * 0.05 - taker_fee_usd(5, 0.05, 0.072)
    assert pos.exit_usd == pytest.approx(got)
    # remainder settles as a win: P&L counts both the sell and the payout
    client.bids["UP"] = []
    client.closed, client.winner = True, "Up"
    asyncio.run(b.settle(start + 300 + 30))
    row = b.ledger.settled_rows()[0]
    assert float(row["pnl"]) == pytest.approx(got + (held - 5) - pos.cost)


class FakeSecureClient(FakeClient):
    """Adds the live-trading calls: market orders, balances, settlement."""

    def __init__(self, *a, balance_shares=0.0, **kw):
        super().__init__(*a, **kw)
        self.balance_shares = balance_shares
        self.orders = []

    async def place_market_order(self, **kw):
        self.orders.append(kw)
        if kw["side"] == "BUY":       # spend `amount` at 0.55
            amt = float(kw["amount"])
            return NS(ok=True, status="matched", order_id="o1",
                      making_amount=amt, taking_amount=amt / 0.55)
        sh = float(kw["shares"])      # sell at 0.50
        return NS(ok=True, status="matched", order_id="o2",
                  making_amount=sh, taking_amount=sh * 0.50)

    async def get_balance_allowance(self, asset_type, asset_id):
        return NS(balance=int(self.balance_shares * 1e6), allowances={})

    async def wait_for_order_fill_settlement(self, order, timeout_s=60):
        return ()


def test_live_fill_accounting_and_reconcile(tmp_path):
    client = FakeSecureClient(up_asks=[(0.55, 50)], down_asks=[(0.50, 50)])
    cfg = botmod.Config.load(ROOT / "config.toml")
    cfg.assets, cfg.timeframes = ["btc"], ["5m"]
    cfg.stake_usd = 5.0
    cfg.strategy = "model"                            # these tests cover the model rule
    botmod.HERE = tmp_path
    b = botmod.Bot(cfg, client, botmod.LiveExecutor())
    now = (time.time() // 300) * 300 + 150
    start = int(now // 300) * 300
    series = b.feed.series["btc/usd"]
    seed_prices(series, start, now, ptb=100_000, spot=100_080)
    sigma = max(series.sigma(1800), cfg.min_sigma)

    async def run():
        await b.evaluate("btc", "5m", now, sigma)
        pos = b.ledger.open[0]
        matched = pos.cost / 0.55
        # estimate = matched shares minus the buy fee (taken in shares)
        assert pos.shares == pytest.approx(matched * (1 - 0.072 * 0.45))
        # wallet reports the real balance -> bot adopts it
        client.balance_shares = 8.0
        await asyncio.gather(*b._bg)
        assert pos.shares == pytest.approx(8.0)

        # sell: wallet holds only 6 now -> never sells more than held; fee charged in USD
        client.balance_shares = 6.0
        win = await b.get_window("btc", "5m", start)
        fill = await b.exec.sell(client, win, pos, botmod.SellPlan(
            shares_sold=8.0, gross_usd=4.0, worst_price=0.5, levels_used=1), cfg)
        assert float(client.orders[-1]["shares"]) == pytest.approx(6.0)
        assert client.orders[-1]["min_price"] == botmod.Decimal("0.5")
        assert fill["shares"] == pytest.approx(6.0)
        assert fill["usd"] == pytest.approx(3.0 - taker_fee_usd(6, 0.5, 0.072))

    asyncio.run(run())


def test_csv_columns_upgrade_keeps_old_rows(tmp_path):
    path = tmp_path / "t.csv"
    botmod.Ledger._append_csv(path, {"a": 1, "pnl": -2})
    botmod.Ledger._append_csv(path, {"a": 3, "pnl": 4, "exit_usd": 5})
    import csv
    rows = list(csv.DictReader(open(path)))
    assert [r["pnl"] for r in rows] == ["-2", "4"] and rows[1]["exit_usd"] == "5"


def test_long_shot_is_not_bought_on_floor_odds(tmp_path):
    # BTC far above the line: Up is near-certain, Down near-impossible. A cheap
    # Down ask must not look like edge just because odds were floored at 3%.
    client = FakeClient(up_asks=[(0.995, 50)], down_asks=[(0.02, 500)])
    b = make_bot(tmp_path, client)
    now = (time.time() // 300) * 300 + 250
    start = int(now // 300) * 300
    series = b.feed.series["btc/usd"]
    seed_prices(series, start, now, ptb=100_000, spot=100_400)
    asyncio.run(b.evaluate("btc", "5m", now, max(series.sigma(1800), b.cfg.min_sigma)))
    assert b.ledger.open == []


def test_min_entry_price_skips_cheap_asks(tmp_path):
    # model thinks Down is ~20%, market sells it at 5c: tempting, but below min_entry_price
    client = FakeClient(up_asks=[(0.97, 50)], down_asks=[(0.05, 500)])
    b = make_bot(tmp_path, client)
    b.cfg.min_entry_price = 0.15
    now = (time.time() // 300) * 300 + 200
    start = int(now // 300) * 300
    series = b.feed.series["btc/usd"]
    seed_prices(series, start, now, ptb=100_000, spot=100_020)
    asyncio.run(b.evaluate("btc", "5m", now, 2e-4))
    assert b.ledger.open == []
    b.cfg.min_entry_price = 0.0
    asyncio.run(b.evaluate("btc", "5m", now, 2e-4))
    assert len(b.ledger.open) == 1 and b.ledger.open[0].side == "Down"


def test_min_order_usd_blocks_tiny_buys(tmp_path):
    # thin ask: only 1.5 shares at 0.55 = $0.83, below VistaPex's $1 market-buy floor
    client = FakeClient(up_asks=[(0.55, 1.5)], down_asks=[(0.50, 0.5)])
    client.min_order_size = 0                               # no share minimum: only the $ floor
    b = make_bot(tmp_path, client)
    orig = b.get_window

    async def with_floor(*a):
        win = await orig(*a)
        win.min_order_usd, win.min_order_size = 1.0, 0.0
        return win
    b.get_window = with_floor
    now = (time.time() // 300) * 300 + 200
    start = int(now // 300) * 300
    series = b.feed.series["btc/usd"]
    seed_prices(series, start, now, ptb=100_000, spot=100_080)
    asyncio.run(b.evaluate("btc", "5m", now, max(series.sigma(1800), b.cfg.min_sigma)))
    assert b.ledger.open == []
    client.books["UP"] = [(0.55, 50)]                       # enough depth -> trades
    b.ledger.traded_slugs.clear()
    asyncio.run(b.evaluate("btc", "5m", now + 2, max(series.sigma(1800), b.cfg.min_sigma)))
    assert len(b.ledger.open) == 1 and b.ledger.open[0].cost >= 1.0


def _loss_row(pnl):
    return {"pnl": pnl, "settled_at": time.time(), "cost": abs(pnl), "outcome": "Down",
            "side": "Up", "expected_edge": 0.1}


def test_drawdown_stop_limits_stake_then_blocks_and_shuts_down(tmp_path):
    client = FakeClient(up_asks=[(0.55, 50)], down_asks=[(0.50, 50)])
    client.min_order_size = 0
    b = make_bot(tmp_path, client)
    b.cfg.starting_capital_usd, b.cfg.max_drawdown_pct = 100.0, 0.25
    b.cfg.daily_loss_limit = 1000
    now = (time.time() // 300) * 300 + 200
    start = int(now // 300) * 300
    series = b.feed.series["btc/usd"]
    seed_prices(series, start, now, ptb=100_000, spot=100_080)
    sigma = max(series.sigma(1800), b.cfg.min_sigma)

    # $22 already lost: only $3 of room, so the $5 stake is cut to $3
    b.ledger._append_csv(b.ledger.trades_file, _loss_row(-22.0))
    assert b.loss_room() == pytest.approx(3.0) and not b.stopped_out()
    asyncio.run(b.evaluate("btc", "5m", now, sigma))
    pos = b.ledger.open[0]
    assert pos.cost == pytest.approx(3.0)
    # that open bet uses the remaining room: nothing more can be opened
    assert b.loss_room() == pytest.approx(0.0)
    b.ledger.traded_slugs.clear()
    asyncio.run(b.evaluate("btc", "5m", now + 2, sigma))
    assert len(b.ledger.open) == 1

    # it loses -> total loss is exactly $25: stopped, and the main loop exits
    client.closed, client.winner = True, "Down"
    asyncio.run(b.settle(start + 300 + 30))
    assert b.ledger.pnl_total() == pytest.approx(-25.0)
    assert b.stopped_out() and b.can_open() == (False, "drawdown limit reached")

    async def idle():
        await asyncio.sleep(3600)
    b.feed.run = idle
    asyncio.run(asyncio.wait_for(b.run(), timeout=5))     # returns instead of looping


def test_no_self_settlement_from_frozen_prices(tmp_path):
    """Regression: with the feed down, the bot settled two trades from the last
    frozen price and got both wrong. It must wait for the official result."""
    client = FakeClient(up_asks=[(0.55, 50)], down_asks=[(0.50, 50)])
    b, pos, now, start, sigma = _open_up_position(tmp_path, client)
    end = start + 300
    series = b.feed.series["btc/usd"]
    # feed dies 20s after entry and only comes back 30 min later
    for t in range(int(now) + 1, int(now) + 20):
        series.add(t, 100_080)
    for t in range(end + 1800, end + 1810):
        series.add(t, 100_080)
    assert b._estimated_winner(pos) is None
    asyncio.run(b.settle(end + 1810))                      # Polymarket unresolved too
    assert b.ledger.open == [pos]

    # continuous ticks through the close -> estimate allowed
    s2 = PriceSeries()
    for t in range(start - 100, end + 5):
        s2.add(t, 100_080)
    b.feed.series["btc/usd"] = s2
    assert b._estimated_winner(pos) == "Up"


def test_rewarm_after_feed_gap(tmp_path):
    client = FakeClient(up_asks=[(0.55, 50)], down_asks=[(0.50, 50)])
    b = make_bot(tmp_path, client)
    now = time.time()
    series = b.feed.series["btc/usd"]
    for t in range(int(now) - 3 * 3600, int(now) - 2 * 3600):   # an hour of data, 2h ago
        series.add(t, 100_000)
    for t in range(int(now) - 60, int(now) + 1):                # back for 60s
        series.add(t, 100_000)
    assert series.history_seconds() > 3600                      # old check would pass
    assert now - series.clean_since(botmod.PRICE_GAP_S) < b.cfg.warmup_minutes * 60


def test_calibration_report_scores_model_against_market(tmp_path):
    client = FakeClient(up_asks=[], down_asks=[])
    b = make_bot(tmp_path, client)
    start = int(time.time() // 300) * 300 - 600              # a window that has ended
    slug = f"btc-updown-5m-{start}"
    for side, p, ask in (("Up", 0.40, 0.20), ("Down", 0.60, 0.82)):
        b.ledger.signal({"time": start + 100, "slug": slug, "side": side, "seconds_left": 200,
                         "price_to_beat": 1, "spot": 1, "sigma": "1e-4", "p_model": p,
                         "best_ask": ask, "edge_at_stake": ""})
    client.closed, client.winner = True, "Down"
    # one settled trade: bought Up at 0.20 (model said 0.40), Up lost
    b.ledger._append_csv(b.ledger.trades_file, {
        "slug": slug, "timeframe": "5m", "side": "Up", "outcome": "Down", "p_model": 0.40,
        "avg_price": 0.20, "pnl": -5.0, "cost": 5.0, "window_start": start,
        "settled_at": time.time(), "expected_edge": 0.9})
    out = asyncio.run(botmod.calibration_report(b.ledger, client, b.cfg))
    assert "Calibration on 1 resolved windows" in out
    assert "market is better calibrated" in out
    assert "model said 40.0% | paid 20.0% | won  0.0%" in out


def test_trade_report_t_stat_over_slots():
    rows = []
    for i in range(40):                       # 40 slots, wins and losses balanced -> luck
        won = i % 2 == 0
        rows.append({"timeframe": "5m", "side": "Up", "outcome": "Up" if won else "Down",
                     "p_model": 0.5, "avg_price": 0.5, "pnl": 5.0 if won else -5.0,
                     "cost": 5.0, "window_start": 1_000_000 + i * 300})
    out = "\n".join(botmod.trade_report(rows))
    assert "won 50.0%" in out and "+0.00" in out and "consistent with luck" in out
    for r in rows:                             # now every slot wins
        r["outcome"], r["pnl"] = "Up", 5.0 + (r["window_start"] % 7)
    assert "looks like a real edge" in "\n".join(botmod.trade_report(rows))


def test_daily_loss_limit_blocks_new_trades(tmp_path):
    client = FakeClient(up_asks=[(0.55, 50)], down_asks=[(0.50, 50)])
    b = make_bot(tmp_path, client)
    b.cfg.daily_loss_limit = 25                    # independent of the user's config.toml
    b.cfg.starting_capital_usd = 10_000            # keep the drawdown stop out of this test
    b.ledger._append_csv(b.ledger.trades_file, {"pnl": -30, "settled_at": time.time(),
                                                 "cost": 30, "outcome": "Down", "side": "Up",
                                                 "expected_edge": 0.1})
    ok, why = b.can_open()
    assert not ok and "loss" in why


def test_volatility_over_30s_ignores_short_term_bounce():
    """5s returns pick up bid/ask bounce; 30s returns measure the real moves."""
    import random
    from model import realized_vol, realized_vol_horizon
    rnd = random.Random(7)
    true_sigma, step = 8e-5, 5.0
    level, prices = 0.0, []
    for _ in range(720):                                   # 1 hour of 5s samples
        level += rnd.gauss(0, true_sigma * step ** 0.5)
        prices.append(100 * math.exp(level + rnd.gauss(0, 1.5e-4)))   # + bounce
    short = realized_vol(prices, step)
    long_ = realized_vol_horizon(prices, step, 6)
    assert short > 1.4 * true_sigma                        # inflated by the bounce
    assert abs(long_ / true_sigma - 1) < 0.25              # close to the real volatility
    assert realized_vol_horizon(prices[:15], step, 6) == 0.0   # too little data


def test_120s_volatility_is_not_biased_low_on_short_history():
    import random
    import statistics
    from model import realized_vol_horizon
    rnd = random.Random(3)
    est = []
    for _ in range(400):
        level, prices = 0.0, []
        for _ in range(96):                                  # 8 minutes of 5s samples
            level += rnd.gauss(0, 8e-5 * 5 ** 0.5)
            prices.append(100 * math.exp(level))
        est.append(realized_vol_horizon(prices, 5.0, 24))
    assert abs(statistics.median(est) / 8e-5 - 1) < 0.12


def test_favourite_rule_buys_only_heavy_favourites_with_time_left(tmp_path):
    client = FakeClient(up_asks=[(0.93, 50)], down_asks=[(0.09, 50)])
    b = make_bot(tmp_path, client)
    b.cfg.strategy, b.cfg.fav_min_price, b.cfg.fav_max_price = "favourite", 0.90, 0.95
    b.cfg.fav_min_seconds_left = 240
    start = int(time.time() // 300) * 300
    series = b.feed.series["btc/usd"]
    seed_prices(series, start, start + 30, ptb=100_000, spot=100_000)   # model says ~50/50
    sigma = max(series.sigma(1800), b.cfg.min_sigma)
    asyncio.run(b.evaluate("btc", "5m", start + 30, sigma))             # 270s left
    assert len(b.ledger.open) == 1
    pos = b.ledger.open[0]
    assert pos.side == "Up" and abs(pos.avg_price - 0.93) < 0.02         # bought despite the model


def test_favourite_rule_skips_outside_band_or_late(tmp_path):
    for asks, offset in [((0.85, 0.16), 30), ((0.97, 0.04), 30), ((0.93, 0.09), 100)]:
        client = FakeClient(up_asks=[(asks[0], 50)], down_asks=[(asks[1], 50)])
        b = make_bot(tmp_path, client)
        b.cfg.strategy = "favourite"
        start = int(time.time() // 300) * 300
        series = b.feed.series["btc/usd"]
        seed_prices(series, start, start + offset, ptb=100_000, spot=100_000)
        asyncio.run(b.evaluate("btc", "5m", start + offset, b.cfg.min_sigma))
        assert not b.ledger.open, (asks, offset)        # 0.85 too cheap, 0.97 too dear, 200s left too late


def test_daily_cap_zero_means_no_cap(tmp_path):
    b = make_bot(tmp_path, FakeClient(up_asks=[(0.5, 50)], down_asks=[(0.5, 50)]))
    b.cfg.daily_loss_limit = 0
    b.ledger.pnl_today = lambda: -500.0
    b.loss_limit = lambda: 1e9
    assert b.can_open() == (True, "")
