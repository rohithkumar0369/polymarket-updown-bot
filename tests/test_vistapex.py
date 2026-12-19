"""Offline tests for the VistaPex route: session refresh, market/book mapping,
order bodies and fill parsing, the price feed, and a full paper cycle.
VistaPex and Privy are mocked with httpx.MockTransport."""

import asyncio
import base64
import json
import math
import os
import stat
import sys
import time
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import bot as botmod                                     # noqa: E402
import vistapex as vx                                    # noqa: E402
from model import taker_fee_usd                          # noqa: E402

MID = "11111111-2222-4333-8444-555555555555"
API = "https://api.example.test"


def make_jwt(**claims) -> str:
    enc = lambda d: base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")
    return f"{enc({'alg': 'ES256'})}.{enc(claims)}.sig"


def ok(data):
    return httpx.Response(200, json={"success": True, "data": data})


class FakeVistapex:
    """Routes for the VistaPex API and Privy's session refresh."""

    def __init__(self):
        self.calls = []
        self.book = {
            "timestamp": str(int(time.time())), "min_order_size": "5",
            "yes": {"bids": [{"price": "0.5000", "size": "100"}],
                    "asks": [{"price": "0.5500", "size": "50"}]},
            "no": {"bids": [{"price": "0.4400", "size": "50"}],
                   "asks": [{"price": "0.5000", "size": "100"}]},
        }
        self.market = {"id": MID, "slug": "btc-updown-5m-0", "status": "ACTIVE",
                       "resolution": "PENDING", "acceptingOrders": True,
                       "cryptoOpenPrice": 100_000, "polymarketConditionId": "0xabc"}
        self.builder_bps = 0
        self.order_responses = []
        self.privy_ok = True
        self.new_access = make_jwt(sub="did:privy:me", aud="app-123", exp=time.time() + 3600)

    def handler(self, req: httpx.Request) -> httpx.Response:
        self.calls.append(req)
        path = req.url.path
        if req.url.host == "auth.privy.io":
            if not self.privy_ok:
                return httpx.Response(401, json={"error": "invalid refresh token"})
            return httpx.Response(200, json={"token": self.new_access,
                                             "refresh_token": "rt-2", "identity_token": None})
        if path == "/api/users/sync":
            return ok({"token": make_jwt(userId="u1", exp=time.time() + 30 * 86400),
                       "user": {"id": "u1"}})
        if path.startswith("/api/markets/") and path.endswith("/polymarket-fee"):
            return ok({"feesEnabled": True, "feeDetails": {"feeRate": 0.072, "exponent": 1},
                       "vistapexBuilderFeeBps": self.builder_bps})
        if path.startswith("/api/markets/"):
            return ok(self.market)
        if path == f"/api/trades/orderbook/{MID}":
            return ok(self.book)
        if path == "/api/trades/polymarket/order":
            status, body = self.order_responses.pop(0)
            if status != 200:
                return httpx.Response(status, json={"success": False, "error": body})
            return ok(body)
        if path == "/api/trades/polymarket/balance":
            return ok({"cashUsd": 42.0})
        return httpx.Response(404, json={"success": False, "error": {"message": "nope"}})


def make_client(tmp_path, fake, *, logged_in=True, access_exp=None):
    http = httpx.AsyncClient(transport=httpx.MockTransport(fake.handler))
    api = vx.VistapexAPI(API, http=http)
    session = None
    if logged_in:
        session = vx.PrivySession(tmp_path / "session.json", app_origin="https://app.example.test",
                                  http=http)
        exp = access_exp if access_exp is not None else time.time() + 3600
        session.data = {"refresh_token": "rt-1",
                        "access_token": make_jwt(sub="did:privy:me", aud="app-123", exp=exp)}
    return vx.VistapexClient(api, session)


def bodies(fake, path):
    return [json.loads(r.content) for r in fake.calls if r.url.path == path]


# ------------------------------------------------------------------ session

def test_privy_refresh_rotates_and_persists_token(tmp_path):
    fake = FakeVistapex()
    client = make_client(tmp_path, fake, access_exp=time.time() + 60)   # about to expire

    tok = asyncio.run(client.session.privy_access_token())
    assert tok == fake.new_access
    req = [r for r in fake.calls if r.url.host == "auth.privy.io"][0]
    assert req.url.path == "/api/v1/sessions"
    assert json.loads(req.content) == {"refresh_token": "rt-1"}
    assert req.headers["privy-app-id"] == "app-123"                    # from the token's aud
    assert req.headers["origin"] == "https://app.example.test"
    saved = json.loads((tmp_path / "session.json").read_text())
    assert saved["refresh_token"] == "rt-2"                             # rotated token kept
    assert stat.S_IMODE(os.stat(tmp_path / "session.json").st_mode) == 0o600


def test_fresh_token_is_not_refreshed_and_failure_is_clear(tmp_path):
    fake = FakeVistapex()
    client = make_client(tmp_path, fake)
    asyncio.run(client.session.privy_access_token())
    assert not [r for r in fake.calls if r.url.host == "auth.privy.io"]

    fake.privy_ok = False
    client2 = make_client(tmp_path, fake, access_exp=time.time() - 10)
    with pytest.raises(vx.SessionExpired, match="vistapex-login"):
        asyncio.run(client2.session.privy_access_token())


# ------------------------------------------------------------ market + book

def test_market_and_book_mapping(tmp_path):
    fake = FakeVistapex()
    fake.builder_bps = 50
    client = make_client(tmp_path, fake, logged_in=False)

    async def run():
        m = await client.get_market(slug="btc-updown-5m-0")
        assert m.outcomes.yes.label == "Up" and m.outcomes.yes.token_id == f"{MID}:YES"
        assert m.outcomes.no.token_id == f"{MID}:NO"
        assert m.trading.fee_schedule.rate == 0.072 and m.trading.extra_fee_rate == 0.005
        assert m.trading.minimum_order_size == 0 and m.trading.minimum_order_usd == 1.0
        assert m.price_to_beat == 100_000 and not m.state.closed and m.state.accepting_orders
        up = await client.get_order_book(asset_id=f"{MID}:YES")
        down = await client.get_order_book(asset_id=f"{MID}:NO")
        assert [(l.price, l.size) for l in up.asks] == [(0.55, 50)]
        assert [(l.price, l.size) for l in down.bids] == [(0.44, 50)]
        # Up and Down came from one request
        assert len([r for r in fake.calls if "orderbook" in r.url.path]) == 1

        fake.market.update(status="RESOLVED", resolution="INVALID")
        m = await client.get_market(slug="btc-updown-5m-0")
        assert m.state.closed and m.winner == "Invalid"

    asyncio.run(run())


def test_stale_or_fallback_book_has_no_liquidity(tmp_path):
    fake = FakeVistapex()
    fake.book["timestamp"] = str(int(time.time()) - 60)
    client = make_client(tmp_path, fake, logged_in=False)
    book = asyncio.run(client.get_order_book(asset_id=f"{MID}:YES"))
    assert book.asks == [] and book.bids == []

    fake2 = FakeVistapex()
    fake2.book["yes"] = fake2.book["no"] = {"bids": [], "asks": []}       # server fallback book
    book = asyncio.run(make_client(tmp_path, fake2, logged_in=False)
                       .get_order_book(asset_id=f"{MID}:YES"))
    assert book.asks == []


# ------------------------------------------------------------------- orders

def _win(extra=0.0):
    return botmod.Window(asset="btc", timeframe="5m", slug="s", start=0, end=300,
                         up_id=f"{MID}:YES", down_id=f"{MID}:NO", condition_id=None,
                         fee_rate=0.072, min_order_size=5, accepting_orders=True,
                         extra_fee_rate=extra)


def test_buy_sends_signed_market_order_and_parses_fill(tmp_path):
    fake = FakeVistapex()
    client = make_client(tmp_path, fake)
    fake.order_responses = [(200, {"orderId": "o1", "status": "matched",
                                   "sharesFilled": 9.0, "usdSpent": 4.95})]
    plan = botmod.plan_buy([(0.55, 50)], p_win=0.8, budget_usd=5, fee_rate=0.072,
                           min_edge=0.05, max_price=0.9, extra_fee_rate=0.01)
    fill = asyncio.run(vx.VistapexExecutor().buy(client, _win(0.01), f"{MID}:YES", plan, None))

    body = bodies(fake, "/api/trades/polymarket/order")[0]
    assert body["marketId"] == MID and body["outcome"] == "YES" and body["side"] == "BUY"
    assert body["orderType"] == "market" and body["marketTimeInForce"] == "FAK"
    assert body["amountUsd"] <= 5 / 1.01 + 1e-9                         # builder fee fits budget
    assert body["privyAccessToken"]
    order_req = [r for r in fake.calls if r.url.path == "/api/trades/polymarket/order"][0]
    assert order_req.headers["authorization"].startswith("Bearer ")
    # sync happened first, with the Privy token
    sync = [r for r in fake.calls if r.url.path == "/api/users/sync"][0]
    assert sync.url.params["fast"] == "1" and sync.headers["x-privy-access-token"]

    assert fill["shares"] == pytest.approx(9.0 * (1 - 0.072 * (1 - 0.55)))
    assert fill["cost"] == pytest.approx(4.95 * 1.01)


def test_unfilled_buy_returns_none(tmp_path):
    fake = FakeVistapex()
    client = make_client(tmp_path, fake)
    fake.order_responses = [(400, {"message": "Order was not filled on Polymarket.",
                                   "code": "VALIDATION_ERROR"})]
    plan = botmod.plan_buy([(0.55, 50)], p_win=0.8, budget_usd=5, fee_rate=0.072,
                           min_edge=0.05, max_price=0.9)
    assert asyncio.run(vx.VistapexExecutor().buy(client, _win(), f"{MID}:YES", plan, None)) is None


def test_sell_maps_swapped_fields_and_retries_smaller_on_short_balance(tmp_path):
    fake = FakeVistapex()
    client = make_client(tmp_path, fake)
    fake.order_responses = [
        (400, {"message": "Polymarket CLOB error: not enough balance / allowance",
               "code": "VALIDATION_ERROR"}),
        # SELL: VistaPex puts USD received in sharesFilled and shares given in usdSpent
        (200, {"orderId": "o2", "status": "matched", "sharesFilled": 4.85, "usdSpent": 9.7}),
    ]
    pos = botmod.Position(mode="vistapex", slug="s", asset="btc", timeframe="5m", side="Up",
                          asset_id=f"{MID}:YES", condition_id=None, window_start=0,
                          window_end=300, opened_at=0, price_to_beat=1, spot_at_entry=1,
                          p_model=0.5, avg_price=0.5, shares=10.0, cost=5, fee_usd=0,
                          expected_edge=0)
    plan = botmod.SellPlan(shares_sold=10.0, gross_usd=5.0, worst_price=0.5, levels_used=1)
    fill = asyncio.run(vx.VistapexExecutor().sell(client, _win(), pos, plan, None))

    first, second = bodies(fake, "/api/trades/polymarket/order")
    assert first["side"] == "SELL" and first["shares"] == 10.0 and first["closingFullPosition"]
    assert second["shares"] == 9.7 and not second["closingFullPosition"]
    assert fill["shares"] == pytest.approx(9.7)
    assert fill["usd"] == pytest.approx(4.85 - taker_fee_usd(9.7, 0.5, 0.072))


def test_order_resyncs_backend_jwt_once_on_401(tmp_path):
    fake = FakeVistapex()
    client = make_client(tmp_path, fake)
    fake.order_responses = [(401, {"message": "expired", "code": "UNAUTHORIZED"}),
                            (200, {"orderId": "o1", "sharesFilled": 9, "usdSpent": 4.95})]
    data = asyncio.run(client.place_order({"marketId": MID, "outcome": "YES", "side": "BUY",
                                           "orderType": "market", "amountUsd": 4.95}))
    assert data["orderId"] == "o1"
    assert len([r for r in fake.calls if r.url.path == "/api/users/sync"]) == 2


# --------------------------------------------------------------------- feed

def test_feed_scales_binance_onto_chainlink_twap():
    feed = vx.VistapexFeed("wss://x", ["btc/usd"])
    t0 = 1_700_000_000
    for t in range(t0, t0 + 120):
        feed.handle(json.dumps({"channel": "crypto:btcusdt:binance",
                                "data": {"price": 100_000.0, "ts": t * 1000}}))
    assert not feed.is_fresh("btc/usd")                     # no basis yet
    # Chainlink TWAP (USD) is 0.05% below Binance (USDT)
    feed.handle(json.dumps({"channel": "crypto:btcusdt:twap30",
                            "data": {"price": 99_950.0, "ts": (t0 + 119) * 1000}}))
    assert feed.basis["btc/usd"] == pytest.approx(0.9995)
    assert feed.series["btc/usd"].last == pytest.approx(99_950.0)
    # junk basis is ignored
    feed.handle(json.dumps({"channel": "crypto:btcusdt:twap60",
                            "data": {"price": 50_000.0, "ts": (t0 + 119) * 1000}}))
    assert feed.basis["btc/usd"] == pytest.approx(0.9995)
    assert "crypto:btcusdt:twap60" in feed.channels()


def test_basis_not_corrupted_by_stale_price_after_outage():
    """Regression: after a 2h outage the last Binance tick (64,634) was 2h old.
    Comparing the fresh Chainlink average (64,140) against it shifted every price
    down ~0.25% and the bot bet on the wrong side."""
    feed = vx.VistapexFeed("wss://x", ["btc/usd"])
    tick = lambda t, p: feed.handle(json.dumps(
        {"channel": "crypto:btcusdt:binance", "data": {"price": p, "ts": t * 1000}}))
    twap = lambda t, p: feed.handle(json.dumps(
        {"channel": "crypto:btcusdt:twap60", "data": {"price": p, "ts": t * 1000}}))
    t0 = 1_700_000_000
    for t in range(t0, t0 + 120):
        tick(t, 64_634.0)
    twap(t0 + 119, 64_634.0)
    assert feed.basis["btc/usd"] == pytest.approx(1.0)

    feed.basis["btc/usd"] = None                     # what a reconnect does
    t1 = t0 + 7200                                   # back after 2 hours
    for t in range(t1, t1 + 5):
        tick(t, 64_140.0)
    twap(t1 + 4, 64_140.0)                           # only 5s of fresh ticks in the 60s
    assert feed.basis["btc/usd"] is None             # refused: would have been 0.99236
    for t in range(t1 + 5, t1 + 70):
        tick(t, 64_140.0)
    twap(t1 + 69, 64_140.0)
    assert feed.basis["btc/usd"] == pytest.approx(1.0)
    assert feed.series["btc/usd"].last == pytest.approx(64_140.0)


# --------------------------------------------------------- full paper cycle

def test_paper_cycle_on_vistapex_data_uses_official_open_and_settles_invalid(tmp_path):
    fake = FakeVistapex()
    client = make_client(tmp_path, fake, logged_in=False)
    cfg = botmod.Config.load(ROOT / "config.toml")
    cfg.assets, cfg.timeframes = ["btc"], ["5m"]
    cfg.stake_usd = 5.0
    cfg.strategy = "model"                            # these tests cover the model rule
    botmod.HERE = tmp_path
    feed = vx.VistapexFeed("wss://x", ["btc/usd"])
    feed.basis["btc/usd"] = 1.0
    b = botmod.Bot(cfg, client, botmod.PaperExecutor(), feed=feed)

    now = (time.time() // 300) * 300 + 200
    start = int(now // 300) * 300
    raw = feed.series["btc/usd"].raw
    # only 30s of history: not enough to rebuild the open, so the official one must be used
    for t in range(int(now) - 30, int(now) + 1):
        raw.add(t, 100_080)
    fake.market["cryptoOpenPrice"] = 100_000
    sigma = 1e-4
    asyncio.run(b.evaluate("btc", "5m", now, sigma))
    assert len(b.ledger.open) == 1
    pos = b.ledger.open[0]
    assert pos.side == "Up" and pos.price_to_beat == 100_000

    fake.market.update(status="RESOLVED", resolution="INVALID")
    b.windows.clear()
    asyncio.run(b.settle(start + 300 + 30))
    row = b.ledger.settled_rows()[0]
    assert row["outcome"] == "Invalid"
    assert float(row["pnl"]) == pytest.approx(pos.shares * 0.5 - pos.cost)


def test_binance_backup_used_only_while_vistapex_ticks_are_missing():
    """Regression: in Dec 2026 VistaPex stopped relaying spot ticks for a week but
    kept sending TWAPs, so the bot sat idle without any error."""
    feed = vx.VistapexFeed("wss://x", ["btc/usd"])
    raw = feed.series["btc/usd"].raw
    bn = lambda t, p, now: feed.handle_binance(json.dumps(
        {"stream": "btcusdt@miniTicker", "data": {"e": "24hrMiniTicker", "E": t * 1000,
                                                  "s": "BTCUSDT", "c": str(p)}}), now=now)
    t0 = 1_700_000_000
    feed.vx_tick_at["btc/usd"] = t0
    bn(t0 + 1, 111.0, now=t0 + 1)                    # VistaPex fresh: ignored
    assert raw.last is None and not feed.fallback["btc/usd"]
    bn(t0 + 20, 112.0, now=t0 + 20)                  # VistaPex quiet 20s: used
    assert raw.last == 112.0 and feed.fallback["btc/usd"]
    feed.handle(json.dumps({"channel": "crypto:btcusdt:binance",   # VistaPex back
                            "data": {"price": 113.0, "ts": (t0 + 21) * 1000}}))
    assert not feed.fallback["btc/usd"] and raw.last == 113.0
    bn(t0 + 22, 999.0, now=time.time())              # ignored again
    assert raw.last == 113.0
    bn(t0 + 23, 1.0, now=t0 + 23)                    # other symbols / junk don't crash
    feed.handle_binance(json.dumps({"data": {"s": "ETHUSDT", "c": "5", "E": 1}}))
