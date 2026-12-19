"""VistaPex backend as the bot's market data and order route.

VistaPex places every order on Polymarket from its own servers, so the bot only
needs to reach the VistaPex API. Four pieces:

  PrivySession      your VistaPex login: a Privy refresh token copied from the
                    browser once, refreshed automatically, plus the backend JWT.
  VistapexClient    market lookup, order books and orders, shaped like the
                    Polymarket SDK calls the bot already makes.
  VistapexFeed      live prices from the VistaPex WebSocket (Binance spot ticks,
                    scaled onto Polymarket's Chainlink TWAP).
  VistapexExecutor  buys and sells through POST /api/trades/polymarket/order.

Asset ids handed to the bot are "<marketId>:YES" (Up) and "<marketId>:NO" (Down).
"""

from __future__ import annotations

import asyncio
import base64
import getpass
import json
import logging
import math
import os
import time
from decimal import ROUND_DOWN, Decimal
from pathlib import Path
from types import SimpleNamespace as NS

import httpx
import websockets

from model import buy_shares_kept, taker_fee_usd
from price_feed import LagTracker, PriceSeries

log = logging.getLogger("vistapex")

PRIVY_AUTH_URL = "https://auth.privy.io"
ACCESS_REFRESH_MARGIN_S = 300          # refresh the Privy token when < 5 min left
BACKEND_JWT_MARGIN_S = 24 * 3600       # re-sync the backend JWT when < 1 day left


class VistapexError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(f"{status} {code}: {message}")
        self.status, self.code, self.message = status, code, message


class SessionExpired(Exception):
    pass


def jwt_claims(token: str) -> dict:
    """Read a JWT's claims without verifying it (we only need exp / aud / sub)."""
    try:
        payload = token.split(".")[1]
        payload += "=" * (-len(payload) % 4)
        return json.loads(base64.urlsafe_b64decode(payload))
    except Exception:
        return {}


def _floor2(x: float) -> float:
    return float(Decimal(str(x)).quantize(Decimal("0.01"), rounding=ROUND_DOWN))


# ------------------------------------------------------------------- session

class PrivySession:
    """Holds the Privy tokens and the VistaPex backend JWT in a 0600 file.

    Privy rotates the refresh token on every refresh, so the new one is written
    to disk before it is used. Only one refresh runs at a time.
    """

    def __init__(self, path: Path, *, app_origin: str = "", privy_auth_url: str = PRIVY_AUTH_URL,
                 http: httpx.AsyncClient | None = None):
        self.path = path
        self.app_origin = app_origin.rstrip("/")
        self.privy_auth_url = privy_auth_url.rstrip("/")
        self.http = http or httpx.AsyncClient(timeout=15)
        self.data: dict = {}
        self._lock = asyncio.Lock()
        if path.exists():
            self.data = json.loads(path.read_text())

    # ---- storage

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(self.data, f, indent=2)
        os.replace(tmp, self.path)
        os.chmod(self.path, 0o600)

    @property
    def app_id(self) -> str:
        aud = jwt_claims(self.data.get("access_token", "")).get("aud")
        return self.data.get("app_id") or (aud[0] if isinstance(aud, list) else aud) or ""

    @property
    def privy_did(self) -> str:
        return jwt_claims(self.data.get("access_token", "")).get("sub", "")

    @staticmethod
    def _secs_left(token: str | None) -> float:
        exp = jwt_claims(token or "").get("exp")
        return float(exp) - time.time() if exp else -1.0

    # ---- Privy access token

    async def privy_access_token(self) -> str:
        async with self._lock:
            if self._secs_left(self.data.get("access_token")) < ACCESS_REFRESH_MARGIN_S:
                await self._refresh_privy()
            return self.data["access_token"]

    @property
    def identity_token(self) -> str | None:
        tok = self.data.get("identity_token")
        return tok if tok and self._secs_left(tok) > 30 else None

    async def _refresh_privy(self) -> None:
        rt = self.data.get("refresh_token")
        if not rt:
            raise SessionExpired("No Privy refresh token saved. Run: python bot.py --vistapex-login")
        headers = {"privy-app-id": self.app_id, "Content-Type": "application/json"}
        if self.app_origin:
            headers["Origin"] = self.app_origin
        if self.data.get("access_token"):
            headers["Authorization"] = f"Bearer {self.data['access_token']}"
        try:
            r = await self.http.post(f"{self.privy_auth_url}/api/v1/sessions",
                                     json={"refresh_token": rt}, headers=headers)
        except httpx.HTTPError as e:
            raise SessionExpired(f"Could not reach Privy to refresh the session: {e}") from e
        if r.status_code != 200:
            raise SessionExpired(
                f"Privy refused the session refresh ({r.status_code}: {r.text[:200]}). "
                "Log in to VistaPex in the browser and run: python bot.py --vistapex-login")
        body = r.json()
        token, new_rt = body.get("token"), body.get("refresh_token")
        if not token:
            raise SessionExpired(f"Unexpected Privy refresh response: {list(body)}")
        self.data["access_token"] = token
        if new_rt:
            self.data["refresh_token"] = new_rt      # rotated: the old one is now dead
        if body.get("identity_token"):
            self.data["identity_token"] = body["identity_token"]
        self.save()
        log.info("Privy session refreshed (valid %.0f min)", self._secs_left(token) / 60)

    # ---- VistaPex backend JWT

    async def backend_jwt(self, api: "VistapexAPI", *, force: bool = False) -> str:
        if not force and self._secs_left(self.data.get("backend_jwt")) > BACKEND_JWT_MARGIN_S:
            return self.data["backend_jwt"]
        access = await self.privy_access_token()
        body = {"walletAddress": self.data["wallet_address"]} if self.data.get("wallet_address") else {}
        data = await api.request("POST", "/api/users/sync", params={"fast": "1"}, json=body,
                                 headers={"x-privy-access-token": access})
        self.data["backend_jwt"] = data["token"]
        user = data.get("user") or {}
        self.data["user_id"] = user.get("id", self.data.get("user_id"))
        self.save()
        return data["token"]


# ------------------------------------------------------------------- HTTP API

class VistapexAPI:
    """Thin JSON client: unwraps {success, data} and raises VistapexError."""

    def __init__(self, base_url: str, http: httpx.AsyncClient | None = None):
        self.base_url = base_url.rstrip("/")
        self.http = http or httpx.AsyncClient(timeout=15)

    async def request(self, method: str, path: str, *, params=None, json=None, headers=None):
        try:
            r = await self.http.request(method, self.base_url + path, params=params,
                                        json=json, headers=headers)
        except httpx.HTTPError as e:
            raise VistapexError(0, "NETWORK", str(e)) from e
        try:
            body = r.json()
        except ValueError:
            raise VistapexError(r.status_code, "BAD_RESPONSE", r.text[:200])
        if r.status_code >= 400 or body.get("success") is False:
            err = body.get("error") or {}
            raise VistapexError(r.status_code, str(err.get("code") or "ERROR"),
                                str(err.get("message") or r.text[:200]))
        return body.get("data")

    async def close(self) -> None:
        await self.http.aclose()


# ------------------------------------------------------------- client adapter

class VistapexClient:
    """The subset of the Polymarket SDK the bot uses, served by VistaPex.

    `session` is only needed for orders (live mode). Paper mode works without
    logging in: market data and order books are public.
    """

    BOOK_REUSE_S = 0.5           # Up and Down come from one book payload

    def __init__(self, api: VistapexAPI, session: PrivySession | None = None,
                 max_book_age_s: float = 5.0):
        self.api = api
        self.session = session
        self.max_book_age_s = max_book_age_s
        self._fees: dict[str, tuple[float, float, float]] = {}
        self._books: dict[str, tuple[float, dict]] = {}

    # ---- markets

    async def get_market(self, slug: str):
        m = await self.api.request("GET", f"/api/markets/{slug}")
        mid = m["id"]
        rate, exponent, builder = await self._fee(mid)
        if exponent not in (None, 1, 1.0):
            log.warning("%s: fee exponent %s; the bot's fee math assumes 1", slug, exponent)
        resolution = str(m.get("resolution") or "").upper()
        winner = {"YES": "Up", "NO": "Down", "INVALID": "Invalid"}.get(resolution)
        ptb = m.get("cryptoOpenPrice")

        def outcome(label: str, leg: str):
            price = None if winner is None else (1.0 if winner == label else 0.0)
            return NS(label=label, token_id=f"{mid}:{leg}", position_id=None, price=price)

        return NS(
            version=None,
            condition_id=m.get("polymarketConditionId"),
            outcomes=NS(yes=outcome("Up", "YES"), no=outcome("Down", "NO")),
            # VistaPex market buys have a $1 floor and no share minimum; the order
            # book's own min_order_size (0.1 on these markets) still applies.
            trading=NS(fees_enabled=rate > 0, fee_schedule=NS(rate=rate),
                       minimum_order_size=0, minimum_order_usd=1.0, extra_fee_rate=builder),
            state=NS(accepting_orders=bool(m.get("acceptingOrders", True))
                     and str(m.get("status", "ACTIVE")).upper() == "ACTIVE",
                     closed=winner is not None),
            winner=winner,
            price_to_beat=float(ptb) if ptb not in (None, "") else None,
            market_id=mid,
        )

    async def _fee(self, market_id: str) -> tuple[float, float | None, float]:
        if market_id not in self._fees:
            d = await self.api.request("GET", f"/api/markets/{market_id}/polymarket-fee")
            det = d.get("feeDetails") or {}
            rate = float(det.get("feeRate") or 0) if d.get("feesEnabled") else 0.0
            builder = float(d.get("vistapexBuilderFeeBps") or 0) / 10_000
            self._fees[market_id] = (rate, det.get("exponent"), builder)
        return self._fees[market_id]

    # ---- order books

    async def get_order_book(self, asset_id: str):
        market_id, leg = asset_id.rsplit(":", 1)
        now = time.time()
        hit = self._books.get(market_id)
        if hit and now - hit[0] < self.BOOK_REUSE_S:
            payload = hit[1]
        else:
            payload = await self.api.request("GET", f"/api/trades/orderbook/{market_id}")
            self._books[market_id] = (now, payload)
        side = payload.get(leg.lower()) or {}
        ts = float(payload.get("timestamp") or 0)
        stale = ts and now - ts > self.max_book_age_s
        if stale:
            log.debug("book %s is %.0fs old; ignoring", market_id, now - ts)

        def levels(rows):
            out = []
            for r in rows or []:
                p, s = float(r["price"]), float(r["size"])
                if 0 < p < 1 and s > 0:
                    out.append(NS(price=p, size=s))
            return out

        asks = [] if stale else sorted(levels(side.get("asks")), key=lambda l: l.price)
        bids = [] if stale else sorted(levels(side.get("bids")), key=lambda l: l.price)
        ltp = payload.get("last_trade_price")
        ltp = float(ltp) if ltp not in (None, "") else None
        if ltp is not None and leg.upper() == "NO":
            ltp = round(1 - ltp, 6)          # the payload's last trade is quoted for YES
        return NS(asks=asks, bids=bids, min_order_size=float(payload.get("min_order_size") or 5),
                  timestamp=ts or None, last_trade_price=ltp, hash=payload.get("hash"))

    # ---- authenticated calls

    async def auth_headers(self) -> dict:
        if self.session is None:
            raise SessionExpired("Not logged in to VistaPex. Run: python bot.py --vistapex-login")
        jwt = await self.session.backend_jwt(self.api)
        return {"Authorization": f"Bearer {jwt}"}

    async def place_order(self, body: dict) -> dict:
        """POST an order with fresh Privy signing tokens; re-syncs the JWT once on 401."""
        for attempt in (0, 1):
            headers = await self.auth_headers()
            payload = dict(body, privyAccessToken=await self.session.privy_access_token())
            if self.session.identity_token:
                payload["privyIdentityToken"] = self.session.identity_token
            try:
                return await self.api.request("POST", "/api/trades/polymarket/order",
                                              json=payload, headers=headers)
            except VistapexError as e:
                if e.status == 401 and attempt == 0:
                    await self.session.backend_jwt(self.api, force=True)
                    continue
                raise
        raise AssertionError("unreachable")

    async def balance(self) -> dict:
        return await self.api.request("GET", "/api/trades/polymarket/balance",
                                      headers=await self.auth_headers())

    async def close(self) -> None:
        await self.api.close()
        if self.session is not None:
            await self.session.http.aclose()


# ------------------------------------------------------------------- executor

def _not_filled(e: VistapexError) -> bool:
    return e.status == 400 and "not filled" in e.message.lower()


def _short_balance(e: VistapexError) -> bool:
    msg = e.message.lower()
    return "balance" in msg or "allowance" in msg


class VistapexExecutor:
    """Real orders through VistaPex. Market orders are FAK: whatever fills at the
    current book, the rest is cancelled. VistaPex market orders take no price cap,
    so the bot checks the fill price afterwards and logs any slippage."""
    mode = "vistapex"

    async def buy(self, client: VistapexClient, win, side_id: str, plan, cfg):
        market_id, leg = side_id.rsplit(":", 1)
        amount = _floor2(plan.notional)
        if amount <= 0:
            return None
        log.info("  -> VistaPex BUY %s $%.2f market FAK | market %s | no price cap on this route",
                 leg, amount, market_id)
        try:
            d = await client.place_order({
                "marketId": market_id, "outcome": leg, "side": "BUY",
                "orderType": "market", "amountUsd": amount, "marketTimeInForce": "FAK"})
        except VistapexError as e:
            if _not_filled(e):
                log.info("  <- VistaPex: BUY not filled: %s", e.message)
            else:
                log.warning("  <- VistaPex rejected BUY %s $%.2f: %s", leg, amount, e)
            return None
        log.debug("  VistaPex order response: %s", d)
        # BUY: sharesFilled = matched shares (before the buy fee), usdSpent = USD paid
        matched, usd = float(d.get("sharesFilled") or 0), float(d.get("usdSpent") or 0)
        log.info("  <- VistaPex order %s status=%s | matched %.4f sh for $%.2f%s | %d tx hash(es)",
                 d.get("orderId"), d.get("status"), matched, usd,
                 f" (avg {usd / matched:.4f})" if matched else "",
                 len(d.get("transactionHashes") or []))
        if matched <= 0:
            log.warning("  buy %s returned status %s with no fill reported; check the app",
                        d.get("orderId"), d.get("status"))
            return None
        avg = usd / matched
        if avg > plan.worst_price + 0.02:
            log.warning("  buy filled at avg %.3f, worse than the planned worst level %.3f",
                        avg, plan.worst_price)
        shares = buy_shares_kept(matched, avg, win.fee_rate)
        cost = usd * (1 + win.extra_fee_rate)        # builder fee on top (estimate)
        return {"order_id": d.get("orderId") or "", "shares": shares, "cost": cost,
                "matched": matched, "usd": usd}

    async def sell(self, client: VistapexClient, win, pos, plan, cfg):
        qty = _floor2(min(plan.shares_sold, pos.shares))
        for attempt in range(2):
            if qty <= 0:
                return None
            closes_all = qty >= pos.shares - 0.01
            market_id, leg = pos.asset_id.rsplit(":", 1)
            log.info("  -> VistaPex SELL %s %.2f sh market FAK%s | market %s",
                     leg, qty, " (closing full position)" if closes_all else "", market_id)
            try:
                d = await client.place_order({
                    "marketId": market_id, "outcome": leg, "side": "SELL",
                    "orderType": "market", "shares": qty, "closingFullPosition": closes_all,
                    "marketTimeInForce": "FAK"})
                break
            except VistapexError as e:
                if attempt == 0 and _short_balance(e):
                    qty = _floor2(qty * 0.97)       # our share estimate was a bit high
                    log.info("  <- VistaPex: not enough balance for %.2f sh; retrying with %.2f",
                             qty / 0.97, qty)
                    continue
                if _not_filled(e):
                    log.info("  <- VistaPex: SELL not filled: %s", e.message)
                else:
                    log.warning("  <- VistaPex rejected SELL %s %.2f sh: %s", leg, qty, e)
                return None
        log.debug("  VistaPex order response: %s", d)
        # SELL: VistaPex reports takingAmount as sharesFilled (= USD received)
        # and makingAmount as usdSpent (= shares given).
        sold, gross = float(d.get("usdSpent") or 0), float(d.get("sharesFilled") or 0)
        log.info("  <- VistaPex order %s status=%s | sold %.4f sh for $%.2f%s | %d tx hash(es)",
                 d.get("orderId"), d.get("status"), sold, gross,
                 f" (avg {gross / sold:.4f})" if sold else "",
                 len(d.get("transactionHashes") or []))
        if sold <= 0:
            return None
        avg = gross / sold
        fee = taker_fee_usd(sold, avg, win.fee_rate) + gross * win.extra_fee_rate
        return {"order_id": d.get("orderId") or "", "shares": sold, "usd": gross - fee,
                "gross": gross, "fee": fee}

    async def held_shares(self, client, win, asset_id: str):
        return None              # tracked from fills; sells retry smaller if short

    async def redeem(self, client, pos):
        return None              # Polymarket redeems winning shares automatically


# ----------------------------------------------------------------------- feed

class AdjustedSeries:
    """Binance spot ticks scaled by the Chainlink/Binance basis, read like PriceSeries."""

    def __init__(self, feed: "VistapexFeed", sym: str):
        self.raw = PriceSeries()
        self._feed, self._sym = feed, sym

    @property
    def _b(self) -> float:
        return self._feed.basis.get(self._sym) or 1.0

    @property
    def last(self):
        return None if self.raw.last is None else self.raw.last * self._b

    @property
    def last_time(self):
        return self.raw.last_time

    def value_at(self, t):
        v = self.raw.value_at(t)
        return None if v is None else v * self._b

    def twap(self, start, end):
        v = self.raw.twap(start, end)
        return None if v is None else v * self._b

    def covers(self, start):
        return self.raw.covers(start)

    def sigma(self, lookback_s, sample_s=5.0, horizon_s=None):
        return self.raw.sigma(lookback_s, sample_s, horizon_s)

    def history_seconds(self):
        return self.raw.history_seconds()

    def max_gap(self, start, end):
        return self.raw.max_gap(start, end)

    def clean_since(self, max_gap_s):
        return self.raw.clean_since(max_gap_s)


class VistapexFeed:
    """Prices from the VistaPex WebSocket.

    Settlement uses Chainlink's TWAP. VistaPex relays that TWAP
    (crypto:{pair}usdt:twap30 / twap60) and Binance spot trades
    (crypto:{pair}usdt:binance). Binance quotes USDT, not USD, so the feed
    measures basis = Chainlink TWAP / Binance TWAP over the same seconds and
    scales every Binance tick by it.

    If VistaPex stops sending spot ticks (it did for a week in December while
    still sending the TWAPs, so the connection looked healthy), ticks from
    Binance's own public stream are used instead until VistaPex resumes.
    """

    MAX_BASIS_DEVIATION = 0.02
    FALLBACK_AFTER_S = 10.0
    BINANCE_WS = "wss://stream.binance.com:9443/stream?streams="

    def __init__(self, ws_url: str, symbols: list[str], stale_after_s: float = 15.0):
        self.ws_url = ws_url
        self.series = {s: AdjustedSeries(self, s) for s in symbols}
        self.basis: dict[str, float | None] = {s: None for s in symbols}
        self.stale_after_s = stale_after_s
        self.lag = LagTracker()
        self.vx_tick_at: dict[str, float] = {}           # local time of last VistaPex spot tick
        self.fallback: dict[str, bool] = {s: False for s in symbols}

    def is_fresh(self, symbol: str) -> bool:
        s = self.series[symbol]
        return (self.basis[symbol] is not None and s.last_time is not None
                and time.time() - s.last_time < self.stale_after_s)

    def channels(self) -> list[str]:
        out = []
        for s in self.series:
            pair = s.split("/")[0]
            out += [f"crypto:{pair}usdt:binance", f"crypto:{pair}usdt:twap30",
                    f"crypto:{pair}usdt:twap60"]
        return out

    def handle(self, raw: str) -> None:
        msg = json.loads(raw)
        ch, data = msg.get("channel"), msg.get("data")
        if not ch or not isinstance(data, dict):
            return
        parts = ch.split(":")
        if len(parts) != 3 or parts[0] != "crypto" or not parts[1].endswith("usdt"):
            return
        sym = parts[1][:-4] + "/usd"
        if sym not in self.series:
            return
        price, ts = float(data.get("price") or 0), float(data.get("ts") or 0) / 1000.0
        if price <= 0 or not math.isfinite(price) or ts <= 0:
            return
        if parts[2] == "binance":
            self.vx_tick_at[sym] = time.time()
            if self.fallback[sym]:
                self.fallback[sym] = False
                log.info("%s: VistaPex spot prices are back; stopped using Binance directly",
                         sym.split("/")[0].upper())
            self.series[sym].raw.add(ts, price)
            self.lag.record(sym, ts)
        elif parts[2].startswith("twap"):
            self._update_basis(sym, int(parts[2][4:]), ts, price)

    BASIS_MAX_GAP_S = 10.0

    def _update_basis(self, sym: str, window_s: int, ts: float, twap_value: float) -> None:
        raw = self.series[sym].raw
        # Only compare averages over the same seconds of real ticks. After an
        # outage the last Binance price is stale, and comparing against it once
        # shifted every price by ~0.25%.
        if raw.max_gap(ts - window_s, ts) > self.BASIS_MAX_GAP_S:
            return
        raw_twap = raw.twap(ts - window_s, ts)
        if not raw_twap:
            return
        b = twap_value / raw_twap
        if abs(b - 1) > self.MAX_BASIS_DEVIATION:
            log.debug("ignoring odd basis %.5f for %s", b, sym)
            return
        old = self.basis[sym]
        self.basis[sym] = b if old is None else old + 0.2 * (b - old)

    def handle_binance(self, raw: str, now: float | None = None) -> None:
        """A tick from Binance's own stream; used only while VistaPex ticks are missing."""
        msg = json.loads(raw)
        data = msg.get("data", msg)
        if not isinstance(data, dict) or not str(data.get("s", "")).upper().endswith("USDT"):
            return
        sym = data["s"][:-4].lower() + "/usd"
        if sym not in self.series:
            return
        price, ts = float(data.get("c") or 0), float(data.get("E") or 0) / 1000.0
        if price <= 0 or not math.isfinite(price) or ts <= 0:
            return
        now = time.time() if now is None else now
        if now - self.vx_tick_at.get(sym, 0.0) < self.FALLBACK_AFTER_S:
            return                                       # VistaPex is fine; ignore
        if not self.fallback[sym]:
            self.fallback[sym] = True
            log.warning("%s: no spot prices from VistaPex for %.0fs+; using Binance directly",
                        sym.split("/")[0].upper(), self.FALLBACK_AFTER_S)
        self.series[sym].raw.add(ts, price)
        self.lag.record(sym, ts)

    async def run(self) -> None:
        start = time.time()                              # give VistaPex time to connect first
        for s in self.series:
            self.vx_tick_at.setdefault(s, start)
        await asyncio.gather(self._run_vistapex(), self._run_binance())

    async def _run_binance(self) -> None:
        streams = "/".join(f"{s.split('/')[0]}usdt@miniTicker" for s in self.series)
        backoff = 1.0
        while True:
            try:
                async with websockets.connect(self.BINANCE_WS + streams, ping_interval=20) as ws:
                    backoff = 1.0
                    while True:
                        raw = await asyncio.wait_for(ws.recv(), timeout=30)
                        try:
                            self.handle_binance(raw)
                        except (ValueError, TypeError, KeyError) as e:
                            log.debug("skipping Binance message: %s", e)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                log.warning("Binance backup feed dropped (%s); reconnecting in %.0fs", e, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60.0)

    async def _run_vistapex(self) -> None:
        backoff = 1.0
        while True:
            try:
                async with websockets.connect(self.ws_url, ping_interval=20, max_size=2**22) as ws:
                    for ch in self.channels():
                        await ws.send(json.dumps({"type": "SUBSCRIBE", "channel": ch}))
                    # re-measure the scale from fresh ticks; no trading until then
                    for s in self.basis:
                        self.basis[s] = None
                    log.info("VistaPex price feed connected (re-measuring price scale)")
                    backoff = 1.0
                    while True:
                        raw = await asyncio.wait_for(ws.recv(), timeout=self.stale_after_s * 2)
                        try:
                            self.handle(raw)
                        except (ValueError, TypeError, KeyError) as e:
                            log.debug("skipping message: %s", e)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                log.warning("VistaPex feed dropped (%s); reconnecting in %.0fs", e, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 30.0)


# ---------------------------------------------------------------------- login

def _clean(value: str) -> str:
    v = value.strip()
    if len(v) >= 2 and v[0] == v[-1] == '"':      # localStorage values are JSON strings
        v = v[1:-1]
    return v


async def interactive_login(session: PrivySession, api: VistapexAPI) -> None:
    print("Log in to VistaPex in your browser, open DevTools > Application > Local Storage,")
    print("select the VistaPex site and copy these values. Input is hidden.\n")
    rt = _clean(getpass.getpass("privy:refresh_token: "))
    at = _clean(getpass.getpass("privy:token: "))
    idt = _clean(getpass.getpass("privy:id_token (optional, Enter to skip): "))
    if not rt or not at:
        raise SystemExit("Both privy:refresh_token and privy:token are required.")
    session.data = {"refresh_token": rt, "access_token": at}
    if idt:
        session.data["identity_token"] = idt
    session.save()
    await session.backend_jwt(api, force=True)
    client = VistapexClient(api, session)
    print(f"\nLogged in as {session.privy_did or 'unknown'} (user {session.data.get('user_id')}).")
    try:
        bal = await client.balance()
        print(f"Trading cash: ${float(bal.get('cashUsd') or bal.get('usd') or 0):.2f}")
    except VistapexError as e:
        print(f"Could not read balance: {e}")
    print(f"Session saved to {session.path} (readable only by you).")
