"""Live Chainlink prices from Polymarket's public Real-Time Data Socket (RTDS).

This is the same Chainlink source the markets settle on. The settlement itself
uses Chainlink's 60-second TWAP; that TWAP stream needs API credentials, so in
paper mode we rebuild the TWAP ourselves from the public spot ticks. It tracks
the official number closely but not perfectly — treat it as an estimate.
"""

from __future__ import annotations

import asyncio
import bisect
import collections
import json
import logging
import math
import statistics
import time

import websockets

from model import realized_vol, realized_vol_horizon

log = logging.getLogger("feed")

RTDS_URL = "wss://ws-live-data.polymarket.com"
TOPIC = "crypto_prices_chainlink"


class PriceSeries:
    """Price ticks for one symbol, treated as a step function over time."""

    def __init__(self, max_age_s: float = 3 * 3600):
        self.ts: list[float] = []      # seconds
        self.px: list[float] = []
        self.max_age_s = max_age_s

    def add(self, t: float, price: float) -> None:
        if price <= 0 or not math.isfinite(price):
            return
        if self.ts and t < self.ts[-1]:
            i = bisect.bisect(self.ts, t)          # late/backfilled tick
            self.ts.insert(i, t)
            self.px.insert(i, price)
        elif self.ts and t == self.ts[-1]:
            self.px[-1] = price
        else:
            self.ts.append(t)
            self.px.append(price)
        cutoff = self.ts[-1] - self.max_age_s
        if self.ts[0] < cutoff:
            k = bisect.bisect_left(self.ts, cutoff)
            del self.ts[:k], self.px[:k]

    @property
    def last_time(self) -> float | None:
        return self.ts[-1] if self.ts else None

    @property
    def last(self) -> float | None:
        return self.px[-1] if self.px else None

    def value_at(self, t: float) -> float | None:
        i = bisect.bisect_right(self.ts, t) - 1
        return self.px[i] if i >= 0 else None

    def covers(self, start: float) -> bool:
        return bool(self.ts) and self.ts[0] <= start

    def twap(self, start: float, end: float) -> float | None:
        """Time-weighted average over [start, end]. None if data doesn't reach back far enough."""
        if end <= start or not self.covers(start):
            return None
        i = bisect.bisect_right(self.ts, start) - 1
        total, t, value = 0.0, start, self.px[i]
        for j in range(i + 1, len(self.ts)):
            if self.ts[j] >= end:
                break
            total += value * (self.ts[j] - t)
            t, value = self.ts[j], self.px[j]
        total += value * (end - t)
        return total / (end - start)

    def sigma(self, lookback_s: float, sample_s: float = 5.0, horizon_s: float | None = None) -> float:
        """Realized volatility per sqrt-second over the lookback, from returns over
        `horizon_s` seconds (default: one sample step)."""
        if not self.ts:
            return 0.0
        end = self.ts[-1]
        start = max(end - lookback_s, self.ts[0])
        n = int((end - start) // sample_s)
        samples = [self.value_at(start + k * sample_s) for k in range(n + 1)]
        samples = [s for s in samples if s]
        if horizon_s and horizon_s > sample_s:
            return realized_vol_horizon(samples, sample_s, round(horizon_s / sample_s))
        return realized_vol(samples, sample_s)

    def history_seconds(self) -> float:
        return self.ts[-1] - self.ts[0] if len(self.ts) > 1 else 0.0

    def max_gap(self, start: float, end: float) -> float:
        """Longest stretch in [start, end] with no tick (inf if data doesn't reach start).
        A gap means the feed was down, so prices in it are stale, not real."""
        if not self.covers(start) or end <= start:
            return float("inf")
        i = bisect.bisect_right(self.ts, start)
        prev, gap = start, 0.0
        while i < len(self.ts) and self.ts[i] <= end:
            gap = max(gap, self.ts[i] - prev)
            prev = self.ts[i]
            i += 1
        return max(gap, end - prev)

    def clean_since(self, max_gap_s: float) -> float | None:
        """Start of the latest stretch of data with no gap longer than max_gap_s."""
        if not self.ts:
            return None
        for i in range(len(self.ts) - 1, 0, -1):
            if self.ts[i] - self.ts[i - 1] > max_gap_s:
                return self.ts[i]
        return self.ts[0]


class LagTracker:
    """How late ticks arrive: our clock minus the timestamp the exchange put on them."""

    def __init__(self, keep: int = 2000):
        self.samples: dict[str, collections.deque] = collections.defaultdict(
            lambda: collections.deque(maxlen=keep))

    def record(self, symbol: str, tick_ts: float, now: float | None = None) -> None:
        now = time.time() if now is None else now
        self.samples[symbol].append((now, now - tick_ts))

    def recent(self, symbol: str, seconds: float = 10.0, now: float | None = None) -> float | None:
        """Median lag (seconds) of ticks received in the last `seconds`."""
        now = time.time() if now is None else now
        lags = [lag for t, lag in self.samples.get(symbol, ()) if now - t <= seconds]
        return statistics.median(lags) if lags else None


class ChainlinkFeed:
    """Streams btc/usd, sol/usd (etc.) and keeps a PriceSeries per symbol."""

    def __init__(self, symbols: list[str], stale_after_s: float = 15.0):
        self.series = {s: PriceSeries() for s in symbols}
        self.stale_after_s = stale_after_s
        self._last_msg = 0.0
        self.lag = LagTracker()

    def is_fresh(self, symbol: str) -> bool:
        s = self.series[symbol]
        return s.last_time is not None and time.time() - s.last_time < self.stale_after_s

    def _ingest(self, symbol: str, ts_ms: float, value: float) -> None:
        symbol = symbol.lower()
        if symbol in self.series:
            self.series[symbol].add(ts_ms / 1000.0, float(value))

    def _handle(self, raw: str) -> None:
        if not raw or raw[0] != "{":
            return                                   # "PONG" and other keep-alives
        msg = json.loads(raw)
        if msg.get("topic") != TOPIC:
            return
        p = msg.get("payload") or {}
        sym = p.get("symbol")
        if not sym:
            return
        if "value" in p:
            ts_ms = p.get("timestamp") or msg.get("timestamp")
            self._ingest(sym, ts_ms, p["value"])
            if ts_ms:
                self.lag.record(sym.lower(), float(ts_ms) / 1000.0)
        for point in p.get("data") or []:             # history snapshot, if the server sends one
            if "value" in point and "timestamp" in point:
                self._ingest(sym, point["timestamp"], point["value"])
        self._last_msg = time.time()

    async def run(self) -> None:
        sub = {"action": "subscribe",
               "subscriptions": [{"topic": TOPIC, "type": "*", "filters": ""}]}
        backoff = 1.0
        while True:
            try:
                async with websockets.connect(RTDS_URL, ping_interval=None, max_size=2**22) as ws:
                    await ws.send(json.dumps(sub))
                    log.info("price feed connected")
                    backoff = 1.0
                    self._last_msg = time.time()
                    pinger = asyncio.create_task(self._ping(ws))
                    try:
                        while True:
                            raw = await asyncio.wait_for(ws.recv(), timeout=self.stale_after_s)
                            try:
                                self._handle(raw)
                            except (ValueError, TypeError, KeyError) as e:
                                log.debug("skipping message: %s", e)
                            if time.time() - self._last_msg > self.stale_after_s:
                                raise TimeoutError("feed stalled")
                    finally:
                        pinger.cancel()
            except asyncio.CancelledError:
                raise
            except Exception as e:                      # reconnect on anything
                log.warning("price feed dropped (%s); reconnecting in %.0fs", e, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 30.0)

    @staticmethod
    async def _ping(ws) -> None:
        while True:
            await asyncio.sleep(5)
            await ws.send("PING")
