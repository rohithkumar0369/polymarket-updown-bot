"""Pure math: fair probability for an Up/Down window, fees, and order-book walking.

No network code lives here, so everything in this file is unit-tested.

How the market settles (Polymarket crypto Up/Down, since Aug 2026):
  open  = Chainlink 60s TWAP at the window start   ("price to beat")
  close = Chainlink 60s TWAP at the window end
  Up wins if close >= open, otherwise Down wins.

The model treats price as a random walk with volatility `sigma` (fractional
move per sqrt-second) and asks: given where price is now, how likely is the
closing TWAP to finish at or above the opening TWAP?
"""

from __future__ import annotations

import math
from dataclasses import dataclass


def norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def prob_up(
    *,
    spot: float,
    price_to_beat: float,
    seconds_left: float,
    sigma_per_sqrt_s: float,
    twap_window_s: float = 60.0,
    realized_avg_in_window: float | None = None,
) -> float:
    """Probability that the closing TWAP finishes >= price_to_beat.

    seconds_left >= twap_window_s:
        The averaging window hasn't started. Averaging over the last W seconds
        removes some randomness: variance = sigma^2 * S^2 * (tau - 2W/3).
    seconds_left < twap_window_s:
        Part of the closing average is already known (realized_avg_in_window).
        Only the remaining tau seconds are random:
        mean = ((W - tau) * realized + tau * S) / W
        variance = sigma^2 * S^2 * tau^3 / (3 W^2)
    """
    if spot <= 0 or price_to_beat <= 0:
        raise ValueError("prices must be positive")
    W = twap_window_s
    tau = max(seconds_left, 0.0)

    if tau >= W:
        mean = spot
        var_time = tau - 2.0 * W / 3.0
    else:
        realized = realized_avg_in_window if realized_avg_in_window is not None else spot
        mean = ((W - tau) * realized + tau * spot) / W
        var_time = tau ** 3 / (3.0 * W * W)

    sd = sigma_per_sqrt_s * spot * math.sqrt(max(var_time, 0.0))
    diff = mean - price_to_beat
    if sd <= 1e-12:
        return 1.0 if diff >= 0 else 0.0
    return norm_cdf(diff / sd)


def taker_fee_usd(shares: float, price: float, fee_rate: float) -> float:
    """Polymarket taker fee: shares * feeRate * p * (1 - p)."""
    return shares * fee_rate * price * (1.0 - price)


@dataclass
class FillPlan:
    shares_bought: float = 0.0      # shares matched on the book (before fee)
    shares_net: float = 0.0         # shares you end up holding (buy fees are taken in shares)
    notional: float = 0.0           # USD paid for the shares
    fee_usd: float = 0.0
    worst_price: float = 0.0
    levels_used: int = 0
    extra_fee_usd: float = 0.0      # e.g. a builder fee charged in USD on notional

    @property
    def avg_price(self) -> float:
        return self.notional / self.shares_bought if self.shares_bought else 0.0

    @property
    def total_cost(self) -> float:
        return self.notional + self.extra_fee_usd

    @property
    def cost_per_net_share(self) -> float:
        return self.total_cost / self.shares_net if self.shares_net else float("inf")

    def expected_value(self, p_win: float) -> float:
        """Expected profit in USD if held to resolution."""
        return self.shares_net * p_win - self.total_cost

    def edge(self, p_win: float) -> float:
        """Expected profit per dollar spent."""
        return self.expected_value(p_win) / self.total_cost if self.total_cost else 0.0


def plan_buy(
    asks: list[tuple[float, float]],
    *,
    p_win: float,
    budget_usd: float,
    fee_rate: float,
    min_edge: float,
    max_price: float,
    extra_fee_rate: float = 0.0,
) -> FillPlan:
    """Walk the asks (cheapest first) and buy only levels that are still worth it.

    A level is worth buying if, after the fee, its expected return per dollar
    is at least `min_edge`. Buy fees are collected in shares, so a share bought
    at price p leaves you holding (1 - fee_rate * (1 - p)) shares.
    `extra_fee_rate` is any additional fee charged in USD as a fraction of
    notional (VistaPex's builder fee); the budget covers it too.
    """
    plan = FillPlan()
    remaining = budget_usd
    for price, size in sorted(asks, key=lambda lv: lv[0]):
        if remaining <= 1e-9 or price > max_price or price <= 0 or price >= 1:
            break
        keep = 1.0 - fee_rate * (1.0 - price)          # fraction of each share you keep
        all_in = price * (1.0 + extra_fee_rate)         # USD per share including extra fee
        level_edge = (p_win * keep - all_in) / all_in
        if level_edge < min_edge:
            break                                       # deeper levels are only worse
        shares = min(size, remaining / all_in)
        if shares <= 0:
            break
        plan.shares_bought += shares
        plan.shares_net += shares * keep
        plan.notional += shares * price
        plan.fee_usd += taker_fee_usd(shares, price, fee_rate)
        plan.extra_fee_usd += shares * price * extra_fee_rate
        plan.worst_price = price
        plan.levels_used += 1
        remaining -= shares * all_in
    return plan


def buy_shares_kept(shares_bought: float, price: float, fee_rate: float) -> float:
    """Shares left after the buy fee (taken in shares) on `shares_bought` at `price`."""
    return shares_bought * (1.0 - fee_rate * (1.0 - price))


@dataclass
class SellPlan:
    shares_sold: float = 0.0
    gross_usd: float = 0.0          # bids * size, before the fee
    fee_usd: float = 0.0            # sell fees are taken in USD
    worst_price: float = 0.0        # lowest bid used; becomes the order's min_price
    levels_used: int = 0

    @property
    def net_usd(self) -> float:
        return self.gross_usd - self.fee_usd

    @property
    def avg_price(self) -> float:
        return self.gross_usd / self.shares_sold if self.shares_sold else 0.0


def plan_sell(
    bids: list[tuple[float, float]],
    *,
    shares: float,
    p_win: float,
    fee_rate: float,
    min_edge: float,
    force: bool = False,
    extra_fee_rate: float = 0.0,
) -> SellPlan:
    """Walk the bids (highest first) and sell only levels that beat holding.

    Holding one share to resolution is worth `p_win` on average. Selling it at
    bid p nets p - fee_rate * p * (1 - p) - extra_fee_rate * p. A level is sold
    when that is at least p_win * (1 + min_edge). `force=True` (stop-loss) sells
    into every bid regardless of value.
    """
    plan = SellPlan()
    remaining = shares
    for price, size in sorted(bids, key=lambda lv: lv[0], reverse=True):
        if remaining <= 1e-9 or price <= 0 or price >= 1:
            break
        net_per_share = price - fee_rate * price * (1.0 - price) - extra_fee_rate * price
        if not force and net_per_share < p_win * (1.0 + min_edge):
            break                                       # lower bids are only worse
        qty = min(size, remaining)
        if qty <= 0:
            break
        plan.shares_sold += qty
        plan.gross_usd += qty * price
        plan.fee_usd += taker_fee_usd(qty, price, fee_rate) + qty * price * extra_fee_rate
        plan.worst_price = price
        plan.levels_used += 1
        remaining -= qty
    return plan


def realized_vol_horizon(prices: list[float], sample_seconds: float, steps: int) -> float:
    """Volatility per sqrt-second from log returns over `steps` samples (overlapping).

    Over a few seconds, prices bounce between buyers and sellers without really
    going anywhere; that noise inflates volatility measured from 5s returns.
    Returns over 30-60s reflect the moves that decide a 5-minute window, and
    overlapping them keeps the estimate from getting noisy."""
    if steps <= 1:
        return realized_vol(prices, sample_seconds)
    rets = [
        math.log(prices[i + steps] / prices[i])
        for i in range(len(prices) - steps)
        if prices[i] > 0 and prices[i + steps] > 0
    ]
    if len(rets) < 10 or len(prices) - 1 < 3 * steps:
        return 0.0
    # Assume no drift instead of subtracting the sample's average move: with only
    # a few independent 2-minute stretches, the average soaks up real movement and
    # under-states volatility (~20% low with 8 minutes of history).
    var = sum(r * r for r in rets) / len(rets)
    return math.sqrt(var / (steps * sample_seconds))


def realized_vol(prices: list[float], sample_seconds: float) -> float:
    """Std-dev of log returns from evenly spaced samples, scaled to per-sqrt-second."""
    rets = [
        math.log(b / a)
        for a, b in zip(prices, prices[1:])
        if a > 0 and b > 0
    ]
    if len(rets) < 10:
        return 0.0
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / (len(rets) - 1)
    return math.sqrt(var) / math.sqrt(sample_seconds)
