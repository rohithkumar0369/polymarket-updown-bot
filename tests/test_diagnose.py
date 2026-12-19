import math
import random
from types import SimpleNamespace as NS

import diagnose
from model import prob_up
from price_feed import LagTracker


def test_implied_spot_inverts_the_model():
    kw = dict(ptb=100.0, left=200.0, sigma=1e-4, window_s=30.0)
    p = prob_up(spot=100.03, price_to_beat=100.0, seconds_left=200.0,
                sigma_per_sqrt_s=1e-4, twap_window_s=30.0)
    assert abs(diagnose.implied_spot(p, spot=100.0, **kw) - 100.03) < 1e-6
    wide = dict(kw, sigma=1e-3)                  # 2% is only ~1.5 sd here
    assert diagnose.implied_spot(0.99, spot=100.0, **wide) is None


def test_book_mid_ignores_wide_or_empty_books():
    lv = lambda *ps: [NS(price=p, size=10) for p in ps]
    assert diagnose.book_mid(NS(bids=lv(0.50), asks=lv(0.52)))[0] == 0.51
    assert diagnose.book_mid(NS(bids=lv(0.30), asks=lv(0.60)))[0] is None
    assert diagnose.book_mid(NS(bids=[], asks=lv(0.52)))[0] is None


def test_lag_tracker_median_of_recent_ticks():
    lt = LagTracker()
    lt.record("btc/usd", 99.0, now=100.0)       # 1.0s late, too old to count below
    lt.record("btc/usd", 119.8, now=120.0)
    lt.record("btc/usd", 119.6, now=120.0)
    assert abs(lt.recent("btc/usd", 10, now=121.0) - 0.3) < 1e-9
    assert lt.recent("sol/usd", 10, now=121.0) is None


def _rows(lead_s: int, offset_bp: float = 0.0, n: int = 600):
    """Our price is a random walk; the market's implied price is our price lead_s seconds later."""
    rnd = random.Random(1)
    px = [100.0]
    for _ in range(n + 40):
        px.append(px[-1] * math.exp(rnd.gauss(0, 2e-4)))
    rows = []
    for t in range(n):
        imp = px[t + lead_s] * (1 + offset_bp / 1e4)
        ptb = px[t] * (0.999 if (t // 60) % 2 else 1.001)    # leading side alternates
        rows.append({"time": t, "asset": "btc", "spot": px[t], "implied_spot": imp,
                     "price_to_beat": ptb, "timeframe": "5m", "seconds_left": 200,
                     "offset_bp": (imp / px[t] - 1) * 1e4, "p_model": 0.5, "market_up": 0.5,
                     "tick_lag_ms": 150, "since_last_tick_s": 0.3, "book_age_s": 1.0})
    return rows


def test_lead_lag_finds_how_far_ahead_the_market_is():
    ll = diagnose.lead_lag(_rows(lead_s=5))
    assert min(ll, key=ll.get) == 5
    ll0 = diagnose.lead_lag(_rows(lead_s=0))
    assert min(ll0, key=ll0.get) == 0


def test_report_verdicts():
    text = "\n".join(diagnose.report(_rows(lead_s=5)))
    assert "~5s ahead" in text
    clean = "\n".join(diagnose.report(_rows(lead_s=0)))
    assert "on time and matches" in clean
    biased = "\n".join(diagnose.report(_rows(lead_s=0, offset_bp=3.0)))
    assert "scale/basis error" in biased


def test_implied_sigma_inverts_the_model():
    for spot in (100.05, 99.95):
        p = prob_up(spot=spot, price_to_beat=100.0, seconds_left=200.0,
                    sigma_per_sqrt_s=8e-5, twap_window_s=30.0)
        s = diagnose.implied_sigma(p, spot=spot, ptb=100.0, left=200.0, window_s=30.0)
        assert abs(s / 8e-5 - 1) < 1e-4
    assert diagnose.implied_sigma(0.5, spot=100.0, ptb=100.0, left=200.0, window_s=30.0) is None


def test_report_flags_model_volatility_above_the_market():
    rows = _rows(lead_s=0)
    for r in rows:
        r.update(sigma=1e-4, market_sigma=0.8e-4)
    text = "\n".join(diagnose.report(rows))
    assert "market / model = 0.80x" in text
    assert "1.25x the market's" in text and "overrates" in text
    assert "price feed is fine" in text
