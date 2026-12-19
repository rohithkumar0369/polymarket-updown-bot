import math

import dashboard as db


def _t(ts, side, outcome, price, pnl, asset="btc"):
    return {"opened_at": str(ts), "settled_at": str(ts + 300), "asset": asset, "side": side,
            "outcome": outcome, "avg_price": str(price), "p_model": "0.5", "cost": "5", "pnl": str(pnl)}


def test_stats_win_rate_breakeven_drawdown_and_tstat():
    rows = [_t(1, "Up", "Up", 0.4, 7.5), _t(2, "Up", "Down", 0.5, -5), _t(3, "Down", "Down", 0.6, 3.33)]
    s = db.stats(rows)
    assert s["n"] == 3 and math.isclose(s["won"], 2 / 3)
    assert math.isclose(s["breakeven"], 0.5)
    assert s["pnl"] == 5.83 and s["max_dd"] == 5.0
    assert s["t"] is not None and s["t"] > 0
    assert db.stats([]) == {"n": 0, "pnl": 0}


def test_summarize_segments_open_positions_and_curve():
    now = 2_000_000_000
    rows = [_t(now - 10 * 86400, "Up", "Up", 0.5, 5), _t(now - 3600, "Up", "Down", 0.5, -5, "sol")]
    s = db.summarize(rows, now, server_since=now - 7200, open_positions=1)
    seg = {x["name"]: x for x in s["segments"]}
    assert seg["All trades"]["n"] == 2 and seg["Last 24 hours"]["n"] == 1 and seg["On the server"]["n"] == 1
    assert s["open"] == 1 and [c[1] for c in s["curve"]] == [5.0, 0.0]
    assert {a["name"] for a in s["assets"]} == {"BTC", "SOL"}


def test_by_market_lists_configured_markets_and_counts_only_current_settings():
    now = 2_000_000_000
    after = db.STRATEGY_TS + 60
    rows = [_t(db.STRATEGY_TS - 60, "Up", "Up", 0.5, 5),             # before the change: excluded
            _t(after, "Up", "Up", 0.5, 5), _t(after, "Down", "Up", 0.5, -5, "eth")]
    rows[2]["timeframe"] = "15m"
    s = db.summarize(rows, now, markets=[("btc", "5m"), ("sol", "5m"), ("eth", "15m")])
    m = {x["name"]: x["n"] for x in s["markets"]}
    assert m == {"BTC 5m": 1, "SOL 5m": 0, "ETH 15m": 1}
    assert [x["name"] for x in s["markets"]][-1] == "ETH 15m"            # 5m markets first
    assert s["recent"][0]["asset"] in ("BTC 5m", "ETH 15m")


def _status(hist="25m", extra=""):
    return f"12:00:00 INFO    status | BTC 1.00 ({hist} clean history{extra}) | SOL 2.00 ({hist} clean history) | open 0 | x"


def test_health_states(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DATA", tmp_path)
    (tmp_path / "signals.csv").write_text("x")
    import time
    now = time.time()
    active = {"state": "active"}
    assert db.health(active, [_status()], now)["level"] == "good"
    assert db.health(active, [_status("5m")], now)["label"] == "Warming up"
    capital = "x INFO    status | capital $100.00 -> $283.22 (+183.2%) | stop at $75.00"
    waiting = "x INFO    status | waiting for prices | open 0 | 1236 trades"
    assert db.health(active, [waiting, capital], now)["label"] == "Warming up"  # 2nd line ignored
    assert db.health(active, [_status("25m", ", STALE: feed down")], now)["label"] == "Price feed down"
    assert db.health({"state": "failed"}, [_status()], now)["level"] == "critical"
    assert db.health(active, [_status(), "x WARNING STOPPED: total loss"], now)["level"] == "critical"
    assert db.health(active, [_status()], now + 600)["level"] == "good"      # normal pause
    assert db.health(active, [_status()], now + 900)["label"] == "Quiet"
    backup = ["x WARNING BTC: no spot prices from VistaPex for 10s+; using Binance directly", _status()]
    assert db.health(active, backup, now)["feed"] == "Binance backup"
    back = backup + ["x INFO BTC: VistaPex spot prices are back; stopped using Binance directly"]
    assert db.health(active, back, now)["feed"] == "VistaPex"


def test_mm_summary_capital_and_stop():
    w = lambda pnl: {"pnl": str(pnl), "fills": "3", "volume_usd": "10", "up_shares": "4",
                     "down_shares": "2", "paired": "2"}
    m = db.mm_summary([w(-30), w(10), w(-35)], capital=100, loss_limit=50)
    assert m["windows"] == 3 and m["pnl"] == -55 and m["equity"] == 45
    assert m["stop_at"] == 50 and m["stopped"] and m["max_dd"] == 55
    assert db.mm_summary([], 100, 50)["stopped"] is False
