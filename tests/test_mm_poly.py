import math

import mm_poly as mp


def _w():
    return mp.Window("btc", "15m", "btc-updown-15m-0", 0, 900, "U", "D", fee_rate=0.05, rebate_rate=0.2)


def test_up_view_merges_the_down_book_mirror():
    w = _w()
    w.up.snapshot([{"price": "0.55", "size": "10"}], [{"price": "0.60", "size": "10"}])
    w.down.snapshot([{"price": "0.42", "size": "5"}], [{"price": "0.44", "size": "7"}])
    assert mp.up_view(w.up, w.down) == (0.56, 0.58)            # Down ask .44 = Up bid .56
    assert mp.queue_at(w.up, w.down, "bid", 0.56) == 7
    w.up.change("BUY", 0.55, 0)
    assert 0.55 not in w.up.bids


def test_trade_mapping_to_up_side():
    assert mp.trade_on_up(True, "SELL", 0.55) == ("sell", 0.55)
    assert mp.trade_on_up(False, "BUY", 0.44) == ("sell", 0.56)    # buying Down hits Up bids
    assert mp.trade_on_up(False, "SELL", 0.40) == ("buy", 0.60)


def test_fill_waits_for_queue_then_fills_and_trade_through_fills():
    q = mp.Quote("bid", 0.50, 10, live_from=0, queue_ahead=20)
    assert mp.fill_from_trade(q, "sell", 0.50, 15, 1) == 0          # 5 still ahead
    assert mp.fill_from_trade(q, "sell", 0.50, 8, 1) == 3           # 3 past the queue
    assert mp.fill_from_trade(q, "buy", 0.50, 50, 1) == 0           # wrong direction
    assert mp.fill_from_trade(q, "sell", 0.49, 50, 1) == 7          # traded through us
    late = mp.Quote("ask", 0.60, 10, live_from=5, queue_ahead=0)
    assert mp.fill_from_trade(late, "buy", 0.61, 50, 4) == 0         # not live yet (latency)


def test_quote_prices_skew_post_only_and_one_tick_improvement():
    m = mp.MM2Config(half_spread=0.02, skew=0.03)
    assert mp.quote_prices(0.50, 0, 0.45, 0.55, m) == (0.46, 0.54)   # capped at 1 tick inside
    assert mp.quote_prices(0.50, 0, 0.40, 0.60, m) == (0.41, 0.59)
    bid, ask = mp.quote_prices(0.50, 0, 0.47, 0.53, m)
    assert (bid, ask) == (0.48, 0.52)                                 # fair +-2c
    lb, la = mp.quote_prices(0.50, 1.0, 0.40, 0.60, m)               # long Up: both lower
    assert lb <= 0.41 and la <= 0.59
    assert mp.quote_prices(0.50, 1.0, 0.47, 0.53, m) == (0.45, 0.52)
    b, a = mp.quote_prices(0.70, 0, 0.40, 0.45, m)                    # fair above the ask: no crossing
    assert b == 0.41 and a >= 0.44


def test_window_pnl_and_toxic_pause(tmp_path):
    mk = mp.PolyMarketMaker(["btc"], mp.MM2Config(toxic_fills=2), tmp_path)
    w = _w()
    for t in (1, 2):
        q = mp.Quote("bid", 0.40, 10, live_from=0, queue_ahead=0)
        mp.fill_from_trade(q, "sell", 0.39, 10, t)
        mk.record_fill(w, q, 10, t)
    assert w.paused["bid"] > 2 and w.up_sh == 20 and math.isclose(w.cost, 8.0)
    assert math.isclose(w.pnl_if("Up"), 12.0) and math.isclose(w.pnl_if("Down"), -8.0)
    assert w.rebate > 0


def _quoting_maker(tmp_path, up_bid, up_ask, monkeypatch):
    import time
    mk = mp.PolyMarketMaker(["btc"], mp.MM2Config(start_after_s=0, stop_before_s=0), tmp_path)
    now = time.time()
    w = mp.Window("btc", "15m", "s", int(now) - 100, int(now) + 800, "U", "D", 0.05, 0.2)
    w.up.snapshot([{"price": str(up_bid), "size": "50"}], [{"price": str(up_ask), "size": "50"}])
    monkeypatch.setattr(mk, "fair", lambda w_, n, shift_bp=0.0: (up_bid + up_ask) / 2)
    monkeypatch.setattr(mk, "moving", lambda a, n: False)
    monkeypatch.setattr(mp.switches, "is_on", lambda name: True)
    mk.requote(w, now)
    return {q.side: q.price for q in w.quotes}


def test_buys_only_the_favoured_side(tmp_path, monkeypatch):
    q = _quoting_maker(tmp_path, 0.70, 0.72, monkeypatch)        # Up is favoured
    assert set(q) == {"bid"} and 0.60 <= q["bid"] <= 0.90         # buys Up, never Down at ~0.28
    q = _quoting_maker(tmp_path, 0.28, 0.30, monkeypatch)        # Down is favoured
    assert set(q) == {"ask"} and 0.60 <= 1 - q["ask"] <= 0.90     # buys Down at ~0.70
    assert _quoting_maker(tmp_path, 0.49, 0.51, monkeypatch) == {}   # coin flip: no quotes
    assert _quoting_maker(tmp_path, 0.95, 0.97, monkeypatch) == {}   # too dear either way


def test_recover_rebuilds_unsettled_windows_from_fills(tmp_path):
    (tmp_path / "windows.csv").write_text("slug,pnl,fills,volume_usd\nbtc-updown-5m-100,1.0,1,5\n")
    (tmp_path / "fills.csv").write_text(
        "time,slug,side,up_price,paid_per_share,shares,usd,fair_up,seconds_left\n"
        "1,btc-updown-5m-100,bid,0.7,0.7,7,4.9,,100\n"            # already settled: ignored
        "2,eth-updown-15m-900,bid,0.7,0.7,10,7.0,,100\n"
        "3,eth-updown-15m-900,ask,0.2,0.8,5,4.0,,90\n")
    mk = mp.PolyMarketMaker(["btc", "eth"], mp.MM2Config(), tmp_path)
    assert set(mk.windows) == {"eth-updown-15m-900"}
    w = mk.windows["eth-updown-15m-900"]
    assert w.recovered and w.up_sh == 10 and w.down_sh == 5 and math.isclose(w.cost, 11.0)
    assert w.end == 1800 and math.isclose(w.pnl_if("Up"), -1.0) and math.isclose(mk.total, 1.0)


def test_window_spend_cap_stops_quoting(tmp_path, monkeypatch):
    import time
    mk = mp.PolyMarketMaker(["btc"], mp.MM2Config(start_after_s=0, stop_before_s=0, max_window_usd=15),
                            tmp_path)
    now = time.time()
    w = mp.Window("btc", "15m", "s", int(now) - 100, int(now) + 800, "U", "D", 0.05, 0.2)
    w.up.snapshot([{"price": "0.70", "size": "50"}], [{"price": "0.72", "size": "50"}])
    monkeypatch.setattr(mk, "fair", lambda w_, n, shift_bp=0.0: 0.71)
    monkeypatch.setattr(mk, "moving", lambda a, n: False)
    monkeypatch.setattr(mp.switches, "is_on", lambda name: True)
    w.cost, w.up_sh, w.down_sh = 9.0, 8.0, 6.0          # paired, so the loss cap alone would allow more
    mk.requote(w, now)
    assert w.quotes                                       # $9 spent: still quoting
    w.quotes, w.cost = [], 12.0
    mk.requote(w, now)
    assert not w.quotes                                   # $12 + $5 would pass the $15 cap


def test_window_cap_counts_quotes_still_fillable(tmp_path, monkeypatch):
    import time
    mk = mp.PolyMarketMaker(["btc"], mp.MM2Config(start_after_s=0, stop_before_s=0, max_window_usd=15),
                            tmp_path)
    now = time.time()
    w = mp.Window("btc", "15m", "s", int(now) - 100, int(now) + 800, "U", "D", 0.05, 0.2)
    w.up.snapshot([{"price": "0.70", "size": "50"}], [{"price": "0.72", "size": "50"}])
    monkeypatch.setattr(mk, "fair", lambda w_, n, shift_bp=0.0: 0.71)
    monkeypatch.setattr(mk, "moving", lambda a, n: False)
    monkeypatch.setattr(mp.switches, "is_on", lambda name: True)
    w.cost, w.up_sh, w.down_sh = 10.0, 8.0, 7.0
    # an old $5 quote whose cancel is still in flight: it can still fill
    old = mp.Quote("bid", 0.66, 7.57, live_from=now - 5, queue_ahead=0, live_until=now + 0.3)
    w.quotes = [old]
    mk.requote(w, now)
    assert w.quotes == [old]                              # $10 + $5 resting: no room for another
    mk.requote(w, now + 0.4)                              # cancel has landed
    new = [q for q in w.quotes if q is not old]
    assert len(new) == 1
    spend = sum(q.remaining * (q.price if q.side == "bid" else 1 - q.price) for q in new)
    assert w.cost + spend <= 15.01


def test_tape_records_open_windows(tmp_path, monkeypatch):
    import time
    monkeypatch.setattr(mp, "__file__", str(tmp_path / "mm_poly.py"))
    mk = mp.PolyMarketMaker(["btc"], mp.MM2Config(), tmp_path / "run")
    now = time.time()
    w = mp.Window("btc", "5m", "btc-updown-5m-1", int(now) - 100, int(now) + 200, "U", "D", 0.05, 0.2)
    w.up.snapshot([{"price": "0.70", "size": "50"}], [{"price": "0.72", "size": "50"}])
    done = mp.Window("btc", "5m", "btc-updown-5m-0", int(now) - 400, int(now) - 100, "U", "D", 0.05, 0.2)
    done.up.snapshot([{"price": "0.98", "size": "50"}], [{"price": "0.99", "size": "50"}])
    mk.windows = {w.slug: w, done.slug: done}
    mk.tape(now)
    mk.tape(now + 5)
    lines = (tmp_path / "data" / "tape" / "prices.csv").read_text().strip().splitlines()
    assert lines[0] == "time,slug,seconds_left,up_bid,up_ask,spot"
    assert len(lines) == 3 and all("btc-updown-5m-1," in x and ",0.7,0.72," in x for x in lines[1:])


def test_margin_widens_with_sensitivity():
    m = mp.MM2Config(half_spread=0.02, skew=0.0)
    assert mp.quote_prices(0.75, 0, 0.70, 0.79, m) == mp.quote_prices(0.75, 0, 0.70, 0.79, m, 0.01, 0.005)
    bid, ask = mp.quote_prices(0.75, 0, 0.70, 0.79, m, 0.06, 0.03)
    assert abs(bid - 0.69) < 1e-9 and abs(ask - 0.78) < 1e-9      # 6c below fair, 3c above


def test_requote_uses_fair_shift_for_margin(tmp_path, monkeypatch):
    import time
    mk = mp.PolyMarketMaker(["btc"], mp.MM2Config(start_after_s=0, stop_before_s=0, risk_move_bp=3.0,
                                                  min_buy_price=0.5), tmp_path)
    now = time.time()
    w = mp.Window("btc", "15m", "s", int(now) - 100, int(now) + 800, "U", "D", 0.05, 0.2)
    w.up.snapshot([{"price": "0.74", "size": "50"}], [{"price": "0.76", "size": "50"}])
    # a 3bp drop in spot would cut fair value from 0.75 to 0.68
    monkeypatch.setattr(mk, "fair", lambda w_, n, shift_bp=0.0: 0.75 + 0.07 * shift_bp / 3.0)
    monkeypatch.setattr(mk, "moving", lambda a, n: False)
    monkeypatch.setattr(mp.switches, "is_on", lambda name: True)
    mk.requote(w, now)
    bids = [q.price for q in w.quotes if q.side == "bid"]
    assert bids and abs(bids[0] - 0.68) < 1e-9                   # not fair - 2c = 0.73


def test_paused_market_gets_no_quotes(tmp_path, monkeypatch):
    import time
    mk = mp.PolyMarketMaker(["sol", "btc"], mp.MM2Config(start_after_s=0, stop_before_s=0, risk_move_bp=0,
                                                         paused_markets=["sol-15m"]), tmp_path)
    now = time.time()
    monkeypatch.setattr(mk, "fair", lambda w_, n, shift_bp=0.0: 0.75)
    monkeypatch.setattr(mk, "moving", lambda a, n: False)
    monkeypatch.setattr(mp.switches, "is_on", lambda name: True)
    made = {}
    for asset, tf in (("sol", "15m"), ("sol", "5m"), ("btc", "15m")):
        w = mp.Window(asset, tf, "s", int(now) - 100, int(now) + 200, "U", "D", 0.05, 0.2)
        w.up.snapshot([{"price": "0.72", "size": "50"}], [{"price": "0.78", "size": "50"}])
        mk.requote(w, now)
        made[(asset, tf)] = len(w.quotes)
    assert made[("sol", "15m")] == 0
    assert made[("sol", "5m")] > 0 and made[("btc", "15m")] > 0
