from types import SimpleNamespace as NS

import mm


def lv(*pairs):
    return [NS(price=p, size=s) for p, s in pairs]


def bid(price=0.50, size=10, queue=100):
    return mm.Quote("bid", price, size, live_from=0, queue_ahead=queue)


def test_bid_fills_when_a_seller_crosses_to_our_price():
    q = bid()
    assert mm.fill_quote(q, lv((0.49, 50)), lv((0.50, 20)), 0.50, 100) == 10


def test_bid_fills_when_level_vanishes_with_trades_at_or_below_us():
    q = bid()
    assert mm.fill_quote(q, lv((0.48, 50)), lv((0.49, 20)), 0.49, 100, new_trade=True) == 10


def test_stale_last_trade_does_not_fill_a_quote_inside_the_spread():
    q = bid(price=0.51, queue=0)                     # book 0.50 / 0.54, we improved to 0.51
    assert mm.fill_quote(q, lv((0.50, 50)), lv((0.54, 20)), 0.50, None, new_trade=False) == 0
    assert mm.fill_quote(q, lv((0.50, 50)), lv((0.54, 20)), 0.50, None, new_trade=True) == 10


def test_bid_not_filled_when_level_was_just_cancelled():
    q = bid()
    assert mm.fill_quote(q, lv((0.49, 50)), lv((0.52, 20)), 0.52, 100) == 0


def test_queue_ahead_is_consumed_before_we_fill():
    q = bid(queue=100)
    books = dict(asks=lv((0.51, 30)))
    assert mm.fill_quote(q, lv((0.50, 40)), books["asks"], 0.50, 100) == 0   # 60 traded ahead
    assert q.queue_ahead == 40
    # 45 more trade: 40 clears the queue ahead, the next 5 fill us
    assert abs(mm.fill_quote(q, lv((0.50, 0)), books["asks"], 0.50, 45) - 5) < 1e-9
    assert q.queue_ahead == 0


def test_shrinking_level_without_trades_there_is_cancels():
    q = bid(queue=100)
    assert mm.fill_quote(q, lv((0.50, 20)), lv((0.51, 30)), 0.51, 100) == 0
    assert q.queue_ahead == 100


def test_ask_mirrors_bid():
    q = mm.Quote("ask", 0.55, 10, live_from=0, queue_ahead=50)
    assert mm.fill_quote(q, lv((0.55, 5)), lv((0.56, 30)), 0.55, 50) == 10      # buyer crossed
    q = mm.Quote("ask", 0.55, 10, live_from=0, queue_ahead=50)
    assert mm.fill_quote(q, lv((0.54, 5)), lv((0.57, 30)), 0.56, 50, True) == 10  # traded through up
    q = mm.Quote("ask", 0.55, 10, live_from=0, queue_ahead=50)
    assert mm.fill_quote(q, lv((0.54, 5)), lv((0.57, 30)), 0.54, 50, True) == 0  # just cancelled


def test_quote_is_live_only_after_latency_and_until_cancel_lands():
    q = mm.Quote("bid", 0.5, 10, live_from=10.0, live_until=20.0)
    assert not q.live(9.9) and q.live(10.0) and q.live(19.9) and not q.live(20.0)


def test_pair_locks_the_spread_whatever_wins():
    w = mm.WindowState("btc", "s", 0, "id", 0.07, 0.0)
    w.up_sh, w.down_sh, w.cost = 10, 10, 10 * 0.49 + 10 * (1 - 0.52)   # bid .49, ask .52
    assert abs(mm.pnl_if(w, "Up") - 0.30) < 1e-9
    assert abs(mm.pnl_if(w, "Down") - 0.30) < 1e-9
    w.down_sh, w.cost = 0, 4.9                                         # only the bid filled
    assert abs(mm.pnl_if(w, "Down") + 4.9) < 1e-9


def test_loss_if_tracks_worst_case_per_outcome():
    w = mm.WindowState("btc", "s", 0, "id", 0.07, 0.0)
    w.up_sh, w.down_sh, w.cost = 86.19, 276.86, 135.68
    assert abs(w.loss_if("Up") - 49.49) < 1e-9      # the smoke-test window that should have been capped
    assert w.loss_if("Down") < 0


def test_config_ignores_unknown_keys():
    c = mm.MMConfig.from_dict({"quote_usd": 2, "nonsense": 1})
    assert c.quote_usd == 2 and c.latency_s == 1.0


def test_own_config_file_capital_and_loss_limit(tmp_path):
    p = tmp_path / "mm.toml"
    p.write_text('assets = ["eth"]\n[vistapex]\napi_base_url = "https://x/"\n'
                 '[mm]\nstarting_capital_usd = 200.0\nmax_drawdown_pct = 0.25\ndata_dir = "data/x"\n')
    cfg = mm.load_config(p)
    m = mm.MMConfig.from_dict(cfg.mm)
    assert cfg.assets == ["eth"] and cfg.vistapex["api_base_url"] == "https://x/"
    assert m.loss_limit == 50.0 and m.data_dir == "data/x"
    assert mm.MMConfig.from_dict({"max_loss_usd": 20}).loss_limit == 20     # tighter cap wins


def test_repo_config_files_load():
    from pathlib import Path
    import bot
    root = Path(__file__).parent.parent
    bot.Config.load(root / "config.toml")
    m = mm.MMConfig.from_dict(mm.load_config(root / "config-mm.toml").mm)
    assert m.starting_capital_usd > 0 and m.data_dir != "data/paper"


def test_cash_in_use_counts_only_unsettled_windows(tmp_path):
    from types import SimpleNamespace
    m = mm.PaperMarketMaker(SimpleNamespace(assets=["btc"]), mm.MMConfig(starting_capital_usd=100),
                            None, None, tmp_path)
    a = mm.WindowState("btc", "a", 0, "u", 0, 0, cost=60.0)
    b = mm.WindowState("btc", "b", 300, "u", 0, 0, cost=30.0)
    b.settled = True
    m.windows = {"a": a, "b": b}
    m.total = -10
    assert m.cash_in_use() == 60.0 and m.equity == 90.0
