import alerts


def _snap(state="active", label="Running", feed="VistaPex", restarts=0, mm_stopped=False):
    return {"service": {"state": state, "restarts": restarts},
            "health": {"label": label, "reason": "x", "feed": feed},
            "capital": 100.0, "segments": [{"n": 2, "pnl": 3.0, "t": 0.5}], "markets": [],
            "mm": {"service": {"state": "active", "restarts": 0}, "stopped": mm_stopped,
                   "equity": 49.0, "capital": 100.0, "stop_at": 50.0, "windows": 9, "pnl": -51.0}}


def test_each_problem_is_reported_once_and_again_when_it_clears(monkeypatch):
    monkeypatch.setattr(alerts, "daily_limit", lambda: 100.0)
    st, now = {}, 1_800_000_000
    assert alerts.check(_snap(), [], st, now) == []
    down = alerts.check(_snap(state="failed"), [], st, now)
    assert len(down) == 1 and "not running" in down[0]
    assert alerts.check(_snap(state="failed"), [], st, now) == []          # no repeats
    assert "running again" in alerts.check(_snap(), [], st, now)[0]
    assert "restarted" in alerts.check(_snap(restarts=1), [], st, now)[0]
    assert "Binance" in alerts.check(_snap(restarts=1, feed="Binance backup"), [], st, now)[0]
    mm = alerts.check(_snap(restarts=1, feed="Binance backup", mm_stopped=True), [], st, now)
    assert len(mm) == 1 and "Market maker hit its loss limit" in mm[0]


def test_feed_down_waits_five_minutes_and_daily_limit_once_per_day(monkeypatch):
    monkeypatch.setattr(alerts, "daily_limit", lambda: 100.0)
    st, now = {}, 1_800_000_000
    alerts.check(_snap(), [], st, now)
    assert alerts.check(_snap(label="Price feed down"), [], st, now) == []
    assert "no fresh prices" in alerts.check(_snap(label="Price feed down"), [], st, now + 301)[0]
    losing = [{"outcome": "Up", "settled_at": str(now), "opened_at": str(now), "pnl": "-101"}]
    msgs = alerts.check(_snap(), losing, st, now + 400)
    assert any("daily loss limit" in m for m in msgs)
    assert not any("daily loss limit" in m for m in alerts.check(_snap(), losing, st, now + 460))


def test_daily_summary_mentions_both_bots():
    text = alerts.daily_summary(_snap(), [], "2026-12-18")
    assert "Normal bot: 0 trades" in text and "Market maker" in text and "Capital $103.00" in text


def test_status_text_covers_both_bots(monkeypatch):
    monkeypatch.setattr(alerts, "daily_limit", lambda: 100.0)
    snap = _snap()
    snap["health"]["level"] = "good"
    snap["service"]["started"] = 1_800_000_000 - 7200
    snap["segments"].append({"name": "Favourite rule (Dec 18 on)", "n": 4, "pnl": 2.5, "t": 0.3,
                             "won": 0.75, "breakeven": 0.92})
    text = alerts.status_text(snap, [], 1_800_000_000)
    assert "Normal bot [ON]: Running" in text and "up 2.0 h" in text and "Favourite rule: 4" in text
    assert "Market maker [ON]: Running" in text and "Capital $49.00" in text


def test_commands_only_answer_the_configured_chat(monkeypatch):
    sent = []
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    monkeypatch.setattr(alerts, "send", lambda text: sent.append(text) or True)
    monkeypatch.setattr(alerts, "save_state", lambda st: None)
    monkeypatch.setattr(alerts.db, "snapshot", lambda: _snap())
    monkeypatch.setattr(alerts.db, "read_trades", lambda: [])
    monkeypatch.setattr(alerts, "daily_limit", lambda: 100.0)
    updates = {"ok": True, "result": [
        {"update_id": 7, "message": {"chat": {"id": 999}, "text": "/status"}},   # stranger
        {"update_id": 8, "message": {"chat": {"id": 42}, "text": "/status@rk_vista_bot"}}]}
    monkeypatch.setattr(alerts, "_api", lambda *a, **k: updates)
    st = {}
    alerts.handle_commands(st, 0)
    assert len(sent) == 1 and "Normal bot" in sent[0] and st["update_offset"] == 9


def test_help_lists_every_command(monkeypatch):
    sent = []
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    monkeypatch.setattr(alerts, "send", lambda t: sent.append(t) or True)
    monkeypatch.setattr(alerts, "save_state", lambda st: None)
    upd = {"ok": True, "result": [{"update_id": 1, "message": {"chat": {"id": 42}, "text": "/help"}},
                                  {"update_id": 2, "message": {"chat": {"id": 42}, "text": "hello"}}]}
    monkeypatch.setattr(alerts, "_api", lambda *a, **k: upd)
    alerts.handle_commands({}, 0)
    for cmd in ["/status", "/summary", "/bot_on", "/bot_off", "/mm_on", "/mm_off", "/help"]:
        assert cmd in sent[0]
    assert sent[1].startswith("Unknown command")


def test_daily_loss_alert_without_cap(monkeypatch):
    monkeypatch.setattr(alerts, "daily_limit", lambda: 0.0)
    monkeypatch.setattr(alerts, "daily_alert", lambda: 100.0)
    st, now = {}, 1_800_000_000
    alerts.check(_snap(), [], st, now)
    losing = [{"outcome": "Up", "settled_at": str(now), "opened_at": str(now), "pnl": "-120"}]
    msgs = alerts.check(_snap(), losing, st, now + 60)
    assert len(msgs) == 1 and "keeps trading" in msgs[0] and "No new trades" not in msgs[0]
    assert alerts.check(_snap(), losing, st, now + 120) == []                 # once per day
