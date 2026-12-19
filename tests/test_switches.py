import json

import alerts
import switches


def test_switches_default_on_and_persist(tmp_path, monkeypatch):
    monkeypatch.setattr(switches, "PATH", tmp_path / "switches.json")
    monkeypatch.setattr(switches, "_cache", {"mtime": None, "data": {}})
    assert switches.is_on("bot") and switches.is_on("mm")          # no file = ON
    switches.set_on("mm", False)
    assert not switches.is_on("mm") and switches.is_on("bot")
    assert json.loads((tmp_path / "switches.json").read_text()) == {"mm": False}
    switches.set_on("mm", True)
    assert switches.is_on("mm")


def test_bot_refuses_new_trades_when_switched_off(tmp_path, monkeypatch):
    import bot
    monkeypatch.setattr(switches, "PATH", tmp_path / "switches.json")
    monkeypatch.setattr(switches, "_cache", {"mtime": None, "data": {}})
    switches.set_on("bot", False)
    ok, why = bot.Bot.can_open(object.__new__(bot.Bot))
    assert not ok and why == "switched off"


def test_telegram_switch_commands(tmp_path, monkeypatch):
    monkeypatch.setattr(switches, "PATH", tmp_path / "switches.json")
    monkeypatch.setattr(switches, "_cache", {"mtime": None, "data": {}})
    sent = []
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    monkeypatch.setattr(alerts, "send", lambda t: sent.append(t) or True)
    monkeypatch.setattr(alerts, "save_state", lambda st: None)
    upd = {"ok": True, "result": [{"update_id": 1, "message": {"chat": {"id": 42}, "text": "/mm_off"}}]}
    monkeypatch.setattr(alerts, "_api", lambda *a, **k: upd)
    alerts.handle_commands({}, 0)
    assert not switches.is_on("mm") and "switched OFF" in sent[0]
    upd["result"][0]["message"]["text"] = "/mm_on"
    alerts.handle_commands({}, 0)
    assert switches.is_on("mm") and "switched ON" in sent[1]
