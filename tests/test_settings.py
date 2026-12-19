from types import SimpleNamespace

import pytest

import alerts
import settings


@pytest.fixture(autouse=True)
def tmp_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA", tmp_path)
    monkeypatch.setattr(settings, "PATH", tmp_path / "settings.json")
    monkeypatch.setattr(settings, "HISTORY", tmp_path / "history.csv")
    monkeypatch.setattr(settings, "_cache", {"mtime": None, "data": {}})
    return tmp_path


def test_parse_validates_and_understands_percent():
    assert settings.parse("min_edge", "10%") == pytest.approx(0.10)
    assert settings.parse("min_edge", "0.1") == pytest.approx(0.10)
    assert settings.parse("min_edge", "12") == pytest.approx(0.12)          # bare 12 = 12%
    assert settings.parse("daily_loss", "$150") == 150
    assert settings.parse("max_open", "6") == 6
    for name, bad in [("daily_loss", "-1"), ("max_open", "2.5"), ("stake", "abc"), ("nope", "1")]:
        with pytest.raises(ValueError):
            settings.parse(name, bad)


def test_apply_changes_live_config_and_reset_restores_file_value(tmp_settings):
    cfg = SimpleNamespace(daily_loss_limit=100.0, min_edge=0.08, stake_usd=5.0, max_open_positions=6,
                          max_entry_price=0.9, min_entry_price=0.3, max_drawdown_pct=0.25)
    base = settings.base_of("bot", cfg)
    assert settings.apply("bot", cfg, base) == []
    settings.set_value("daily_loss", 150.0)
    assert settings.apply("bot", cfg, base) == ["daily_loss $100.00 -> $150.00"]
    assert cfg.daily_loss_limit == 150.0
    settings.reset("all")
    assert "(config file)" in settings.apply("bot", cfg, base)[0] and cfg.daily_loss_limit == 100.0
    assert (tmp_settings / "history.csv").read_text().count("\n") == 3   # header + set + reset


def test_market_maker_settings_apply_to_mmconfig():
    import mm
    m = mm.MMConfig(starting_capital_usd=500, max_drawdown_pct=0.5)
    base = settings.base_of("mm", m)
    settings.set_value("mm_drawdown", 0.8)
    settings.apply("mm", m, base)
    assert m.loss_limit == 400


def test_telegram_config_set_reset(monkeypatch):
    monkeypatch.setattr(alerts, "_file_values",
                        lambda bot: {"daily_loss_limit": 100.0, "min_edge": 0.08} if bot == "bot"
                        else {"quote_usd": 5.0})
    assert "daily_loss = $100.00" in alerts.config_text()
    assert "$100.00 -> $150.00" in alerts.set_command(["daily_loss", "150"])
    assert "daily_loss = $150.00  (file: $100.00)" in alerts.config_text()
    assert alerts.daily_limit() == 150.0
    assert alerts.set_command(["daily_loss", "-5"]).startswith("Not changed")
    assert alerts.set_command(["daily_loss"]).startswith("Usage")
    assert "daily_loss" in alerts.reset_command(["all"])
    assert alerts.daily_limit() == 100.0
