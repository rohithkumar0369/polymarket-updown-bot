"""Telegram alerts for the paper bots: problems as they happen, plus a daily summary.

    python alerts.py            # run forever, checking every minute
    python alerts.py --test     # send one test message and exit

In Telegram, /status replies with both bots' current state and /summary with today's
summary. Only the chat in TELEGRAM_CHAT_ID gets answers.

Needs two environment variables (on the server they live in .env.telegram, which
systemd loads; never commit that file):

    TELEGRAM_BOT_TOKEN   from @BotFather
    TELEGRAM_CHAT_ID     your chat with the bot (see README)

It reads the same data as the dashboard and never touches trading.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
import tomllib
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

import dashboard as db
import settings
import switches

log = logging.getLogger("alerts")
STATE = db.HERE / "data" / "alerts" / "state.json"
CHECK_S = 60
FEED_DOWN_ALERT_S = 300        # price feed must be down this long before we alert


def send(text: str) -> bool:
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        log.warning("Telegram not configured; would have sent: %s", text)
        return False
    data = urllib.parse.urlencode({"chat_id": chat, "text": text,
                                   "disable_web_page_preview": "true"}).encode()
    try:
        with urllib.request.urlopen(f"https://api.telegram.org/bot{token}/sendMessage",
                                    data=data, timeout=15) as r:
            return json.load(r).get("ok", False)
    except Exception as e:                       # never let an alert failure crash the loop
        log.warning("Telegram send failed: %s", type(e).__name__)
        return False


def _money(x: float) -> str:
    return f"{'+' if x > 0 else '-' if x < 0 else ''}${abs(x):,.2f}"


def _file_values(bot: str) -> dict:
    """Raw config-file values for one bot (config.toml, or config-mm.toml's [mm])."""
    try:
        if bot == "bot":
            return tomllib.loads((db.HERE / "config.toml").read_text())
        return tomllib.loads((db.HERE / "config-mm.toml").read_text()).get("mm", {})
    except (OSError, tomllib.TOMLDecodeError):
        return {}


def daily_limit() -> float:
    """Daily loss cap (0 = off: the bot keeps trading)."""
    v = settings.current("bot", _file_values("bot"))["daily_loss"][0]
    return float(v or 0)


def daily_alert() -> float:
    v = settings.current("bot", _file_values("bot"))["daily_alert"][0]
    return float(v or 0)


def config_text() -> str:
    lines = ["Settings (change with /set name value):"]
    for bot, title in (("bot", "Normal bot"), ("mm", "Market maker")):
        lines += ["", title]
        cur = settings.current(bot, _file_values(bot))
        for name, (val, file_val) in cur.items():
            note = f"  (file: {settings.fmt(name, file_val)})" if val != file_val else ""
            lines.append(f"  {name} = {settings.fmt(name, val)}{note}")
    lines += ["", "Example: /set daily_loss 150 · /set min_edge 10% · /reset min_edge · /reset all",
              "Changes apply within seconds, no restart."]
    return "\n".join(lines)


def set_command(args: list[str]) -> str:
    if len(args) != 2:
        return "Usage: /set name value, e.g. /set daily_loss 150\nSend /config for the names."
    name, text = args[0].lower(), args[1]
    try:
        v = settings.parse(name, text)
    except ValueError as e:
        return f"Not changed: {e}"
    old = settings.current(SETTINGS_BOT(name), _file_values(SETTINGS_BOT(name)))[name][0]
    settings.set_value(name, v, who="telegram")
    desc = settings.SETTINGS[name][5]
    return f"✅ {name}: {settings.fmt(name, old)} -> {settings.fmt(name, v)}\n{desc}. Applies within seconds."


def reset_command(args: list[str]) -> str:
    if len(args) != 1:
        return "Usage: /reset name, or /reset all"
    try:
        names = settings.reset(args[0].lower(), who="telegram")
    except ValueError as e:
        return f"Not changed: {e}"
    if not names:
        return "Nothing to reset: every setting already uses the config file."
    return "✅ Back to the config-file value: " + ", ".join(names)


def SETTINGS_BOT(name: str) -> str:
    return settings.SETTINGS[name][0]


def pnl_on(trades: list[dict], day: str) -> tuple[int, float]:
    """Settled trades and P&L for one UTC day, by settle time (as the bot counts it)."""
    rows = [r for r in trades if r.get("outcome") and datetime.fromtimestamp(
        db._f(r.get("settled_at") or r["opened_at"]), timezone.utc).strftime("%Y-%m-%d") == day]
    return len(rows), sum(db._f(r["pnl"]) for r in rows)


def check(snap: dict, trades: list[dict], st: dict, now: float) -> list[str]:
    """Compare the current snapshot with what we last saw; return messages to send.

    `st` is updated in place so each problem is reported once, plus once when it clears.
    """
    msgs = []
    today = datetime.fromtimestamp(now, timezone.utc).strftime("%Y-%m-%d")

    def flag(key: str, on: bool, start_msg: str, end_msg: str | None = None):
        if on and not st.get(key):
            msgs.append(start_msg)
        elif not on and st.get(key) and end_msg:
            msgs.append(end_msg)
        st[key] = on

    # --- normal bot
    svc, h = snap["service"], snap["health"]
    if svc["state"] != "unknown":
        flag("bot_down", svc["state"] != "active",
             f"🔴 Normal bot is not running (service {svc['state']}).",
             "✅ Normal bot is running again.")
        r = svc.get("restarts")
        if r is not None and st.get("bot_restarts") is not None and r > st["bot_restarts"]:
            msgs.append(f"⚠️ Normal bot restarted (crash or error). Restarts so far: {r}.")
        st["bot_restarts"] = r
    flag("bot_stopped", h["label"] == "Stopped by loss limit",
         "🛑 Normal bot hit its total loss limit and stopped trading. It needs a manual restart.")
    feed_down = h["label"] == "Price feed down"
    if feed_down:
        st.setdefault("feed_down_since", now)
    else:
        st.pop("feed_down_since", None)
    flag("feed_down", feed_down and now - st.get("feed_down_since", now) >= FEED_DOWN_ALERT_S,
         f"⚠️ Normal bot has had no fresh prices for {FEED_DOWN_ALERT_S // 60}+ minutes.",
         "✅ Prices are flowing again.")
    flag("quiet", h["label"] == "Quiet", f"⚠️ Normal bot: {h['reason']}.", "✅ Normal bot is active again.")
    if st.get("feed") and h["feed"] != st["feed"]:
        msgs.append("⚠️ VistaPex prices dropped; using Binance backup." if h["feed"] == "Binance backup"
                    else "✅ Back on VistaPex prices.")
    st["feed"] = h["feed"]
    limit, alert_at = daily_limit(), daily_alert()
    n, pnl = pnl_on(trades, today)
    if limit and pnl <= -limit and st.get("daily_hit_day") != today:
        st["daily_hit_day"] = today
        msgs.append(f"⏸️ Normal bot hit the daily loss limit ({_money(pnl)} today, limit ${limit:.0f}). "
                    "No new trades until 00:00 UTC.")
    elif alert_at and pnl <= -alert_at and st.get("daily_alert_day") != today:
        st["daily_alert_day"] = today
        msgs.append(f"⚠️ Normal bot is down {_money(pnl)} today ({n} trades), past the ${alert_at:.0f} "
                    "alert level. There's no daily cap, so it keeps trading. /bot_off to pause it.")

    # --- market maker
    mm = snap.get("mm")
    if mm:
        ms = mm["service"]
        if ms["state"] != "unknown":
            flag("mm_down", ms["state"] != "active" and not mm["stopped"],
                 f"🔴 Market maker is not running (service {ms['state']}).",
                 "✅ Market maker is running again.")
            r = ms.get("restarts")
            if r is not None and st.get("mm_restarts") is not None and r > st["mm_restarts"]:
                msgs.append(f"⚠️ Market maker restarted (crash or error). Restarts so far: {r}.")
            st["mm_restarts"] = r
        flag("mm_stopped", mm["stopped"],
             f"🛑 Market maker hit its loss limit: capital ${mm['equity']:.2f} "
             f"(started ${mm['capital']:.0f}, stop at ${mm['stop_at']:.0f}). It has stopped quoting.")
    return msgs


def daily_summary(snap: dict, trades: list[dict], day: str) -> str:
    n, pnl = pnl_on(trades, day)
    all_ = snap["segments"][0]
    cap = snap["capital"] + all_.get("pnl", 0)
    lines = [f"📊 Daily summary for {day} (UTC)", "",
             f"Normal bot: {n} trades, {_money(pnl)}",
             f"  Capital ${cap:,.2f} (started ${snap['capital']:.0f}) · all-time {_money(all_.get('pnl', 0))}"
             f" over {all_.get('n', 0)} trades, t-stat {all_.get('t') if all_.get('t') is not None else '–'}"]
    cur = [m for m in snap.get("markets", []) if m.get("n")]
    if cur:
        lines.append("  Since min-edge 8%: " + ", ".join(f"{m['name']} {_money(m['pnl'])} ({m['n']})"
                                                         for m in cur))
    mm = snap.get("mm")
    if mm:
        lines += [f"Market maker: capital ${mm['equity']:.2f} (started ${mm['capital']:.0f}) · "
                  f"{mm['windows']} windows, {_money(mm['pnl'])}"
                  + (" · STOPPED" if mm["stopped"] else "")]
    lines += ["", f"Status: {snap['health']['label']}"]
    return "\n".join(lines)


def _api(method: str, params: dict, timeout: float = 15) -> dict | None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        return None
    data = urllib.parse.urlencode(params).encode()
    try:
        with urllib.request.urlopen(f"https://api.telegram.org/bot{token}/{method}",
                                    data=data, timeout=timeout) as r:
            return json.load(r)
    except Exception as e:
        log.warning("Telegram %s failed: %s", method, type(e).__name__)
        return None


def _ago(ts: float | None, now: float) -> str:
    if not ts:
        return "–"
    m = (now - ts) / 60
    return f"{m:.0f} min ago" if m < 90 else f"{m / 60:.1f} h ago"


def status_text(snap: dict, trades: list[dict], now: float) -> str:
    """Reply to /status: both bots, right now."""
    h, svc = snap["health"], snap["service"]
    icon = {"good": "🟢", "warning": "🟡", "critical": "🔴"}.get(h.get("level"), "⚪")
    all_ = snap["segments"][0]
    cap = snap["capital"] + all_.get("pnl", 0)
    n, pnl = pnl_on(trades, datetime.fromtimestamp(now, timezone.utc).strftime("%Y-%m-%d"))
    up = f"up {(now - svc['started']) / 3600:.1f} h" if svc.get("started") else svc["state"]
    lines = [f"{icon} Normal bot [{'ON' if switches.is_on('bot') else 'OFF'}]: {h['label']} ({h['reason']})",
             f"  Service {up}, restarts {svc.get('restarts', '–')}, prices from {h['feed']}",
             f"  Today (UTC): {n} trades, {_money(pnl)} ("
             + (f"daily cap ${daily_limit():.0f}" if daily_limit() else "no daily cap")
             + (f", alert at -${daily_alert():.0f})" if daily_alert() else ")"),
             f"  Open positions {snap.get('open', 0)} · last trade {_ago(snap.get('last_trade'), now)}",
             f"  Capital ${cap:,.2f} (started ${snap['capital']:.0f}) · all-time {_money(all_.get('pnl', 0))}"
             f" over {all_.get('n', 0)} trades"]
    seg = next((x for x in snap["segments"] if x.get("name", "").startswith("Favourite")), None)
    if seg:
        t = f", t-stat {seg['t']}" if seg.get("t") is not None else ""
        won = f", won {seg['won'] * 100:.0f}% vs {seg['breakeven'] * 100:.0f}% needed" if seg.get("n") else ""
        lines.append(f"  Favourite rule: {seg['n']} trades, {_money(seg['pnl'])}{won}{t}")
    cur = [m for m in snap.get("markets", []) if m.get("n")]
    if cur:
        lines.append("  By market: " + ", ".join(f"{m['name']} {_money(m['pnl'])} ({m['n']})" for m in cur))
    mm = snap.get("mm")
    if mm:
        ms = mm["service"]["state"]
        state = ("Stopped: loss limit reached" if mm["stopped"] else
                 "Switched off (no new quotes)" if not switches.is_on("mm") else
                 "Running" if ms == "active" else f"Not running ({ms})")
        icon = "🔴" if mm["stopped"] or ms not in ("active", "unknown") else "🟢"
        t = f", t-stat {mm['t']}" if mm.get("t") is not None else ""
        lines += ["", f"{icon} Market maker [{'ON' if switches.is_on('mm') else 'OFF'}]: {state}",
                  f"  Capital ${mm['equity']:.2f} (started ${mm['capital']:.0f}, stops at ${mm['stop_at']:.0f})",
                  f"  {mm['windows']} windows, {mm.get('fills', 0)} fills, {_money(mm['pnl'])}{t}"]
    lines += ["", datetime.fromtimestamp(now, timezone.utc).strftime("As of %Y-%m-%d %H:%M UTC")]
    return "\n".join(lines)


HELP = ("Commands:\n"
        "/status - status of both bots right now\n"
        "/summary - today's summary so far\n"
        "/bot_on - normal bot: allow new trades\n"
        "/bot_off - normal bot: no new trades\n"
        "/mm_on - market maker: allow new quotes\n"
        "/mm_off - market maker: no new quotes\n"
        "/config - show the settings you can change\n"
        "/set name value - change one, e.g. /set daily_loss 150\n"
        "/reset name - back to the config file (/reset all)\n"
        "/help - this list\n\n"
        "OFF pauses new trades or quotes; open positions still settle.\n"
        "Alerts arrive on their own when something goes wrong, plus a summary at 00:00 UTC.")
SWITCH_CMDS = {f"/{k}_{v}": (k, v == "on") for k in switches.NAMES for v in ("on", "off")}


def handle_commands(st: dict, wait_s: float) -> None:
    """Long-poll Telegram for commands for up to wait_s and answer them.

    Only the configured chat gets answers; anyone else who finds the bot is ignored.
    """
    chat = str(os.environ.get("TELEGRAM_CHAT_ID") or "")
    r = _api("getUpdates", {"offset": st.get("update_offset", 0), "timeout": int(max(0, wait_s)),
                            "allowed_updates": json.dumps(["message"])}, timeout=wait_s + 15)
    if not r or not r.get("ok"):
        time.sleep(max(0.0, min(wait_s, 10)))
        return
    for u in r.get("result", []):
        st["update_offset"] = u["update_id"] + 1
        msg = u.get("message") or {}
        if str(msg.get("chat", {}).get("id")) != chat:
            continue
        words = (msg.get("text") or "").strip().split()
        cmd = words[0].split("@")[0].lower() if words else ""
        args = words[1:]
        now = time.time()
        if cmd == "/status":
            reply = status_text(db.snapshot(), db.read_trades(), now)
        elif cmd in SWITCH_CMDS:
            name, on = SWITCH_CMDS[cmd]
            switches.set_on(name, on)
            reply = (f"{'🟢' if on else '⏸️'} {switches.NAMES[name]} switched {'ON' if on else 'OFF'}."
                     + ("" if on else " No new trades or quotes; open positions still settle."))
        elif cmd == "/config":
            reply = config_text()
        elif cmd == "/set":
            reply = set_command(args)
        elif cmd == "/reset":
            reply = reset_command(args)
        elif cmd == "/summary":
            reply = daily_summary(db.snapshot(), db.read_trades(),
                                  datetime.fromtimestamp(now, timezone.utc).strftime("%Y-%m-%d"))
        else:                              # /help, /start, or anything unrecognised
            reply = HELP if cmd in ("/help", "/start") else "Unknown command.\n\n" + HELP
        log.info("command %s", cmd or "(text)")
        send(reply)
    save_state(st)


def load_state() -> dict:
    try:
        return json.loads(STATE.read_text())
    except (OSError, ValueError):
        return {}


def save_state(st: dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(st))


def run() -> None:
    st = load_state()
    first = not st
    log.info("alerts running; Telegram %s", "configured" if os.environ.get("TELEGRAM_BOT_TOKEN")
             else "NOT configured (messages only logged)")
    _api("setMyCommands", {"commands": json.dumps([
        {"command": "help", "description": "List all commands"},
        {"command": "status", "description": "Status of both bots right now"},
        {"command": "summary", "description": "Today's summary so far"},
        {"command": "bot_on", "description": "Normal bot: allow new trades"},
        {"command": "bot_off", "description": "Normal bot: no new trades"},
        {"command": "mm_on", "description": "Market maker: allow new quotes"},
        {"command": "mm_off", "description": "Market maker: no new quotes"},
        {"command": "config", "description": "Show the settings you can change"},
        {"command": "set", "description": "Change a setting: /set daily_loss 150"},
        {"command": "reset", "description": "Undo a change: /reset name or /reset all"}])})
    send("✅ Alerts are on. Send /help for the list of commands.")
    while True:
        now = time.time()
        try:
            snap = db.snapshot()
            trades = db.read_trades()
            msgs = check(snap, trades, st, now)
            if first:                     # first run: learn the current state silently
                msgs, first = [], False
            today = datetime.fromtimestamp(now, timezone.utc).date()
            if st.get("summary_day") is None:
                st["summary_day"] = str(today)
            elif st["summary_day"] != str(today):
                msgs.append(daily_summary(snap, trades, str(today - timedelta(days=1))))
                st["summary_day"] = str(today)
            for m in msgs:
                log.info("alert: %s", m.splitlines()[0])
                send(m)
            save_state(st)
        except Exception:
            log.exception("alert check failed")
        wait = max(1.0, CHECK_S - (time.time() - now))
        if os.environ.get("TELEGRAM_BOT_TOKEN"):
            handle_commands(st, wait)          # answers /status while waiting for the next check
        else:
            time.sleep(wait)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", action="store_true", help="send a test message and exit")
    ap.add_argument("--summary", action="store_true", help="send today's summary now and exit")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")
    if args.test:
        ok = send("✅ Test message from the Polymarket paper bots.")
        raise SystemExit(0 if ok else "Sending failed: check TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID.")
    if args.summary:
        day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        ok = send(daily_summary(db.snapshot(), db.read_trades(), day))
        raise SystemExit(0 if ok else 1)
    run()


if __name__ == "__main__":
    main()
