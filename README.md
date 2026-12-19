# Polymarket Up/Down bot (BTC, SOL · 5m and 15m)

A small Python bot that trades Polymarket's "Bitcoin/Solana Up or Down" markets.
It runs in **paper mode by default**, so it logs what it would have done without
spending money.

It can reach the markets two ways (`source` in `config.toml`):

- **`vistapex`** (default): prices, order books and orders all go through the VistaPex
  API. VistaPex places the orders on Polymarket from its own servers, so this works
  even where polymarket.com is blocked. See [Run through VistaPex](#run-through-vistapex).
- **`polymarket`**: straight to Polymarket with your own wallet key.

## The strategy in plain words

Each market asks: will the price at the end of the window be at or above the price
at the start? Since August 2026, both prices are Chainlink **averages (TWAP)**, not
single ticks: 30 seconds for 5m windows and 60 seconds for 15m windows.

Every 2 seconds, for each market, the bot:

1. **Measures the gap.** Where is the price now compared with the window's opening price?
2. **Estimates the real odds.** It uses recent volatility and time remaining to work
   out the chance that price finishes above the opening price, accounting for the
   averaging at the close. Odds are capped at `prob_ceiling` so no side is treated
   as certain.
3. **Checks the price.** It reads the order book for both Up and Down and works out
   what buying would actually cost, **including Polymarket's taker fee**
   (`shares × 0.072 × p × (1−p)` on crypto).
4. **Buys only with an edge.** If expected profit after fees is at least `min_edge`
   (default 8%) of the money spent, it buys the better side with a capped stake.
5. **Exits early only when selling beats holding.** For each open position it
   re-checks the odds and the bids. If a bid pays at least `exit_min_edge` (3%) more
   than the position is worth held to resolution (after the sell fee), it sells into
   those bids. An optional stop-loss (`stop_loss_prob`) sells at any price when the
   odds for its side drop too low. Otherwise it holds to resolution.

Example: BTC is $80 above the opening price with 100 seconds left. The model says Up
has an 85% chance. If Up shares cost 0.70, the expected return is about +18% after
fees, so it buys. If they cost 0.84, there's no edge, so it skips.

## Files

| File | What it does |
|---|---|
| `bot.py` | Main loop, market discovery, risk limits, paper and live buys and sells, early exits, settlement |
| `model.py` | Probability model, fee math, buy and sell planning over the order book (pure math, fully tested) |
| `price_feed.py` | Live Chainlink prices from Polymarket's public websocket (Polymarket source) |
| `vistapex.py` | VistaPex login, market data, order books, orders and price feed (VistaPex source) |
| `config.toml` | Every setting for the normal bot, with comments |
| `backtest.py` | `python backtest.py --days 3`: replays the model on past windows (Binance 1s prices + official results) and scores its odds |
| `edge_test.py` | `python edge_test.py`: tests whether momentum or buy/sell pressure predicts results beyond the market's price, on unseen windows |
| `mm.py` | `python bot.py --market-make`: paper market maker (quotes both sides, simulated fills, no orders); `--mm-summary` for results. Runs alongside the normal bot with its own settings, capital and data folder |
| `config-mm.toml` | Market maker settings: coins, its own starting capital and loss limit (`starting_capital_usd`, `max_drawdown_pct`), data folder, quoting |
| `dashboard.py` | `python dashboard.py`: read-only status page (health, P&L chart, results) on http://127.0.0.1:8787 |
| `alerts.py` | Telegram alerts for both bots: problems (stopped, crashed, loss limits, price feed down) and a daily summary at 00:00 UTC. `--test` sends a test message |
| `settings.py` | Settings changeable while running (`data/settings.json`, overrides the config files; history in `data/settings_history.csv`). From Telegram: `/config`, `/set daily_loss 150`, `/reset all` |
| `switches.py` | ON/OFF switch per bot (`data/switches.json`). OFF = no new trades or quotes; open positions still settle. `python switches.py mm off`, or `/bot_off`, `/mm_on` etc. in Telegram |
| `diagnose.py` | `--diagnose`: no trading; checks whether our price feed is late or mis-scaled versus the market |
| `tests/` | 66 offline tests, including a Monte Carlo calibration check, exits, VistaPex and the feed diagnostic |

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate     # Python 3.11+
pip install -r requirements.txt
python -m pytest -q                                    # should print "66 passed"
```

## Run in paper mode (start here)

```bash
python bot.py                      # uses `source` from config.toml
python bot.py --source polymarket  # or pick one for this run
```

- It needs **10 minutes of price history** before its first trade (`warmup_minutes`).
- With Polymarket as the source, it only trades windows it watched from the start,
  because it computes the opening price itself. VistaPex supplies the official
  opening price, so this limit doesn't apply.
- Results go to `data/paper/`:
  - `trades.csv`: every settled trade with the model's probability, cost and P&L
  - `signals.csv`: model vs. market every 10s per market, useful for tuning
- See a summary anytime: `python bot.py --summary`
- Or open the status page: `python dashboard.py`, then http://127.0.0.1:8787. On a
  server, it listens on localhost only; reach it with
  `ssh -N -L 8787:127.0.0.1:8787 user@server` and open the same address.
- Check whether the model knows anything the market doesn't:
  `python bot.py --calibration`. It scores the model's odds and the market's price
  against real outcomes (Brier score, lower is better) and shows how often the bot's
  "edge" trades actually won. If the market scores better, the edge isn't real.
- Check the price feed itself: `python bot.py --diagnose` (30 minutes, no orders;
  `--minutes N` to change). It reports how late our ticks arrive, where the market's
  odds put the price compared with ours, and whether the market moves before our feed
  does. `python bot.py --diagnose-report` re-prints the newest report.

**Telegram alerts** (`alerts.py`): create a bot with @BotFather and copy its token.
Send your bot any message, then open
`https://api.telegram.org/bot<TOKEN>/getUpdates` and copy `"chat":{"id":...}`. Put
both in `.env.telegram` (never commit it):

```
TELEGRAM_BOT_TOKEN=123456:ABC...
TELEGRAM_CHAT_ID=123456789
```

Then `python alerts.py --test`. On the server it runs as the `polymarket-alerts` service.
In Telegram, `/status` shows both bots right now, `/summary` today's numbers so far, and
`/bot_on`, `/bot_off`, `/mm_on`, `/mm_off` flip the switches;
the bot only answers the chat in `TELEGRAM_CHAT_ID`.

**Run paper mode for at least a few days.** Compare the "P&L" figure with
"model expected" in the summary. If real results are consistently worse than
expected, the model is overconfident, and you should raise `min_edge` or
`min_sigma` before using real money.

## Run through VistaPex

Paper mode needs no login, because VistaPex market data is public:

1. In `config.toml`, set `[vistapex] api_base_url` to the VistaPex API, and keep
   `source = "vistapex"`.
2. Run `python bot.py`.

**Live trading** places orders on your VistaPex account. Fund it in the VistaPex app
first; the bot only buys and sells.

1. Set `[vistapex] app_origin` to the address of the VistaPex web app.
2. Log in to VistaPex in your browser. Open DevTools → Application → Local Storage →
   the VistaPex site, and keep it open.
3. Run `python bot.py --vistapex-login` and paste `privy:refresh_token`, `privy:token`
   and (optional) `privy:id_token` when asked. Input is hidden. The bot checks the
   login and prints your trading cash.
4. Start with small limits, then run `python bot.py --live`.

How it works and what to watch:

- **Your login is saved in `data/vistapex/session.json`** (readable only by you). It
  holds your Privy refresh token, which is a full login to your account: keep the
  file private and never commit it. The bot refreshes the session itself; Privy
  rotates the refresh token each time and the bot saves the new one.
- If you log out of VistaPex in the browser, or Privy rejects the refresh, the bot
  stops placing orders and tells you to run `--vistapex-login` again.
- **Orders** are FAK market orders through `POST /api/trades/polymarket/order`.
  VistaPex market orders take no price cap, so the bot logs a warning when a fill is
  more than 2¢ worse than planned. The amount is capped, so it can't overspend.
- **Fees:** VistaPex's builder fee is read from the market and included in every
  edge and P&L calculation (as a share of notional, an estimate).
- **Shares** are tracked from fills, since VistaPex doesn't expose the token balance.
  If a sell is short on balance, it retries once with 3% fewer shares.
- **Winnings** are redeemed by Polymarket automatically, usually within a few hours,
  so your cash comes back with a delay. Keep enough funded for several stakes.
- **Prices** come from the VistaPex WebSocket: Binance spot ticks, scaled onto the
  Chainlink TWAP that VistaPex relays (they differ slightly because Binance quotes
  USDT). The bot won't trade an asset until it has measured that scale. If VistaPex
  stops sending spot ticks for 10+ seconds, the bot takes them from Binance's public
  stream instead and logs a warning, then switches back when VistaPex resumes.
- Results go to `data/vistapex/` (live) or `data/paper/` (paper).

## Run live through Polymarket directly (real money)

1. Create and fund an account at polymarket.com with pUSD. Copy your wallet address
   from the profile menu.
2. Export your key for the bot to use:
   ```bash
   export POLYMARKET_PRIVATE_KEY=0x...        # signer key
   export POLYMARKET_WALLET_ADDRESS=0x...     # your Polymarket wallet address
   ```
3. Start with small limits in `config.toml` (for example `stake_usd = 2`,
   `daily_loss_limit = 10`), then run:
   ```bash
   python bot.py --source polymarket --live
   ```

Live mode uses Fill-and-Kill market orders with a worst-price cap (`max_price`) and an
all-in spending cap that includes fees (`max_spend`). Sells are FAK too, with a floor
(`min_price`) at the lowest bid the bot planned to hit. Live results are logged
separately in `data/live/`.

**How live fills are counted.** Polymarket takes the buy fee in shares and the sell
fee in USD. Right after a buy, the bot estimates the shares it kept. Once the fill
settles, it reads the wallet's real token balance and uses that number from then on;
the log shows both if they differ. Before every sell, it re-reads the balance and
never sells more than the wallet holds. Sell proceeds are the matched USD minus the
fee formula, so they are an estimate. Don't trade the bot's tokens by hand while it
runs, since it treats the wallet balance of each token as its own position.

Keep your private key out of files and repos. Polymarket also restricts access by
country, so check that it's available where you live.

## Key settings

| Setting | Default | Effect |
|---|---|---|
| `min_edge` | 0.08 | Minimum expected profit per $1 after fees. Higher means fewer, safer trades. |
| `max_entry_price` | 0.90 | Never pay more than this per share. |
| `min_entry_price` | 0.15 | Never buy below this. Cheap long shots are where model errors look like edge. |
| `stake_usd` | 5 | Maximum spent per trade, fees included. |
| `daily_loss_limit` | 100 | Stops opening trades for the rest of the UTC day. |
| `max_open_positions` | 4 | Across all coins and timeframes. |
| `min_sigma` | 3e-5 | Volatility floor. Raise it to make the model less confident. |
| `skip_last_seconds` | 20 | Avoids the final seconds, where latency risk is highest. |
| `exit_enabled` | true | Allow early sells. `false` always holds to resolution. |
| `exit_min_edge` | 0.03 | Sell only when a bid nets this much more than holding is worth. |
| `stop_loss_prob` | 0 (off) | Sell at any price if the odds for the held side fall below this. |
| `exit_skip_last_seconds` | 5 | No exit attempts in the final seconds. |

## Known limitations (read before going live)

- **The current price is an estimate.** The bot rebuilds Chainlink's TWAP from spot
  ticks (and, on Polymarket direct, the opening price too). It's close to the
  official value, but when price is right at the line, small differences can flip the
  outcome.
- **The model is simple.** It assumes price moves randomly with recent volatility. It
  doesn't know about news, momentum, or order flow.
- **The competition is fast.** These markets are dominated by bots with faster data
  (paid Chainlink streams, co-located servers). Any edge this bot finds may be smaller
  than it looks, which is why paper testing comes first.
- **Fees are significant.** At 50¢ the taker fee is 1.8% of notional, so tiny edges
  don't survive.
- **Intervals:** Polymarket offers 5m, 15m, 1h, 4h and daily windows. There is no
  30-minute window, so 5m and 15m cover your 5–30 minute range.
