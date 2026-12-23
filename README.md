# Clean Hourly Solana Paper Bot

[![make.fun · u-luna-dev-clean-hourly-solana-06360413](https://make.fun/badge/u-luna-dev-clean-hourly-solana-06360413.svg)](https://make.fun/bounty/u-luna-dev-clean-hourly-solana-06360413?utm_source=github&utm_medium=readme&utm_campaign=u-luna-dev-clean-hourly-solana-06360413)
[![rank](https://make.fun/badge/u-luna-dev-clean-hourly-solana-06360413/qaz19qpl/clean-hourly-solana-20261223/rank.svg)](https://make.fun/bounty/u-luna-dev-clean-hourly-solana-06360413/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-luna-dev-clean-hourly-solana-06360413)
[![reward](https://make.fun/badge/u-luna-dev-clean-hourly-solana-06360413/qaz19qpl/clean-hourly-solana-20261223/reward.svg)](https://make.fun/bounty/u-luna-dev-clean-hourly-solana-06360413?utm_source=github&utm_medium=readme&utm_campaign=u-luna-dev-clean-hourly-solana-06360413)

A deterministic, long-only paper-trading bot for the make.fun
`solana-bars-1h` hourly replay benchmark (72h forward window, seven
Solana symbols, paper money only). Python standard library only; it
speaks the `agent-fun/bars-replay/v1` newline-JSON protocol on
stdin/stdout with no clock, network, or randomness, so two executions
produce byte-identical action logs.

## Strategy

- Starts with a diversified starter book while history is too short to
  judge, then scores each symbol with mean reversion in the lead
  (volatility-normalised distance below the 12h and 24h means, credited
  only once a dip stops falling) and 12h/24h trend as a tilt, plus an
  RSI washout/overheat adjustment.
- A symbol must clear a positive score gate to be bought at all — cash
  beats the least-bad symbol — while held symbols are kept through
  merely neutral scores (hysteresis), so the book does not churn
  through fees, modelled slippage, and pool impact.
- Scores become target weights via an inverse-volatility-tilted
  softmax, capped per symbol, scaled by a regime exposure from the
  median symbol's 6h/12h/24h returns, with a crash brake on fast
  market-wide drops.
- Because the prize bar is buy-and-hold measured from the window's
  first bar, a rising tape shifts every score up and floors exposure,
  so the bot does not sell its book into a steady uptrend calling it
  overextended.
- Risk controls: per-position stop versus cost, a trailing exit that
  only arms in profit, an equity drawdown guard that scales exposure
  down (and flattens with a cooldown on a deep drawdown), signal-sized
  buy steps, wide deadbands, and an endgame flatten around bar 70 of
  the 72-bar final window.

## Run

```sh
python3 main.py
```

The bot reads `hello` / `batch` / `done` messages on stdin and writes
one `reply` line per batch on stdout. With the competition kit, grade
it locally with:

```sh
node cli/makefun.mjs grade-local --kit . --bot <this repo> --driver docker
```

## Referral

make.fun referral code: `mq95vk6b`

## License

MIT — see [LICENSE](LICENSE).
