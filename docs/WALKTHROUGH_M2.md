# M2 walkthrough: one-second book and trade features

M2 turns each pinned day into one row per second. It does not train a model and it does not
look at the future. Labels are M3.

## Why one second

A day has about 1.4 million book snapshots. Scoring every snapshot would make the later
backtest harder to explain and slower to rerun. A one-second clock is short relative to the
10-second label horizon used from M3 onward, and it matches a decision a person can follow:
at each whole second, use only what had already arrived.

`decision_ts` is that whole second, in UTC. The book on the row is the last snapshot with
`ts_local <= decision_ts`. A trade is visible to the first decision second that is greater
than or equal to its `ts_local`. A trade at 12:00:00.400 is invisible to the 12:00:00 row.

## Features

| Column | Definition |
|---|---|
| `mid` | (best bid + best ask) / 2 |
| `spread` | best ask - best bid, in USDT |
| `spread_bps` | spread / mid, in basis points |
| `microprice` | (ask * bid size + bid * ask size) / (bid size + ask size) |
| `micro_minus_mid` | microprice - mid |
| `imbalance_1` | (bid size - ask size) / (bid size + ask size) at the touch |
| `imbalance_5` | the same ratio on the sum of sizes at levels 1 through 5 |
| `ret_1s`, `ret_5s`, `ret_10s` | mid / mid that many seconds earlier - 1 |
| `vol_30s` | standard deviation of `ret_1s` over the last 30 seconds |
| `trade_count_1s`, `trade_count_10s` | trades visible in that window |
| `signed_volume_1s`, `signed_volume_10s` | buy size minus sell size, in ETH |
| `trade_imbalance_10s` | signed volume / total volume over 10 seconds, or 0 if no trade |

Touch prices and sizes stay on the row for the backtester. They are not model inputs.

The first 30 seconds of a day do not have a full `vol_30s` window. Those rows are kept, with
nulls, and later milestones drop them.

## Measured on the pinned days

`uv run mlsignal-features` built 1,036,777 decision seconds across the 12 days. 1,036,417 of
them have every feature defined. Each day has 86,397 to 86,399 seconds, depending on when the
first and last snapshots arrived. The median spread on every day is 0.0100 USDT.

On 2024-03-01 the build took 3.39 s, and no row had `book_ts` after `decision_ts`.

## Run

```bash
uv run mlsignal-features --days 2024-03-01
uv run pytest tests/test_features.py
```
