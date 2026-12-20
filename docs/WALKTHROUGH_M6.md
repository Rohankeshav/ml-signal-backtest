# M6 walkthrough: backtest with costs

M6 turns the walk-forward predictions into trades and charges costs. The classification
scores from M5 do not survive those costs.

## Rules

- Target position is +1 ETH, 0, or -1 ETH, from the most likely class.
- The decision at second t is filled on the quote at second t+1. A buy pays the ask. A sell
  receives the bid.
- Each fill pays a taker fee of 0.0500% of notional. That is the Binance USD-M regular-user
  taker rate on https://www.binance.com/en/fee/futureFee. The BNB discount is not applied.
- A long is marked at the bid, a short at the ask.
- Each test day starts flat and ends flat. The days are a month apart.
- Sharpe is the mean per-second equity change, divided by its sample standard deviation and
  by the first mid of 2024-02-01, times sqrt(365 * 24 * 60 * 60).
- Max drawdown is the largest peak-to-trough drop of marked equity, in USDT.
- Turnover is traded notional divided by that same starting capital.

A zero-cost run fills at the mid and charges no fee. It is a diagnostic, not a tradable result.

## Measured results

From `uv run mlsignal-backtest`, 11 out-of-sample days. Starting capital is the first mid of
2024-02-01, 2282.995 USDT.

| Model | Run | PnL (USDT) | Fees (USDT) | Sharpe | Max drawdown (USDT) | Turnover |
|---|---|---:|---:|---:|---:|---:|
| Logistic | costed | -689536.2559050045 | 702954.4259049987 | -2906.5583809673108 | 689536.2559050045 | 615817.7533503146 |
| Logistic | zero cost | 15924.190000000068 | 0 | 319.2041823836771 | 127.36000000002059 | 615817.7527283226 |
| MLP | costed | -716072.0101600062 | 731001.3501599982 | -2977.3732879560143 | 716072.0101600062 | 640388.0430399552 |
| MLP | zero cost | 17498.620000000017 | 0 | 351.0985550245454 | 137.30999999999858 | 640388.0444459997 |

On 2024-02-01 the logistic prediction changed class 18,762 times. The taker fee on that day's
logistic fills was 42489.22 USDT, equal to traded notional times 0.0005. The costed loss is
the fee bill. The zero-cost run is positive, and it assumes a fill at the mid with no fee.
Under the stated costs, neither model has an edge.

The Sharpe values are large in magnitude because the equity path is a steady bleed: the
per-second standard deviation is small next to the average loss. They are the output of the
definition above, not a figure to quote without that definition.

## Run

```bash
uv run mlsignal-walkforward
uv run mlsignal-backtest
uv run pytest tests/test_backtest.py
```
