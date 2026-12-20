# ml-signal-backtest

Order-book direction research with a walk-forward backtest. The models beat a majority-class
baseline on accuracy. **After a taker fee and a bid/ask fill, both models lose money.** That
is the result.

P3 and P4 were not available, and LOBSTER's samples are behind a request form, so the data is
[Tardis.dev](https://docs.tardis.dev/downloadable-csv-files) CSV exports of Binance USD-M
futures ETHUSDT: top-5 book snapshots and trades for the 1st of each month in 2024. Tardis
publishes those days with no API key. Each file is pinned by size and SHA-256. The files are
not committed. This is a crypto perpetual, not a LOBSTER equity sample.

## Results

Walk-forward: each test day is scored by models trained only on earlier pinned days. 11 test
days, 949,939 seconds.

| Model | Accuracy | Macro AUC |
|---|---:|---:|
| Majority class | 0.4475866345102159 | |
| Logistic regression | 0.520575531692035 | 0.6531059662462868 |
| MLP | 0.5256905969751742 | 0.665393689470024 |

Backtest of 1 ETH. A decision fills on the next second. Buys pay the ask, sells receive the
bid, and each fill pays the Binance USD-M regular-user taker fee of 0.0500%
([fee schedule](https://www.binance.com/en/fee/futureFee)).

| Model | Costed PnL (USDT) | Fees (USDT) | Zero-cost PnL (USDT) |
|---|---:|---:|---:|
| Logistic | -689536.2559050045 | 702954.4259049987 | 15924.190000000068 |
| MLP | -716072.0101600062 | 731001.3501599982 | 17498.620000000017 |

The zero-cost column fills at the mid and charges no fee. It is not a tradable result. The
costed loss is the fee bill. Sharpe, drawdown, and turnover are in
[docs/WALKTHROUGH_M6.md](docs/WALKTHROUGH_M6.md).

On the same 11 days, the vectorized backtest matched the loop PnL within
2.0954757928848267e-09 USDT. Median runtime over three runs was 0.42619397199996456 s
vectorized and 2.808020954999847 s for the loop.

## Quick start

```bash
uv sync
uv run pytest && uv run ruff check . && uv run ruff format --check .

uv run mlsignal-download                 # 12 days, about 770 MB, into data/ (git-ignored)
uv run mlsignal-data-summary
uv run mlsignal-features --days 2024-03-01
uv run mlsignal-labels --days 2024-03-01
uv run mlsignal-train                    # development split, logged to mlflow.db
uv run mlsignal-walkforward              # writes data/oos/
uv run mlsignal-backtest
uv run mlsignal-benchmark
```

## Milestones

| | Scope | Walkthrough |
|---|---|---|
| M1 | Skeleton, pinned download, validated loader | [M1](docs/WALKTHROUGH_M1.md) |
| M2 | One-second book and trade features | [M2](docs/WALKTHROUGH_M2.md) |
| M3 | 10-second labels and leakage checks | [M3](docs/WALKTHROUGH_M3.md) |
| M4 | Logistic regression and MLP, tracked in MLflow | [M4](docs/WALKTHROUGH_M4.md) |
| M5 | Walk-forward accuracy and AUC | [M5](docs/WALKTHROUGH_M5.md) |
| M6 | Backtest with fees and bid/ask fills | [M6](docs/WALKTHROUGH_M6.md) |
| M7 | Loop vs vectorized runtime, reported results | [M7](docs/WALKTHROUGH_M7.md) |

Interview notes and resume bullets are in [docs/INTERVIEW_PREP.md](docs/INTERVIEW_PREP.md).

## Layout

```
src/mlsignal/data/         pinned Tardis download and validated loader
src/mlsignal/features/     one-second features, using only data already received
src/mlsignal/labels.py     10-second direction label and leakage checks
src/mlsignal/models.py     logistic regression and a 32-unit MLP
src/mlsignal/walkforward.py
src/mlsignal/backtest.py   loop and vectorized backtests
tests/                     fixtures and unit tests; CI does not download the market data
```

## Data notes

- 16,333,015 book snapshots and 42,687,513 trades across the 12 days.
- Median spread is 0.01 USDT on every day.
- Features and labels are built on `ts_local`, the time Tardis received the message.
- Trade-id gaps are counted, not dropped. The 12 days skip 19,252 trade ids.

Code is MIT. The market data belongs to its publishers and is downloaded, not stored here.
