# ml-signal-backtest

Order-book ML signal research with an **honest** walk-forward backtest: features from the book
and the trade tape, a short-horizon direction model, and a backtest that charges transaction
costs. A result of "no edge after costs" is a valid outcome and will be reported as one.

P3 and P4 are not available yet, so M1 uses a free public source instead of a LOBSTER sample.
LOBSTER's site now puts its samples behind a request form, which is not scriptable. The data
here is [Tardis.dev](https://docs.tardis.dev/downloadable-csv-files) CSV exports of Binance
USD-M futures **ETHUSDT**: the top 5 book levels and every trade, for the 1st of each month in
2024 (12 days, about 770 MB compressed). Tardis publishes those days with no API key. Every
file is pinned by size and SHA-256 in `src/mlsignal/data/manifest.py`. The files are not
committed.

## Status

| | Scope |
|---|---|
| M1 | Repo skeleton, pinned download, typed loader with book/trade validation |
| M2 | One-second features: imbalance, spread, returns, volatility, trade flow |
| M3 | 10-second direction labels and leakage checks |
| M4 | Logistic regression and a small PyTorch model, tracked in MLflow |
| M5 | Walk-forward accuracy and AUC |
| **M6** | Backtest with taker fees and bid/ask fills |
| M7 | Runtime comparison, README results, walkthroughs |

## Data facts (measured after download, M1)

These numbers come from `uv run mlsignal-data-summary` on the 12 pinned days. They describe
the raw feed. They are not model results.

- 16,333,015 book snapshots and 42,687,513 trades.
- Median best-level spread is 0.01 USDT on every day, about 0.03–0.04 basis points of mid.
  The spread equals that minimum on 98.21%–99.86% of snapshots.
- Aggressor buys are 49.11%–50.53% of trades.
- Tardis receive time minus exchange time has a daily median of 2.81–9.77 ms.
- The longest gap between consecutive book snapshots on a day is 5.798 s.
- Trade ids skip 19,252 values across 3,768 gaps. The loader keeps those rows and the summary
  counts the gaps. Duplicate ids are rejected.
- Every file passed the loader checks: no nulls, timestamps never go backwards, the book is
  never crossed or locked, and price levels are strictly ordered.

First and last mid-prices of each day ranged from 2281.995 to 3817.495 USDT.

## Quick start

```bash
uv sync
uv run pytest && uv run ruff check . && uv run ruff format --check .

# One day, about 68 MB. Omit --days to fetch all 12 days (about 770 MB) into data/ (git-ignored).
uv run mlsignal-download --days 2024-03-01
uv run mlsignal-data-summary --days 2024-03-01
uv run mlsignal-features --days 2024-03-01
uv run mlsignal-labels --days 2024-03-01
uv run mlsignal-train
uv run mlsignal-walkforward
uv run mlsignal-backtest
```

Load a day in Python:

```python
import datetime as dt
from mlsignal.data import load_book, load_trades

book = load_book(dt.date(2024, 3, 1))
trades = load_trades(dt.date(2024, 3, 1))
```

`load_*` re-checks the file's SHA-256 before parsing, then rejects a file that fails a book or
trade invariant. Features in M2 read these frames. The feature definitions are in
[docs/WALKTHROUGH_M2.md](docs/WALKTHROUGH_M2.md). Labels and the leakage checks are in
[docs/WALKTHROUGH_M3.md](docs/WALKTHROUGH_M3.md). The development-split models are in
[docs/WALKTHROUGH_M4.md](docs/WALKTHROUGH_M4.md). M4 scores are not the walk-forward result.
Walk-forward scores are in [docs/WALKTHROUGH_M5.md](docs/WALKTHROUGH_M5.md). The costed
backtest is in [docs/WALKTHROUGH_M6.md](docs/WALKTHROUGH_M6.md). Under those costs both
models lose money.

## Layout

```
src/mlsignal/data/manifest.py   pinned days, URLs, sizes, SHA-256 hashes, dataset version
src/mlsignal/data/download.py   fetch, hash while streaming, refuse a mismatch
src/mlsignal/data/loader.py     parse Tardis CSV into typed Polars frames and validate them
src/mlsignal/data/summary.py    measured facts per day (the table's source)
src/mlsignal/features/          one-second grid, book features, trade features
tests/fixtures/                 five book rows and five trades, in the Tardis column layout
.github/workflows/ci.yml        ruff + pytest; CI does not download the market data
```

## Design choices so far

- **Receive time is kept beside exchange time.** A feature may only use information that had
  arrived. Later milestones order events by `ts_local`.
- **Prices stay `float64`.** These are model inputs, not cash balances that must add exactly.
  Cash accounting in the backtester can use a different type if M6 needs it.
- **Polars, not pandas.** One day is about 1.4 million book rows and 4 million trades. Polars
  reads a day in a couple of seconds and keeps the column types explicit.
- **Pin by hash.** Tardis URLs redirect to signed storage links, so there is no commit to pin.
  A second download of the 2024-01-01 trades file matched the first SHA-256.

Code is MIT. The market data belongs to its publishers and is downloaded, not stored here.
