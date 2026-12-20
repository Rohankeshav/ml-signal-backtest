# M1 walkthrough: skeleton, pinned download, validated loader

Read this next to the code. M1 does not train a model. It fixes **which bytes** the later
milestones will see, and it turns those bytes into frames that either load cleanly or fail.

## Why this data

The brief allows a public LOBSTER-style sample when P3 and P4 are not ready. On 2026-12-20,
`https://lobsterdata.com` served a JavaScript app, and the old sample URLs returned that app's
HTML instead of a zip. The sample request flow is a form. That is a poor pin for a portfolio
repo that should re-download.

Tardis.dev documents that historical CSV files for the **first day of each month** can be
downloaded with no API key:

`https://datasets.tardis.dev/v1/{exchange}/{data_type}/{YYYY}/{MM}/{DD}/{SYMBOL}.csv.gz`

M1 uses `binance-futures` / `ETHUSDT`, data types `book_snapshot_5` and `trades`, for each
1st of the month in 2024. That is 12 sessions. Each session is one UTC day, so a walk-forward
split in M5 can hold out whole days.

This is a crypto perpetual, not a US equity limit-order book. The schema is the same kind of
thing a LOBSTER file gives you: timestamped depth, plus a trade tape with the aggressor side.
Interview note: say that plainly. Do not call it LOBSTER data.

## Files

### `src/mlsignal/data/manifest.py`

The source of truth for the dataset. `DATASET_VERSION` is
`tardis-binance-futures-ETHUSDT-2024-monthly-v1`. Each of the 24 files has a URL, a local path,
a byte size, and a SHA-256 recorded when the file was first downloaded on this machine. A
second download of the January trades file produced the same hash, so the pin is a property of
the bytes Tardis served, not of one lucky transfer.

### `src/mlsignal/data/download.py`

`mlsignal-download` skips a file that already matches its size and hash. Otherwise it streams
the URL into a `.part` file, hashing as it goes, and renames the file only when both checks
pass. A mismatch deletes the partial file and raises. An interrupted download cannot look
finished, and a regenerated upstream file cannot slip in under the old name.

`--days 2024-03-01` fetches one session. The full set is 770,064,950 bytes.

### `src/mlsignal/data/loader.py`

The Tardis header is checked by name and by position. Columns are then renamed to
`ask_price_1` … `bid_size_5`, with level 1 as the best price. Timestamps are integer
microseconds since the Unix epoch; the loader turns them into UTC datetimes.

Both `ts_exchange` and `ts_local` are kept. `ts_local` is when Tardis received the message.
M2 and M3 should treat that as the time the information became available.

Validation, all of which the 12 real days passed:

- no nulls, and neither timestamp goes backwards in file order
- every book price and size is positive
- best bid is strictly below best ask
- ask prices rise, and bid prices fall, from level 1 to level 5
- trade side is `buy` or `sell` (aggressor), price and size are positive, trade ids are unique

A gap in trade ids is **not** a validation failure. Across the 12 days the summary counts
3,768 gaps and 19,252 missing ids. Dropping those days would throw away real sessions; hiding
the gaps would hide a feed defect. The summary reports them.

`load_book` and `load_trades` hash the on-disk file against the manifest before parsing. A
hand-edited file fails before any feature code sees it.

### `src/mlsignal/data/summary.py`

`mlsignal-data-summary` is how the numbers in the README were produced. Quote those numbers
from a fresh run if the data pin ever changes.

### Tests and CI

`tests/fixtures/` holds five synthetic book rows and five synthetic trades, including one
skipped trade id. Tests cover the happy path, each loud failure, gzip versus plain CSV, and
the downloader against a local HTTP server. CI runs ruff and pytest and does not download the
770 MB dataset.

## Measured on the pinned download

From `uv run mlsignal-data-summary` after all 24 files verified:

| day | book rows | trades | missing trade ids | median spread (USDT) | median receive lag (ms) |
|---|---:|---:|---:|---:|---:|
| 2024-01-01 | 1,202,031 | 1,694,881 | 16 | 0.01 | 3.35 |
| 2024-02-01 | 1,351,455 | 2,337,968 | 14 | 0.01 | 3.40 |
| 2024-03-01 | 1,424,443 | 3,983,511 | 99 | 0.01 | 4.46 |
| 2024-04-01 | 1,343,938 | 3,885,762 | 423 | 0.01 | 3.10 |
| 2024-05-01 | 1,455,889 | 5,883,943 | 15,522 | 0.01 | 3.90 |
| 2024-06-01 | 1,228,154 | 1,713,419 | 25 | 0.01 | 9.77 |
| 2024-07-01 | 1,275,401 | 2,268,545 | 12 | 0.01 | 2.87 |
| 2024-08-01 | 1,466,570 | 4,034,154 | 57 | 0.01 | 3.82 |
| 2024-09-01 | 1,347,660 | 2,855,543 | 44 | 0.01 | 3.05 |
| 2024-10-01 | 1,444,345 | 5,506,518 | 2,199 | 0.01 | 2.99 |
| 2024-11-01 | 1,377,793 | 4,542,761 | 426 | 0.01 | 3.20 |
| 2024-12-01 | 1,415,336 | 3,980,508 | 415 | 0.01 | 2.81 |

Totals: 16,333,015 book rows, 42,687,513 trades. Loading and validating all 12 days took 25.0 s
on this machine. The spread sat at the 0.01 tick on 98.21%–99.86% of snapshots, so a
short-horizon model has very little room to earn the spread back. That is a fact about the
data, and M6 has to face it when costs are applied.

## Interview questions

**Why not commit the CSVs?** They are 770 MB, and they are not this repository's to
redistribute. The manifest is enough to fetch the same bytes.

**Why hash instead of trusting the URL?** The public URL redirects to a signed object-store
link. The stable identity of a file is its bytes.

**Why keep receive time?** Exchange time is when the matching engine says the event happened.
A strategy that reacts at exchange time is using information it did not have yet, by the
receive lag measured above (daily medians from 2.81 ms to 9.77 ms).

**Why is a missing trade id allowed?** On these days the id sequence has gaps, the largest on
2024-05-01 (15,522 missing ids). The rows that did arrive are still usable. The count is
published so a later result can mention the defect.
