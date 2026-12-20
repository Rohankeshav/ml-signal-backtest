# M7 walkthrough: runtime comparison and the reported result

M7 checks that a vectorized backtest matches the loop, times both, and collects the measured
results in the README and in `docs/INTERVIEW_PREP.md`.

## Two implementations

`backtest_day` walks the rows in Python. `backtest_day_vectorized` applies the same rules with
NumPy arrays: the next-second fill, the bid or ask, the taker fee, and the end-of-day flatten.
The test `test_vectorized_backtest_matches_the_loop` checks the equity path on a short fixture.
On 2024-02-01 the two logistic costed PnLs differed by less than 1e-9 USDT.

## Measured runtime

`uv run mlsignal-benchmark` ran the costed logistic backtest over all 11 prediction days,
three times each:

| Implementation | Seconds, three runs | Median seconds |
|---|---|---:|
| Loop | 2.884001550999983, 2.79771607199973, 2.808020954999847 | 2.808020954999847 |
| Vectorized | 0.42651415999989695, 0.4204569379999157, 0.42619397199996456 | 0.42619397199996456 |

Loop PnL was -689536.2559050045 USDT. Vectorized PnL was -689536.2559050024 USDT. The
difference is 2.0954757928848267e-09 USDT, which is floating-point noise.

These times cover the backtest only. They do not include loading the raw book or training
the models.

## What the project reports

The walk-forward models beat a majority-class baseline on accuracy. After a 0.0500% taker
fee and a fill at the bid or the ask, both models lose money. The README states that result
with the numbers from the runs.
