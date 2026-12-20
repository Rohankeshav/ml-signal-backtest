# Interview prep

Every number below was measured on the pinned Tardis.dev sample. If a later run changes a
number, replace it from that run. Do not round a result up.

## Resume bullets

- Built a walk-forward direction model on 12 public Binance ETHUSDT days (Tardis.dev top-5
  book and trades): 16,333,015 book snapshots and 42,687,513 trades, pinned by SHA-256.
- On 949,939 out-of-sample seconds, the MLP reached accuracy 0.5256905969751742 and macro
  AUC 0.665393689470024, against a majority baseline accuracy of 0.4475866345102159.
- After a 0.0500% taker fee and bid/ask fills, the same MLP lost 716072.0101600062 USDT on a
  1 ETH book. A zero-fee fill at the mid made 17498.620000000017 USDT. The costed result is
  the one to report.
- The vectorized backtest matched the loop PnL within 2.0954757928848267e-09 USDT and ran in
  a median 0.42619397199996456 s against 2.808020954999847 s for the loop, over three runs.

## Questions

**What data is this?**
Tardis.dev CSV files for Binance USD-M ETHUSDT, the first day of each month in 2024. P3 and
P4 were not available. LOBSTER's sample download is behind a request form, so it was not
used. This is a crypto perpetual, not a LOBSTER equity file.

**Why receive time rather than exchange time?**
`ts_local` is when the collector received the message. On these days the daily median lag
behind exchange time was between 2.81 ms and 9.77 ms. A feature stamped at exchange time
uses information the strategy did not have yet.

**What is the label?**
The sign of the mid-price change 10 seconds later: up, down, or unchanged. Across the 12
days, 44.83% of labelled seconds were down, 10.33% flat, and 44.84% up.

**Did the model predict direction?**
Yes, relative to always predicting the training majority class. Pooled walk-forward accuracy
was 0.520575531692035 for logistic regression and 0.5256905969751742 for the MLP. On
2024-03-01 the logistic accuracy, 0.474489914078603, was below that day's majority accuracy,
0.4762268695430649.

**Did it make money?**
Not after costs. The logistic costed backtest lost 689536.2559050045 USDT. Fees were
702954.4259049987 USDT. The zero-cost mid fill made 15924.190000000068 USDT. The edge in the
classifier is smaller than the taker fee on this turnover.

**Why is Sharpe so negative?**
The definition is in the M6 walkthrough. The equity curve falls steadily, so the average
per-second loss is large relative to its standard deviation. Quote the definition with the
number.

**How do you know the backtest is not leaking?**
Features use only book snapshots and trades with receive time at or before the decision
second. The label is joined at exactly 10 seconds ahead. A check rejects a book timestamp
after the decision. The backtest fills on the following second, not on the decision quote.

**What would you do next?**
Trade less often, or only when the predicted edge exceeds the fee and the spread. That is a
new experiment. It is not a result of this repository.
