# M3 walkthrough: labels and leakage checks

M3 says what the model is asked to predict, and it refuses a frame whose timing is wrong.

## Label

At decision second `t`, look up the mid at `t + 10 seconds` on the same day.

- `label = 1` if that mid is higher
- `label = -1` if it is lower
- `label = 0` if it is unchanged

The lookup is a join on the timestamp, not a row shift, so a missing second cannot silently
pair `t` with the wrong future row. The last 10 seconds of the day have no label and are
dropped. A label never uses the next pinned day: the days are a month apart.

`future_mid`, `label_ts`, and `label` are outcomes. M4 must not use them as inputs.

## Leakage checks

`check_no_leakage` raises if:

- any `book_ts` is after `decision_ts`
- any `label_ts` is not exactly 10 seconds after `decision_ts`

M2 already builds features from the past. These checks are the assertion that the labelled
frame still obeys that rule before a model sees it. Tests also feed the checker a book
timestamp from the future and a label that is only 3 seconds ahead, and both are rejected.

Rows with a null feature, including the 30-second volatility warmup, are dropped before
labelling.

## Measured class balance

`uv run mlsignal-labels` on the 12 pinned days, after the leakage checks passed:

- 1,036,297 labelled seconds
- down 464,596 (44.83%)
- flat 107,017 (10.33%)
- up 464,684 (44.84%)

The flat share is not stable across days. It is 2.48% on 2024-05-01 and 24.68% on
2024-06-01. Always predicting "down", the largest class, would be right on 44.83% of these
rows. That is the accuracy baseline for the three-class task.

## Run

```bash
uv run mlsignal-labels --days 2024-03-01
uv run pytest tests/test_labels.py
```
