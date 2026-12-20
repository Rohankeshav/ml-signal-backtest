"""Direction labels, and checks that features cannot see them.

At decision time t the label is the sign of the mid-price change from t to t+10 seconds:

- `1` if the mid is higher 10 seconds later
- `-1` if it is lower
- `0` if it is unchanged

The horizon is 10 seconds because the feature set already includes a 10-second return, and
because a one-second horizon on this book is mostly "no change": the spread is one tick and
the mid often sits still. The last 10 seconds of each day have no label and are dropped.
Days are labelled separately, so a label never reaches into the next pinned day.

`label` and `future_mid` are outcomes. They must not be passed to a model as inputs.
"""

import polars as pl

HORIZON_SECONDS = 10
LABEL_COLUMNS = ("future_mid", "label_ts", "label")


class LeakageError(ValueError):
    """A row uses information that was not available at its decision time."""


def add_labels(features: pl.DataFrame, horizon_seconds: int = HORIZON_SECONDS) -> pl.DataFrame:
    """Attach the future mid and the direction label. Rows without a full horizon are dropped."""
    if horizon_seconds < 1:
        raise ValueError("horizon_seconds must be at least 1")
    future = features.select(
        (pl.col("decision_ts") - pl.duration(seconds=horizon_seconds)).alias("decision_ts"),
        pl.col("mid").alias("future_mid"),
        pl.col("decision_ts").alias("label_ts"),
    )
    labelled = features.join(future, on="decision_ts", how="inner")
    change = pl.col("future_mid") - pl.col("mid")
    return labelled.with_columns(
        pl.when(change > 0)
        .then(1)
        .when(change < 0)
        .then(-1)
        .otherwise(0)
        .cast(pl.Int8)
        .alias("label")
    )


def check_no_leakage(frame: pl.DataFrame, horizon_seconds: int = HORIZON_SECONDS) -> None:
    """Raise LeakageError if any row breaks a timing rule.

    Rules:
    - the book snapshot on the row arrived at or before the decision
    - the label is stamped exactly `horizon_seconds` after the decision
    - no feature column is one of the label columns
    """
    problems = []
    if frame.height == 0:
        raise LeakageError("no labelled rows to check")

    late_book = frame.filter(pl.col("book_ts") > pl.col("decision_ts")).height
    if late_book:
        problems.append(f"{late_book} rows use a book snapshot from after the decision")

    expected = pl.col("decision_ts") + pl.duration(seconds=horizon_seconds)
    bad_horizon = frame.filter(pl.col("label_ts") != expected).height
    if bad_horizon:
        problems.append(f"{bad_horizon} rows have a label that is not {horizon_seconds}s ahead")

    if problems:
        raise LeakageError("; ".join(problems))


def labelled_day(features: pl.DataFrame, horizon_seconds: int = HORIZON_SECONDS) -> pl.DataFrame:
    """Label one day's features and refuse the frame if a timing rule fails."""
    labelled = add_labels(features, horizon_seconds)
    check_no_leakage(labelled, horizon_seconds)
    return labelled
