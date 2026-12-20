import datetime as dt

import polars as pl
import pytest

from mlsignal.labels import LeakageError, add_labels, check_no_leakage, labelled_day


def _ts(second: int) -> dt.datetime:
    return dt.datetime(2024, 3, 1, 0, 0, second, tzinfo=dt.UTC)


def _frame(mids: list[float]) -> pl.DataFrame:
    stamps = [_ts(i) for i in range(len(mids))]
    return pl.DataFrame(
        {
            "decision_ts": stamps,
            "book_ts": stamps,
            "mid": mids,
        }
    )


def test_label_is_the_sign_of_the_move_ten_seconds_later():
    # Mid rises at second 10, falls at second 11, and is flat at second 12.
    mids = [100.0] * 10 + [101.0, 99.0, 100.0] + [100.0] * 10
    labelled = add_labels(_frame(mids))
    by_second = {row["decision_ts"].second: row["label"] for row in labelled.iter_rows(named=True)}
    assert by_second[0] == 1
    assert by_second[1] == -1
    assert by_second[2] == 0
    # The last 10 seconds have no future mid inside the frame.
    assert labelled.height == len(mids) - 10


def test_label_does_not_use_a_mid_from_the_wrong_horizon():
    mids = [100.0 + i for i in range(15)]
    labelled = add_labels(_frame(mids), horizon_seconds=10)
    first = labelled.row(0, named=True)
    assert first["future_mid"] == 110.0
    assert first["label_ts"] == _ts(10)
    assert first["label"] == 1


def test_leakage_check_rejects_a_book_from_the_future():
    labelled = add_labels(_frame([100.0] * 12))
    leaked = labelled.with_columns(book_ts=pl.col("decision_ts") + pl.duration(seconds=1))
    with pytest.raises(LeakageError, match="after the decision"):
        check_no_leakage(leaked)


def test_leakage_check_rejects_a_short_horizon():
    labelled = add_labels(_frame([100.0] * 12))
    leaked = labelled.with_columns(label_ts=pl.col("decision_ts") + pl.duration(seconds=3))
    with pytest.raises(LeakageError, match="not 10s ahead"):
        check_no_leakage(leaked)


def test_labelled_day_accepts_a_causal_frame():
    labelled = labelled_day(_frame([100.0, 101.0] + [101.0] * 15))
    assert labelled.height == 7
    check_no_leakage(labelled)
