import datetime as dt

import polars as pl
import pytest

from mlsignal.features.build import FEATURE_COLUMNS, add_book_features, build_features
from mlsignal.features.grid import second_grid, trade_second


def _ts(second: int, micro: int = 0) -> dt.datetime:
    return dt.datetime(2024, 3, 1, 0, 0, second, micro, tzinfo=dt.UTC)


def _book_row(second: int, micro: int, bid: float, ask: float, bid_size: float, ask_size: float):
    row = {
        "ts_exchange": _ts(second, micro),
        "ts_local": _ts(second, micro),
        "bid_price_1": bid,
        "ask_price_1": ask,
        "bid_size_1": bid_size,
        "ask_size_1": ask_size,
    }
    for level in range(2, 6):
        row[f"bid_price_{level}"] = bid - 0.01 * (level - 1)
        row[f"ask_price_{level}"] = ask + 0.01 * (level - 1)
        row[f"bid_size_{level}"] = 1.0
        row[f"ask_size_{level}"] = 1.0
    return row


def _trades(rows: list[tuple]) -> pl.DataFrame:
    schema = {
        "ts_exchange": pl.Datetime("us", "UTC"),
        "ts_local": pl.Datetime("us", "UTC"),
        "trade_id": pl.Int64,
        "side": pl.Enum(["buy", "sell"]),
        "price": pl.Float64,
        "size": pl.Float64,
    }
    if not rows:
        return pl.DataFrame(schema=schema)
    return pl.DataFrame(
        {
            "ts_exchange": [r[0] for r in rows],
            "ts_local": [r[0] for r in rows],
            "trade_id": list(range(1, len(rows) + 1)),
            "side": [r[1] for r in rows],
            "price": [r[2] for r in rows],
            "size": [r[3] for r in rows],
        },
        schema=schema,
    )


def test_imbalance_and_microprice_on_one_snapshot():
    book = pl.DataFrame([_book_row(0, 0, bid=100.0, ask=100.02, bid_size=3.0, ask_size=1.0)])
    featured = add_book_features(book)
    row = featured.row(0, named=True)
    assert row["mid"] == pytest.approx(100.01)
    assert row["spread"] == pytest.approx(0.02)
    assert row["imbalance_1"] == pytest.approx((3.0 - 1.0) / 4.0)
    # microprice = (ask * bid_size + bid * ask_size) / (bid_size + ask_size)
    assert row["microprice"] == pytest.approx((100.02 * 3.0 + 100.0 * 1.0) / 4.0)
    assert row["micro_minus_mid"] > 0


def test_grid_uses_only_the_book_that_had_already_arrived():
    # Snapshot at 0.0s, then a new touch at 1.4s. The 1.0s decision must still see the first.
    book = pl.DataFrame(
        [
            _book_row(0, 0, 100.0, 100.02, 1.0, 1.0),
            _book_row(1, 400_000, 100.10, 100.12, 1.0, 1.0),
            _book_row(2, 0, 100.10, 100.12, 1.0, 1.0),
        ]
    )
    trades = _trades([])
    features = build_features(book, trades)
    at_one = features.filter(pl.col("decision_ts") == _ts(1)).row(0, named=True)
    at_two = features.filter(pl.col("decision_ts") == _ts(2)).row(0, named=True)
    assert at_one["bid_price_1"] == 100.0
    assert at_one["book_ts"] <= at_one["decision_ts"]
    assert at_two["bid_price_1"] == 100.10


def test_trade_after_the_decision_second_is_not_counted_yet():
    book = pl.DataFrame(
        [
            _book_row(0, 0, 100.0, 100.02, 1.0, 1.0),
            _book_row(2, 0, 100.0, 100.02, 1.0, 1.0),
        ]
    )
    # 0.4s is after the 0s decision and at or before the 1s decision.
    trades = _trades([(_ts(0, 400_000), "buy", 100.02, 2.0)])
    features = build_features(book, trades)
    at_zero = features.filter(pl.col("decision_ts") == _ts(0)).row(0, named=True)
    at_one = features.filter(pl.col("decision_ts") == _ts(1)).row(0, named=True)
    assert at_zero["trade_count_1s"] == 0
    assert at_one["trade_count_1s"] == 1
    assert at_one["signed_volume_1s"] == pytest.approx(2.0)


def test_return_uses_the_earlier_mid():
    rows = [_book_row(s, 0, 100.0 + s, 100.02 + s, 1.0, 1.0) for s in range(0, 12)]
    features = build_features(pl.DataFrame(rows), _trades([]))
    at_one = features.filter(pl.col("decision_ts") == _ts(1)).row(0, named=True)
    # mid rises by 1.0 each second, from 100.01 to 101.01
    assert at_one["ret_1s"] == pytest.approx(101.01 / 100.01 - 1)
    assert features.filter(pl.col("decision_ts") == _ts(0)).row(0, named=True)["ret_1s"] is None


def test_feature_columns_are_present_after_warmup():
    rows = [_book_row(s, 0, 100.0, 100.02, 1.0, 1.0) for s in range(0, 40)]
    features = build_features(pl.DataFrame(rows), _trades([]))
    ready = features.drop_nulls(FEATURE_COLUMNS)
    assert ready.height > 0
    assert ready.get_column("vol_30s").null_count() == 0


def test_empty_book_is_rejected():
    book = pl.DataFrame(schema={"ts_local": pl.Datetime("us", "UTC")})
    with pytest.raises(ValueError, match="empty book"):
        second_grid(book)


def test_trade_exactly_on_the_second_is_visible_then():
    trades = _trades([(_ts(5), "sell", 100.0, 1.0)])
    stamped = trades.with_columns(trade_second(trades))
    assert stamped.row(0, named=True)["decision_ts"] == _ts(5)
