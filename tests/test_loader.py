import datetime as dt

import polars as pl
import pytest

from mlsignal.data.loader import (
    DataValidationError,
    read_book_csv,
    read_trades_csv,
)


def test_book_schema_and_first_row(book_csv):
    book = read_book_csv(book_csv)
    assert book.height == 5
    assert book.columns[:2] == ["ts_exchange", "ts_local"]
    assert book.columns[2:6] == ["ask_price_1", "ask_size_1", "bid_price_1", "bid_size_1"]
    assert book.schema["ts_local"] == pl.Datetime("us", "UTC")
    first = book.row(0, named=True)
    assert first["ask_price_1"] == 100.02
    assert first["bid_price_1"] == 100.00
    assert first["ts_exchange"] == dt.datetime(2024, 3, 1, 0, 0, 0, 218000, tzinfo=dt.UTC)
    assert first["ts_local"] > first["ts_exchange"]


def test_trades_schema_side_enum_and_gap_is_allowed(trades_csv):
    trades = read_trades_csv(trades_csv)
    assert trades.columns == ["ts_exchange", "ts_local", "trade_id", "side", "price", "size"]
    assert trades.schema["side"] == pl.Enum(["buy", "sell"])
    # Fixture skips id 1005 on purpose: a missing id is reported later, not rejected here.
    assert trades.get_column("trade_id").to_list() == [1001, 1002, 1003, 1004, 1006]
    assert trades.filter(pl.col("side") == "buy").height == 3


def test_unexpected_header_is_rejected(tmp_path, book_csv):
    broken = tmp_path / "book.csv"
    text = book_csv.read_text().replace("asks[0].price", "ask_price", 1)
    broken.write_text(text)
    with pytest.raises(DataValidationError, match="unexpected columns"):
        read_book_csv(broken)


def test_wrong_symbol_is_rejected(tmp_path, trades_csv):
    broken = tmp_path / "trades.csv"
    broken.write_text(trades_csv.read_text().replace("ETHUSDT", "BTCUSDT"))
    with pytest.raises(DataValidationError, match="symbol"):
        read_trades_csv(broken)


def _rewrite(src, dest, mutate):
    lines = src.read_text().splitlines()
    header, rows = lines[0], [line.split(",") for line in lines[1:]]
    mutate(rows)
    dest.write_text(header + "\n" + "\n".join(",".join(row) for row in rows) + "\n")


def test_crossed_book_is_rejected(tmp_path, book_csv):
    broken = tmp_path / "book.csv"

    def cross(rows):
        # bid_price_1 is column index 6 in the Tardis layout.
        rows[0][6] = "100.05"

    _rewrite(book_csv, broken, cross)
    with pytest.raises(DataValidationError, match="crossed or locked"):
        read_book_csv(broken)


def test_timestamp_going_backwards_is_rejected(tmp_path, trades_csv):
    broken = tmp_path / "trades.csv"

    def swap(rows):
        rows[1], rows[2] = rows[2], rows[1]

    _rewrite(trades_csv, broken, swap)
    with pytest.raises(DataValidationError, match="goes backwards"):
        read_trades_csv(broken)


def test_unknown_trade_side_is_rejected(tmp_path, trades_csv):
    broken = tmp_path / "trades.csv"
    broken.write_text(trades_csv.read_text().replace(",buy,", ",hold,", 1))
    with pytest.raises(DataValidationError, match="unknown side"):
        read_trades_csv(broken)


def test_duplicate_trade_id_is_rejected(tmp_path, trades_csv):
    broken = tmp_path / "trades.csv"

    def dup(rows):
        rows[1][4] = rows[0][4]

    _rewrite(trades_csv, broken, dup)
    with pytest.raises(DataValidationError, match="trade_id"):
        read_trades_csv(broken)


def test_validate_false_skips_checks(tmp_path, book_csv):
    broken = tmp_path / "book.csv"

    def cross(rows):
        rows[0][6] = "100.05"

    _rewrite(book_csv, broken, cross)
    book = read_book_csv(broken, validate=False)
    assert book.height == 5
