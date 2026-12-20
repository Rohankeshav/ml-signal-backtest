from mlsignal.data.loader import read_book_csv, read_trades_csv
from mlsignal.data.summary import summarize_book, summarize_trades


def test_book_summary_on_fixture(book_csv):
    stats = summarize_book(read_book_csv(book_csv))
    assert stats["book_rows"] == 5
    assert stats["spread_min"] == 0.01
    assert stats["spread_median"] == 0.02
    assert stats["mid_first"] == 100.01
    assert stats["unchanged_rows"] == 0


def test_trade_summary_counts_the_id_gap(trades_csv):
    stats = summarize_trades(read_trades_csv(trades_csv))
    assert stats["trades"] == 5
    assert stats["buy_pct"] == 60.0
    assert stats["volume_eth"] == 2.6
    assert stats["id_gaps"] == 1
    assert stats["missing_ids"] == 1
