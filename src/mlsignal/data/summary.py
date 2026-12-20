"""Print measured facts about each pinned day: sizes, spreads, gaps and feed latency.

Usage:
    uv run mlsignal-data-summary                      # every pinned day on disk
    uv run mlsignal-data-summary --days 2024-03-01 --markdown
"""

import argparse
import datetime as dt
from pathlib import Path

import polars as pl

from mlsignal.data.download import DEFAULT_DATA_DIR
from mlsignal.data.loader import BOOK_LEVELS, load_book, load_trades
from mlsignal.data.manifest import DATASET_VERSION, PINNED_DAYS


def summarize_book(book: pl.DataFrame) -> dict:
    """Spread, mid-price and update-rate facts for one day of book snapshots."""
    level_columns = [
        f"{side}_{field}_{level}"
        for level in range(1, BOOK_LEVELS + 1)
        for side in ("ask", "bid")
        for field in ("price", "size")
    ]
    stats = book.select(
        spread=pl.col("ask_price_1") - pl.col("bid_price_1"),
        mid=(pl.col("ask_price_1") + pl.col("bid_price_1")) / 2,
        gap_s=pl.col("ts_local").diff().dt.total_microseconds() / 1e6,
        lag_ms=(pl.col("ts_local") - pl.col("ts_exchange")).dt.total_microseconds() / 1e3,
        # Tardis writes a row when anything in its 5-level view changes; a row equal to the one
        # before it means the change happened outside what we keep (or only in time).
        unchanged=pl.all_horizontal(pl.col(c) == pl.col(c).shift(1) for c in level_columns),
    ).with_columns(spread_bps=pl.col("spread") / pl.col("mid") * 1e4)
    min_spread = stats.get_column("spread").min()
    return {
        "book_rows": book.height,
        "unchanged_rows": int(stats.get_column("unchanged").sum()),
        # 6 decimals: enough for a half-tick mid, and it drops float noise such as
        # 100.00999999999999 from (100.02 + 100.00) / 2.
        "mid_first": round(stats.get_column("mid").first(), 6),
        "mid_last": round(stats.get_column("mid").last(), 6),
        # Rounded to 1e-9: values are parsed from 2-decimal strings, so this only removes float
        # noise like 0.010000000000218279.
        "spread_min": round(min_spread, 9),
        "spread_median": round(stats.get_column("spread").median(), 9),
        "pct_at_min_spread": round(
            100 * float((stats.get_column("spread") <= min_spread + 1e-9).mean()), 2
        ),
        "spread_bps_median": round(stats.get_column("spread_bps").median(), 4),
        "max_gap_s": round(stats.get_column("gap_s").max(), 3),
        "lag_ms_median": round(stats.get_column("lag_ms").median(), 2),
        "lag_ms_p99": round(stats.get_column("lag_ms").quantile(0.99), 2),
    }


def summarize_trades(trades: pl.DataFrame) -> dict:
    """Volume, aggressor mix and missing-id facts for one day of trades."""
    id_steps = trades.get_column("trade_id").diff().drop_nulls()
    return {
        "trades": trades.height,
        "buy_pct": round(100 * float((trades.get_column("side") == "buy").mean()), 2),
        "volume_eth": round(trades.get_column("size").sum(), 3),
        # Consecutive ids should differ by exactly 1; a larger step means trades the feed missed.
        "id_gaps": int((id_steps > 1).sum()),
        "missing_ids": int((id_steps - 1).clip(lower_bound=0).sum()),
    }


def summarize_day(day: dt.date, data_dir: Path = DEFAULT_DATA_DIR) -> dict:
    book = load_book(day, data_dir)
    trades = load_trades(day, data_dir)
    return {"day": day.isoformat()} | summarize_book(book) | summarize_trades(trades)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize the pinned Tardis.dev data.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--days", nargs="+", type=dt.date.fromisoformat, default=PINNED_DAYS)
    parser.add_argument("--markdown", action="store_true", help="print a Markdown table")
    args = parser.parse_args()

    table = pl.DataFrame([summarize_day(day, args.data_dir) for day in args.days])
    print(f"Dataset version: {DATASET_VERSION}")
    with pl.Config(
        tbl_rows=-1,
        tbl_cols=-1,
        tbl_width_chars=400,
        tbl_hide_dataframe_shape=True,
        tbl_hide_column_data_types=True,
        tbl_formatting="MARKDOWN" if args.markdown else "UTF8_FULL_CONDENSED",
        thousands_separator=",",
        fmt_str_lengths=20,
    ):
        print(table)


if __name__ == "__main__":
    main()
