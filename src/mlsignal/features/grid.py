"""Put book snapshots and trades onto a one-second clock.

A model cannot score 16 million book updates a day in an interview-sized backtest, and a
one-second decision clock is short enough for the direction task and long enough that the
features are stable. Every grid row is stamped with `decision_ts`, an exact UTC second.

The book columns on that row come from the last snapshot whose `ts_local` is less than or
equal to `decision_ts`. A snapshot that arrives later is invisible. Trades are bucketed the
same way: a trade belongs to the first whole second that is greater than or equal to its
`ts_local`, so a trade at 12:00:00.400 is not visible to the 12:00:00 decision.
"""

import polars as pl

GRID_EVERY = "1s"


def second_grid(book: pl.DataFrame) -> pl.DataFrame:
    """Whole seconds from the first book snapshot through the last one, inclusive.

    The first second is the ceiling of the first `ts_local`, so the opening decision never
    happens before any book has arrived. The last second is the floor of the last `ts_local`.
    """
    if book.height == 0:
        raise ValueError("cannot build a grid from an empty book")
    start = book.get_column("ts_local").min()
    end = book.get_column("ts_local").max()
    # polars truncate then add one second is the ceiling, except when the timestamp is exact.
    start_second = pl.select(pl.lit(start).dt.truncate("1s")).item()
    if start_second < start:
        start_second = pl.select(pl.lit(start_second).dt.offset_by("1s")).item()
    end_second = pl.select(pl.lit(end).dt.truncate("1s")).item()
    if start_second > end_second:
        raise ValueError("book span is shorter than one second")
    stamps = pl.datetime_range(start_second, end_second, GRID_EVERY, eager=True, time_unit="us")
    return pl.DataFrame({"decision_ts": stamps}).with_columns(
        pl.col("decision_ts").dt.replace_time_zone("UTC")
    )


def book_on_grid(book: pl.DataFrame, grid: pl.DataFrame) -> pl.DataFrame:
    """Last book snapshot at or before each decision time.

    `join_asof` with strategy "backward" is exactly that rule. Rows are sorted first because
    join_asof requires it. The book's own `ts_local` is kept as `book_ts` so a later check can
    assert `book_ts <= decision_ts`.
    """
    quotes = book.sort("ts_local").rename({"ts_local": "book_ts"})
    return grid.sort("decision_ts").join_asof(
        quotes,
        left_on="decision_ts",
        right_on="book_ts",
        strategy="backward",
    )


def trade_second(trades: pl.DataFrame) -> pl.Expr:
    """The decision second that is allowed to see this trade.

    A trade stamped exactly on a whole second is visible to that second's decision. Any
    later microsecond belongs to the next decision.
    """
    truncated = pl.col("ts_local").dt.truncate("1s")
    return (
        pl.when(pl.col("ts_local") == truncated)
        .then(truncated)
        .otherwise(truncated.dt.offset_by("1s"))
        .alias("decision_ts")
    )
