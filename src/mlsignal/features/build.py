"""Features from the one-second book and the trade tape.

Every column is a function of rows at or before `decision_ts`. Nothing here looks at a later
book or a later trade. Labels, which do look forward, live in M3.

Book features, computed on the snapshot carried onto the grid:

- `mid`: (best bid + best ask) / 2
- `spread`: best ask - best bid, in USDT
- `spread_bps`: spread / mid, in basis points
- `microprice`: size-weighted touch price. A heavy bid pulls it toward the ask.
- `micro_minus_mid`: microprice - mid. Positive means the bid side is heavier.
- `imbalance_1`: (bid size - ask size) / (bid size + ask size) at the touch, in [-1, 1]
- `imbalance_5`: the same ratio using the sum of sizes on levels 1 through 5

Path features, using only earlier grid rows of the same day:

- `ret_1s`, `ret_5s`, `ret_10s`: mid / mid_k_seconds_ago - 1
- `vol_30s`: sample standard deviation of `ret_1s` over the last 30 seconds

Trade features, using trades visible by `decision_ts`:

- `trade_count_1s`, `trade_count_10s`
- `signed_volume_1s`, `signed_volume_10s`: buy size minus sell size, in ETH
- `trade_imbalance_10s`: signed volume / total volume over 10 seconds, or 0 when no trade

The touch prices and sizes are kept on the row so the backtester can fill at the bid or the
ask without reloading the raw book. They are market state, not model inputs by themselves.
"""

import datetime as dt
from pathlib import Path

import polars as pl

from mlsignal.data.download import DEFAULT_DATA_DIR
from mlsignal.data.loader import BOOK_LEVELS, load_book, load_trades
from mlsignal.features.grid import book_on_grid, second_grid, trade_second

FEATURE_COLUMNS = (
    "mid",
    "spread",
    "spread_bps",
    "microprice",
    "micro_minus_mid",
    "imbalance_1",
    "imbalance_5",
    "ret_1s",
    "ret_5s",
    "ret_10s",
    "vol_30s",
    "trade_count_1s",
    "trade_count_10s",
    "signed_volume_1s",
    "signed_volume_10s",
    "trade_imbalance_10s",
)

# Columns the backtester needs in order to trade at the touch. Not fed to the model in M4.
QUOTE_COLUMNS = ("bid_price_1", "ask_price_1", "bid_size_1", "ask_size_1")


def _size_sum(side: str) -> pl.Expr:
    return pl.sum_horizontal(pl.col(f"{side}_size_{level}") for level in range(1, BOOK_LEVELS + 1))


def add_book_features(frame: pl.DataFrame) -> pl.DataFrame:
    """Add touch and depth features. `frame` must already hold the level columns."""
    bid_depth = _size_sum("bid")
    ask_depth = _size_sum("ask")
    touch = pl.col("bid_size_1") + pl.col("ask_size_1")
    mid = (pl.col("bid_price_1") + pl.col("ask_price_1")) / 2
    micro = (
        pl.col("ask_price_1") * pl.col("bid_size_1") + pl.col("bid_price_1") * pl.col("ask_size_1")
    ) / touch
    return frame.with_columns(
        mid=mid,
        spread=pl.col("ask_price_1") - pl.col("bid_price_1"),
        microprice=micro,
    ).with_columns(
        spread_bps=pl.col("spread") / pl.col("mid") * 1e4,
        micro_minus_mid=pl.col("microprice") - pl.col("mid"),
        imbalance_1=(pl.col("bid_size_1") - pl.col("ask_size_1")) / touch,
        imbalance_5=(bid_depth - ask_depth) / (bid_depth + ask_depth),
    )


def add_path_features(frame: pl.DataFrame) -> pl.DataFrame:
    """Add returns and volatility from earlier mids on the same one-second grid."""
    frame = frame.sort("decision_ts").with_columns(
        ret_1s=pl.col("mid") / pl.col("mid").shift(1) - 1,
        ret_5s=pl.col("mid") / pl.col("mid").shift(5) - 1,
        ret_10s=pl.col("mid") / pl.col("mid").shift(10) - 1,
    )
    # min_samples=30: the first 29 one-second returns are not a 30-second window.
    return frame.with_columns(vol_30s=pl.col("ret_1s").rolling_std(window_size=30, min_samples=30))


def add_trade_features(frame: pl.DataFrame, trades: pl.DataFrame) -> pl.DataFrame:
    """Join trade counts and signed volume that were visible by each decision time."""
    signed = (
        pl.when(pl.col("side") == "buy")
        .then(pl.col("size"))
        .otherwise(-pl.col("size"))
        .alias("signed")
    )
    if trades.height == 0:
        per_second = pl.DataFrame(
            schema={
                "decision_ts": frame.schema["decision_ts"],
                "trade_count_1s": pl.UInt32,
                "signed_volume_1s": pl.Float64,
                "volume_1s": pl.Float64,
            }
        )
    else:
        per_second = (
            trades.with_columns(trade_second(trades))
            .group_by("decision_ts")
            .agg(
                trade_count_1s=pl.len(),
                signed_volume_1s=signed.sum(),
                volume_1s=pl.col("size").sum(),
            )
        )
    joined = frame.join(per_second, on="decision_ts", how="left").with_columns(
        pl.col("trade_count_1s").fill_null(0),
        pl.col("signed_volume_1s").fill_null(0.0),
        pl.col("volume_1s").fill_null(0.0),
    )
    joined = joined.sort("decision_ts").with_columns(
        trade_count_10s=pl.col("trade_count_1s").rolling_sum(window_size=10, min_samples=1),
        signed_volume_10s=pl.col("signed_volume_1s").rolling_sum(window_size=10, min_samples=1),
        volume_10s=pl.col("volume_1s").rolling_sum(window_size=10, min_samples=1),
    )
    return joined.with_columns(
        trade_imbalance_10s=pl.when(pl.col("volume_10s") > 0)
        .then(pl.col("signed_volume_10s") / pl.col("volume_10s"))
        .otherwise(0.0)
    ).drop("volume_1s", "volume_10s")


def build_features(book: pl.DataFrame, trades: pl.DataFrame) -> pl.DataFrame:
    """One row per decision second, with book, path, and trade features."""
    grid = second_grid(book)
    sampled = book_on_grid(book, grid)
    # A decision before the first snapshot would have a null book. The grid starts at the
    # ceiling of the first snapshot, so this should not happen; drop any such row anyway.
    sampled = sampled.drop_nulls("book_ts")
    featured = add_trade_features(add_path_features(add_book_features(sampled)), trades)
    keep = ["decision_ts", "book_ts", *QUOTE_COLUMNS, *FEATURE_COLUMNS]
    return featured.select(keep)


def features_for_day(day: dt.date, data_dir: Path = DEFAULT_DATA_DIR) -> pl.DataFrame:
    """Load one pinned day and build its feature frame."""
    return build_features(load_book(day, data_dir), load_trades(day, data_dir))
