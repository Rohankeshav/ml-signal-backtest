"""Load the pinned Tardis.dev files into typed, validated Polars DataFrames.

Book frame (one row per change in the top 5 levels), columns in this order:

    ts_exchange, ts_local,
    ask_price_1, ask_size_1, bid_price_1, bid_size_1, ... up to level 5

Trades frame (one row per trade):

    ts_exchange, ts_local, trade_id, side, price, size

Two timestamps, both UTC with microsecond precision:

- `ts_exchange`: when the exchange says the event happened.
- `ts_local`: when Tardis' collector received it. This is the earliest moment a trading system
  could have known about the event, so later milestones build features and labels on it.

Level 1 is the best price, as in LOBSTER. `side` is the aggressor (taker) side: "buy" means a
buyer crossed the spread and lifted the ask.

Rows keep the file order, which Tardis documents as the capture order. The loader checks that
both timestamps never go backwards, so "row order" and "time order" agree.
"""

import datetime as dt
from pathlib import Path

import polars as pl

from mlsignal.data.download import DEFAULT_DATA_DIR, ChecksumMismatchError, is_verified
from mlsignal.data.manifest import EXCHANGE, SYMBOL, DataType, find_pinned

BOOK_LEVELS = 5
SIDES = ("buy", "sell")
Side = pl.Enum(list(SIDES))


class DataValidationError(ValueError):
    """A file parsed, but its contents break an invariant the rest of the project relies on."""


def _book_column_map() -> dict[str, str]:
    """Tardis column name -> our column name, in Tardis' column order."""
    mapping = {"timestamp": "ts_exchange", "local_timestamp": "ts_local"}
    for i in range(BOOK_LEVELS):
        level = i + 1
        mapping[f"asks[{i}].price"] = f"ask_price_{level}"
        mapping[f"asks[{i}].amount"] = f"ask_size_{level}"
        mapping[f"bids[{i}].price"] = f"bid_price_{level}"
        mapping[f"bids[{i}].amount"] = f"bid_size_{level}"
    return mapping


BOOK_COLUMNS = _book_column_map()
TRADE_COLUMNS = {
    "timestamp": "ts_exchange",
    "local_timestamp": "ts_local",
    "id": "trade_id",
    "side": "side",
    "price": "price",
    "amount": "size",
}
EXPECTED_BOOK_HEADER = ["exchange", "symbol", *BOOK_COLUMNS]
EXPECTED_TRADE_HEADER = ["exchange", "symbol", *TRADE_COLUMNS]


def _read_tardis_csv(path: Path, expected_header: list[str], dtypes: dict) -> pl.DataFrame:
    """Read one Tardis CSV (plain or .gz) and check the header is exactly what we expect.

    The header is checked by name and position, so a renamed or reordered column fails here
    instead of quietly landing in the wrong field.
    """
    df = pl.read_csv(path, schema_overrides=dtypes)
    if df.columns != expected_header:
        raise DataValidationError(
            f"{path}: unexpected columns.\n  got:      {df.columns}\n  expected: {expected_header}"
        )
    problems = []
    for column, expected in (("exchange", EXCHANGE), ("symbol", SYMBOL)):
        found = df.get_column(column).unique().to_list()
        if found != [expected]:
            problems.append(f"column {column!r} should only contain {expected!r}, found {found}")
    if problems:
        raise DataValidationError(f"{path}: " + "; ".join(problems))
    return df.drop("exchange", "symbol")


def _to_utc(column: str) -> pl.Expr:
    """Tardis timestamps are integer microseconds since the Unix epoch, in UTC."""
    return pl.from_epoch(column, time_unit="us").dt.replace_time_zone("UTC")


def read_book_csv(path: Path, validate: bool = True) -> pl.DataFrame:
    """Parse a Tardis `book_snapshot_5` file into the book frame described in the module doc."""
    dtypes = {name: pl.Float64 for name in BOOK_COLUMNS} | {
        "timestamp": pl.Int64,
        "local_timestamp": pl.Int64,
    }
    df = (
        _read_tardis_csv(Path(path), EXPECTED_BOOK_HEADER, dtypes)
        .rename(BOOK_COLUMNS)
        .with_columns(_to_utc("ts_exchange"), _to_utc("ts_local"))
    )
    if validate:
        _raise_if_invalid(path, validate_book(df))
    return df


def read_trades_csv(path: Path, validate: bool = True) -> pl.DataFrame:
    """Parse a Tardis `trades` file into the trades frame described in the module doc."""
    dtypes = {
        "timestamp": pl.Int64,
        "local_timestamp": pl.Int64,
        "id": pl.Int64,
        "side": pl.String,
        "price": pl.Float64,
        "amount": pl.Float64,
    }
    df = (
        _read_tardis_csv(Path(path), EXPECTED_TRADE_HEADER, dtypes)
        .rename(TRADE_COLUMNS)
        .with_columns(_to_utc("ts_exchange"), _to_utc("ts_local"))
    )
    if validate:
        _raise_if_invalid(path, validate_trades(df))
    # Only cast after validation: an unknown side would make the cast itself fail with a less
    # helpful message.
    return df.with_columns(pl.col("side").cast(Side))


def _count(df: pl.DataFrame, condition: pl.Expr) -> int:
    return int(df.select(condition.sum()).item())


def _common_issues(df: pl.DataFrame) -> list[str]:
    """Checks shared by both frames: non-empty, no nulls, timestamps never go backwards."""
    if df.height == 0:
        return ["file has no rows"]
    issues = []
    null_columns = [name for name, n in zip(df.columns, df.null_count().row(0), strict=True) if n]
    if null_columns:
        issues.append(f"null values in {null_columns}")
    for column in ("ts_exchange", "ts_local"):
        backwards = _count(df, pl.col(column).diff() < pl.duration(microseconds=0))
        if backwards:
            issues.append(f"{backwards} rows where {column} goes backwards")
    return issues


def validate_book(df: pl.DataFrame) -> list[str]:
    """Return every broken book invariant (empty list = valid)."""
    issues = _common_issues(df)
    if df.height == 0:
        return issues

    value_columns = [c for c in df.columns if c.startswith(("ask_", "bid_"))]
    non_positive = _count(df, pl.any_horizontal(pl.col(c) <= 0 for c in value_columns))
    if non_positive:
        issues.append(f"{non_positive} rows with a price or size <= 0")

    # A locked (bid == ask) or crossed (bid > ask) book can't persist on a working exchange,
    # and it would make the spread zero or negative.
    crossed = _count(df, pl.col("bid_price_1") >= pl.col("ask_price_1"))
    if crossed:
        issues.append(f"{crossed} rows where best bid >= best ask (crossed or locked book)")

    # Level 1 is the best price: asks must rise and bids must fall as the level number grows.
    for level in range(1, BOOK_LEVELS):
        nxt = level + 1
        bad_asks = _count(df, pl.col(f"ask_price_{level}") >= pl.col(f"ask_price_{nxt}"))
        bad_bids = _count(df, pl.col(f"bid_price_{level}") <= pl.col(f"bid_price_{nxt}"))
        if bad_asks:
            issues.append(f"{bad_asks} rows where ask_price_{level} >= ask_price_{nxt}")
        if bad_bids:
            issues.append(f"{bad_bids} rows where bid_price_{level} <= bid_price_{nxt}")
    return issues


def validate_trades(df: pl.DataFrame) -> list[str]:
    """Return every broken trades invariant (empty list = valid).

    Gaps in `trade_id` are *not* an error: they are real (the feed missed some trades) and are
    reported by `mlsignal-data-summary` instead. Duplicate ids are an error.
    """
    issues = _common_issues(df)
    if df.height == 0:
        return issues

    unknown_sides = df.filter(~pl.col("side").is_in(SIDES)).get_column("side").unique().to_list()
    if unknown_sides:
        issues.append(f"unknown side values {unknown_sides}; expected {list(SIDES)}")
    non_positive = _count(df, (pl.col("price") <= 0) | (pl.col("size") <= 0))
    if non_positive:
        issues.append(f"{non_positive} rows with price or size <= 0")
    duplicates = _count(df, pl.col("trade_id").is_duplicated())
    if duplicates:
        issues.append(f"{duplicates} rows share a trade_id with another row")
    return issues


def _raise_if_invalid(path: Path, issues: list[str]) -> None:
    if issues:
        raise DataValidationError(f"{path} failed validation:\n  - " + "\n  - ".join(issues))


def pinned_path(data_type: DataType, day: dt.date, data_dir: Path = DEFAULT_DATA_DIR) -> Path:
    """Local path of a pinned file, after checking it exists and matches its SHA-256."""
    pinned = find_pinned(data_type, day)
    path = Path(data_dir) / pinned.relative_path
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `uv run mlsignal-download --days {day.isoformat()}` first."
        )
    if not is_verified(path, pinned):
        raise ChecksumMismatchError(
            f"{path} does not match the pinned size/SHA-256. "
            f"Re-run `uv run mlsignal-download --days {day.isoformat()}` to fetch it again."
        )
    return path


def load_book(day: dt.date, data_dir: Path = DEFAULT_DATA_DIR) -> pl.DataFrame:
    """The validated top-5 book for one pinned day."""
    return read_book_csv(pinned_path("book_snapshot_5", day, data_dir))


def load_trades(day: dt.date, data_dir: Path = DEFAULT_DATA_DIR) -> pl.DataFrame:
    """The validated trades for one pinned day."""
    return read_trades_csv(pinned_path("trades", day, data_dir))
