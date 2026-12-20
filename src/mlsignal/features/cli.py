"""Build features for pinned days and print a short summary.

Usage:
    uv run mlsignal-features --days 2024-03-01
"""

import argparse
import datetime as dt
from pathlib import Path

from mlsignal.data.download import DEFAULT_DATA_DIR
from mlsignal.data.manifest import PINNED_DAYS
from mlsignal.features.build import FEATURE_COLUMNS, features_for_day


def main() -> None:
    parser = argparse.ArgumentParser(description="Build one-second book and trade features.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--days", nargs="+", type=dt.date.fromisoformat, default=list(PINNED_DAYS))
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="optional directory for per-day Parquet files (git-ignored under data/)",
    )
    args = parser.parse_args()

    for day in args.days:
        frame = features_for_day(day, args.data_dir)
        ready = frame.drop_nulls(FEATURE_COLUMNS)
        print(
            f"{day.isoformat()}: {frame.height} seconds, "
            f"{ready.height} with a full feature window, "
            f"median spread {frame.get_column('spread').median():.4f} USDT"
        )
        if args.out_dir is not None:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            path = args.out_dir / f"{day.isoformat()}.parquet"
            frame.write_parquet(path)
            print(f"  wrote {path}")


if __name__ == "__main__":
    main()
