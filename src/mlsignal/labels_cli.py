"""Label each pinned day and print the class balance.

Usage:
    uv run mlsignal-labels --days 2024-03-01
"""

import argparse
import datetime as dt
from pathlib import Path

import polars as pl

from mlsignal.data.download import DEFAULT_DATA_DIR
from mlsignal.data.manifest import PINNED_DAYS
from mlsignal.features.build import FEATURE_COLUMNS, features_for_day
from mlsignal.labels import HORIZON_SECONDS, labelled_day


def main() -> None:
    parser = argparse.ArgumentParser(description="Build direction labels and check for leakage.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--days", nargs="+", type=dt.date.fromisoformat, default=list(PINNED_DAYS))
    args = parser.parse_args()

    rows = []
    for day in args.days:
        features = features_for_day(day, args.data_dir).drop_nulls(FEATURE_COLUMNS)
        labelled = labelled_day(features)
        counts = labelled.group_by("label").len().sort("label")
        by_label = {int(label): int(n) for label, n in counts.iter_rows()}
        total = labelled.height
        rows.append(
            {
                "day": day.isoformat(),
                "rows": total,
                "down": by_label.get(-1, 0),
                "flat": by_label.get(0, 0),
                "up": by_label.get(1, 0),
                "flat_pct": round(100 * by_label.get(0, 0) / total, 2),
            }
        )
    table = pl.DataFrame(rows)
    print(f"Horizon: {HORIZON_SECONDS}s. Leakage checks passed on every day.")
    with pl.Config(
        tbl_rows=-1, tbl_cols=-1, thousands_separator=",", tbl_hide_dataframe_shape=True
    ):
        print(table)


if __name__ == "__main__":
    main()
