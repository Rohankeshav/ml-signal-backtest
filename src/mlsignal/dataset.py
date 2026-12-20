"""Turn pinned days into labelled feature matrices.

A day is loaded, featurised, stripped of rows whose feature window is incomplete, labelled,
and checked for leakage. The model matrix uses `FEATURE_COLUMNS` only. Label columns and
quote columns stay out of it.
"""

import datetime as dt
from pathlib import Path

import numpy as np
import polars as pl

from mlsignal.data.download import DEFAULT_DATA_DIR
from mlsignal.features.build import FEATURE_COLUMNS, features_for_day
from mlsignal.labels import labelled_day

# sklearn and torch want class ids 0, 1, 2. The stored label stays -1, 0, 1.
CLASS_IDS = {-1: 0, 0: 1, 1: 2}
CLASS_NAMES = ("down", "flat", "up")


def labelled_features(day: dt.date, data_dir: Path = DEFAULT_DATA_DIR) -> pl.DataFrame:
    features = features_for_day(day, data_dir).drop_nulls(FEATURE_COLUMNS)
    return labelled_day(features)


def matrix(frame: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Feature matrix and class ids for a labelled frame."""
    x = frame.select(FEATURE_COLUMNS).to_numpy().astype(np.float64)
    y = np.array([CLASS_IDS[int(label)] for label in frame.get_column("label")], dtype=np.int64)
    return x, y


def load_days(days: list[dt.date], data_dir: Path = DEFAULT_DATA_DIR) -> pl.DataFrame:
    """Concatenate labelled days, in the order given."""
    frames = [labelled_features(day, data_dir) for day in days]
    return pl.concat(frames, how="vertical")
