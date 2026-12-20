import datetime as dt

import numpy as np

from mlsignal.data.manifest import PINNED_DAYS
from mlsignal.walkforward import folds, majority_accuracy, majority_class


def test_folds_train_only_on_earlier_days():
    windows = folds()
    assert len(windows) == len(PINNED_DAYS) - 1
    assert windows[0] == ([dt.date(2024, 1, 1)], dt.date(2024, 2, 1))
    train_days, test_day = windows[-1]
    assert test_day == dt.date(2024, 12, 1)
    assert train_days == list(PINNED_DAYS[:-1])
    for train, test in windows:
        assert all(day < test for day in train)
        assert test not in train


def test_majority_class_comes_from_training_labels():
    y_train = np.array([0, 0, 0, 1, 2])
    y_test = np.array([2, 2, 2, 2])
    assert majority_class(y_train) == 0
    # The test day is entirely class 2, but the baseline still predicts the training majority.
    assert majority_accuracy(y_train, y_test) == 0.0
