"""Walk-forward evaluation: train on earlier days, score the next day.

The pinned sample is 12 separate UTC days, one month apart. Fold k trains on every pinned
day before test day k, and scores only that test day. January is never a test day, because
there is no earlier pinned day to train on.

The scaler and the model see only the training days. The majority-class baseline is also
chosen from the training labels, then applied to the test day. Choosing the majority class
from the test day would use the answer key.

Out-of-sample predictions are concatenated across folds before the pooled accuracy and AUC
are computed. Averaging the per-day accuracies would weight a short day and a long day
equally; here the days are almost the same length, but the pooled figure is the one to quote.
"""

import argparse
import datetime as dt
import json
from pathlib import Path

import mlflow
import numpy as np
import polars as pl

from mlsignal.data.download import DEFAULT_DATA_DIR
from mlsignal.data.manifest import DATASET_VERSION, PINNED_DAYS
from mlsignal.dataset import labelled_features, matrix
from mlsignal.models import fit_logistic, fit_mlp, score

DEFAULT_TRACKING = Path("mlflow.db")
PREDICTION_DIR = Path("data/oos")


def folds(days: tuple[dt.date, ...] = PINNED_DAYS) -> list[tuple[list[dt.date], dt.date]]:
    """Expanding windows. Each test day is strictly after every training day."""
    ordered = list(days)
    return [(ordered[:i], ordered[i]) for i in range(1, len(ordered))]


def majority_class(y_train: np.ndarray) -> int:
    counts = np.bincount(y_train, minlength=3)
    return int(counts.argmax())


def majority_accuracy(y_train: np.ndarray, y_test: np.ndarray) -> float:
    return float((y_test == majority_class(y_train)).mean())


def run_walk_forward(
    data_dir: Path = DEFAULT_DATA_DIR,
    prediction_dir: Path | None = PREDICTION_DIR,
) -> dict:
    """Fit both models on each expanding window and score the next day."""
    fold_rows = []
    pooled = {"logistic": {"y": [], "p": []}, "mlp": {"y": [], "p": []}}
    majority_correct = 0
    majority_total = 0

    for train_days, test_day in folds():
        train = pl.concat([labelled_features(day, data_dir) for day in train_days])
        test = labelled_features(test_day, data_dir)
        x_train, y_train = matrix(train)
        x_test, y_test = matrix(test)
        base = majority_accuracy(y_train, y_test)
        majority_correct += int((y_test == majority_class(y_train)).sum())
        majority_total += len(y_test)

        row = {
            "test_day": test_day.isoformat(),
            "train_days": [day.isoformat() for day in train_days],
            "train_rows": int(len(y_train)),
            "test_rows": int(len(y_test)),
            "majority_accuracy": base,
        }
        saved = test.select("decision_ts", "label", "bid_price_1", "ask_price_1", "mid")
        for fit in (fit_logistic, fit_mlp):
            model = fit(x_train, y_train)
            proba = model.probabilities(x_test)
            row[model.name] = score(y_test, proba)
            pooled[model.name]["y"].append(y_test)
            pooled[model.name]["p"].append(proba)
            saved = saved.with_columns(
                pl.Series(f"{model.name}_p_down", proba[:, 0]),
                pl.Series(f"{model.name}_p_flat", proba[:, 1]),
                pl.Series(f"{model.name}_p_up", proba[:, 2]),
            )
        if prediction_dir is not None:
            prediction_dir.mkdir(parents=True, exist_ok=True)
            saved.write_parquet(prediction_dir / f"{test_day.isoformat()}.parquet")
        fold_rows.append(row)
        print(
            f"{test_day.isoformat()}  logistic acc {row['logistic']['accuracy']:.6f}  "
            f"mlp acc {row['mlp']['accuracy']:.6f}  majority {base:.6f}",
            flush=True,
        )

    summary = {
        "dataset_version": DATASET_VERSION,
        "folds": fold_rows,
        "pooled": {},
        "majority_accuracy": majority_correct / majority_total,
        "test_rows": majority_total,
    }
    for name, parts in pooled.items():
        y = np.concatenate(parts["y"])
        proba = np.concatenate(parts["p"])
        summary["pooled"][name] = score(y, proba)
    return summary


def log_run(result: dict, tracking_db: Path = DEFAULT_TRACKING) -> None:
    mlflow.set_tracking_uri(f"sqlite:///{tracking_db.resolve()}")
    mlflow.set_experiment("m5-walk-forward")
    with mlflow.start_run(run_name="walk-forward"):
        mlflow.log_param("dataset_version", result["dataset_version"])
        mlflow.log_metric("test_rows", result["test_rows"])
        mlflow.log_metric("majority_accuracy", result["majority_accuracy"])
        for name, metrics in result["pooled"].items():
            mlflow.log_metric(f"{name}_accuracy", metrics["accuracy"])
            mlflow.log_metric(f"{name}_auc_ovr_macro", metrics["auc_ovr_macro"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Walk-forward scores for both models.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--tracking-db", type=Path, default=DEFAULT_TRACKING)
    parser.add_argument("--metrics-out", type=Path, default=None)
    parser.add_argument("--no-predictions", action="store_true")
    args = parser.parse_args()
    prediction_dir = None if args.no_predictions else PREDICTION_DIR
    result = run_walk_forward(args.data_dir, prediction_dir)
    log_run(result, args.tracking_db)
    print(
        json.dumps({k: result[k] for k in ("pooled", "majority_accuracy", "test_rows")}, indent=2)
    )
    if args.metrics_out is not None:
        args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
