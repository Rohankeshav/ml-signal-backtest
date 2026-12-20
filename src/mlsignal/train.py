"""Train both models on a development split and log the run to MLflow.

This is not the walk-forward result. Training days are 2024-01-01 through 2024-06-01, and
the development day is 2024-07-01. Later pinned days stay unused until M5, so this split
cannot quietly become the reported score.

Usage:
    uv run mlsignal-train
"""

import argparse
import datetime as dt
import json
from pathlib import Path

import mlflow

from mlsignal.data.download import DEFAULT_DATA_DIR
from mlsignal.data.manifest import DATASET_VERSION
from mlsignal.dataset import load_days, matrix
from mlsignal.features.build import FEATURE_COLUMNS
from mlsignal.labels import HORIZON_SECONDS
from mlsignal.models import EPOCHS, HIDDEN_UNITS, SEED, fit_logistic, fit_mlp, score

TRAIN_DAYS = [dt.date(2024, month, 1) for month in range(1, 7)]
DEV_DAY = dt.date(2024, 7, 1)
# MLflow 3 refuses the old ./mlruns file store unless asked. SQLite is the supported local store.
DEFAULT_TRACKING = Path("mlflow.db")


def train_and_score(data_dir: Path = DEFAULT_DATA_DIR) -> dict:
    train = load_days(TRAIN_DAYS, data_dir)
    dev = load_days([DEV_DAY], data_dir)
    x_train, y_train = matrix(train)
    x_dev, y_dev = matrix(dev)

    results = {}
    for fit in (fit_logistic, fit_mlp):
        model = fit(x_train, y_train)
        results[model.name] = {
            "train": score(y_train, model.probabilities(x_train)),
            "dev": score(y_dev, model.probabilities(x_dev)),
        }
    return {
        "dataset_version": DATASET_VERSION,
        "train_days": [day.isoformat() for day in TRAIN_DAYS],
        "dev_day": DEV_DAY.isoformat(),
        "train_rows": int(len(y_train)),
        "dev_rows": int(len(y_dev)),
        "models": results,
    }


def log_run(result: dict, tracking_db: Path = DEFAULT_TRACKING) -> None:
    mlflow.set_tracking_uri(f"sqlite:///{tracking_db.resolve()}")
    mlflow.set_experiment("m4-development-split")
    for name, metrics in result["models"].items():
        with mlflow.start_run(run_name=name):
            mlflow.log_params(
                {
                    "model": name,
                    "dataset_version": result["dataset_version"],
                    "train_days": ",".join(result["train_days"]),
                    "dev_day": result["dev_day"],
                    "horizon_seconds": HORIZON_SECONDS,
                    "seed": SEED,
                    "features": ",".join(FEATURE_COLUMNS),
                    "hidden_units": HIDDEN_UNITS if name == "mlp" else 0,
                    "epochs": EPOCHS if name == "mlp" else 0,
                }
            )
            mlflow.log_metric("train_rows", result["train_rows"])
            mlflow.log_metric("dev_rows", result["dev_rows"])
            for split, values in metrics.items():
                for metric, value in values.items():
                    mlflow.log_metric(f"{split}_{metric}", value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the M4 models on the development split.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--tracking-db", type=Path, default=DEFAULT_TRACKING)
    parser.add_argument("--metrics-out", type=Path, default=None)
    args = parser.parse_args()
    result = train_and_score(args.data_dir)
    log_run(result, args.tracking_db)
    print(json.dumps(result, indent=2))
    if args.metrics_out is not None:
        args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
