"""Time the loop backtest against the vectorized backtest on the same predictions.

Usage:
    uv run mlsignal-benchmark
"""

import argparse
import json
import statistics
import time
from pathlib import Path

from mlsignal.backtest import (
    PREDICTION_DIR,
    backtest_day,
    backtest_day_vectorized,
    load_prediction_days,
    summarize,
)

REPEATS = 3


def _time(fn, repeats: int) -> list[float]:
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    return samples


def benchmark(prediction_dir: Path = PREDICTION_DIR, repeats: int = REPEATS) -> dict:
    days = load_prediction_days(prediction_dir)

    def run(fn) -> dict:
        return summarize([fn(day, "logistic", costed=True) for day in days])

    loop_times = _time(lambda: run(backtest_day), repeats)
    vector_times = _time(lambda: run(backtest_day_vectorized), repeats)
    loop_pnl = run(backtest_day)["pnl_usdt"]
    vector_pnl = run(backtest_day_vectorized)["pnl_usdt"]
    return {
        "model": "logistic",
        "costed": True,
        "days": len(days),
        "repeats": repeats,
        "loop_seconds": loop_times,
        "vectorized_seconds": vector_times,
        "loop_median_seconds": statistics.median(loop_times),
        "vectorized_median_seconds": statistics.median(vector_times),
        "loop_pnl_usdt": loop_pnl,
        "vectorized_pnl_usdt": vector_pnl,
        "pnl_difference_usdt": vector_pnl - loop_pnl,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare loop and vectorized backtest runtime.")
    parser.add_argument("--prediction-dir", type=Path, default=PREDICTION_DIR)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--metrics-out", type=Path, default=None)
    args = parser.parse_args()
    result = benchmark(args.prediction_dir, args.repeats)
    print(json.dumps(result, indent=2))
    if args.metrics_out is not None:
        args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
