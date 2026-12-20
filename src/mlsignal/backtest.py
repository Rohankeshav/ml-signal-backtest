"""Event-driven backtest of the walk-forward predictions.

Rules, in the order a fill happens:

1. At decision second t the model sees only that row's features and emits a target position:
   +1 ETH if the predicted class is up, -1 ETH if it is down, 0 if it is flat.
2. The order is filled on the next second's quote. A buy lifts the ask. A sell hits the bid.
   Filling on the same quote the features were computed from would assume zero delay.
3. Each fill pays the Binance USD-M regular-user taker fee, 0.0500% of notional.
   Source: https://www.binance.com/en/fee/futureFee, checked for this project. The BNB
   discount is not applied.
4. The position is marked at the price it could exit at: a long at the bid, a short at the ask.
5. Each test day starts flat and is flattened on its last quote. The pinned days are a month
   apart, so carrying a position across them would invent an overnight hold.

Sharpe uses the per-second change in marked equity, divided by the first mid of the first
test day, times sqrt(seconds in a 365-day year). Crypto trades through the weekend, so the
year is 365 days rather than 252 sessions. Max drawdown is the largest peak-to-trough drop
of marked equity, in USDT. Turnover is traded notional divided by that same starting capital.

A second run with the fee set to zero and fills at the mid is reported beside the costed run,
so a loss can be read as "no gross edge" or "edge smaller than costs".
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import polars as pl

# Binance USD-M futures, regular user, taker. https://www.binance.com/en/fee/futureFee
TAKER_FEE = 0.0005
SECONDS_PER_YEAR = 365 * 24 * 60 * 60
PREDICTION_DIR = Path("data/oos")
MODELS = ("logistic", "mlp")


def target_position(p_down: float, p_flat: float, p_up: float) -> int:
    """+1, 0, or -1 from the most likely class. Ties break toward flat, then down."""
    best = max(p_down, p_flat, p_up)
    if p_flat == best:
        return 0
    if p_down == best:
        return -1
    return 1


def _fill_price(delta: int, bid: float, ask: float, mid: float, costed: bool) -> float:
    if not costed:
        return mid
    return ask if delta > 0 else bid


def backtest_day(frame: pl.DataFrame, model: str, costed: bool = True) -> dict:
    """Backtest one day. `frame` holds quotes and the model's class probabilities."""
    rows = frame.sort("decision_ts").to_dicts()
    if len(rows) < 2:
        raise ValueError("a backtest day needs at least two rows")

    position = 0
    cash = 0.0
    fees_paid = 0.0
    traded_notional = 0.0
    equity_curve = []
    fee_rate = TAKER_FEE if costed else 0.0

    def trade_to(target: int, bid: float, ask: float, mid: float) -> None:
        nonlocal position, cash, fees_paid, traded_notional
        delta = target - position
        if delta == 0:
            return
        price = _fill_price(delta, bid, ask, mid, costed)
        notional = abs(delta) * price
        fee = notional * fee_rate
        cash -= delta * price
        cash -= fee
        fees_paid += fee
        traded_notional += notional
        position = target

    def mark(bid: float, ask: float, mid: float) -> float:
        if not costed or position == 0:
            return cash + position * mid
        exit_price = bid if position > 0 else ask
        return cash + position * exit_price

    # Decide on row i, fill on row i+1. The decision on the last row is not filled, because
    # there is no later quote inside the day. The flatten below closes whatever is open.
    for current, nxt in zip(rows, rows[1:], strict=False):
        target = target_position(
            current[f"{model}_p_down"],
            current[f"{model}_p_flat"],
            current[f"{model}_p_up"],
        )
        trade_to(target, nxt["bid_price_1"], nxt["ask_price_1"], nxt["mid"])
        equity_curve.append(mark(nxt["bid_price_1"], nxt["ask_price_1"], nxt["mid"]))

    last = rows[-1]
    trade_to(0, last["bid_price_1"], last["ask_price_1"], last["mid"])
    equity_curve.append(mark(last["bid_price_1"], last["ask_price_1"], last["mid"]))

    return {
        # Start from flat equity so the opening spread and fee count as drawdown.
        "equity": [0.0, *equity_curve],
        "pnl": equity_curve[-1],
        "fees_paid": fees_paid,
        "traded_notional": traded_notional,
        "start_mid": rows[0]["mid"],
    }


def _targets(frame: pl.DataFrame, model: str) -> np.ndarray:
    """Same rule as `target_position`: a tie that includes flat is flat, otherwise down beats up."""
    proba = frame.select(f"{model}_p_down", f"{model}_p_flat", f"{model}_p_up").to_numpy()
    down, flat, up = proba[:, 0], proba[:, 1], proba[:, 2]
    return np.where(flat >= down, np.where(flat >= up, 0, 1), np.where(down >= up, -1, 1))


def backtest_day_vectorized(frame: pl.DataFrame, model: str, costed: bool = True) -> dict:
    """Same fills as `backtest_day`, with the cash and mark steps done on arrays."""
    frame = frame.sort("decision_ts")
    n = frame.height
    if n < 2:
        raise ValueError("a backtest day needs at least two rows")
    bid = frame.get_column("bid_price_1").to_numpy()
    ask = frame.get_column("ask_price_1").to_numpy()
    mid = frame.get_column("mid").to_numpy()
    decision = _targets(frame, model)

    # positions[k] is the position after event k.
    # Event 0 is the starting flat. Events 1..n-1 fill the decision from the previous row.
    # Event n flattens on the last quote.
    positions = np.zeros(n + 1, dtype=np.int64)
    positions[1:n] = decision[: n - 1]
    positions[n] = 0

    # Quote index for each event: event 0 is unused, event k for k=1..n-1 uses row k,
    # and the flatten uses the last row.
    quote_index = np.minimum(np.arange(n + 1), n - 1)
    bid_e = bid[quote_index]
    ask_e = ask[quote_index]
    mid_e = mid[quote_index]

    delta = np.diff(positions, prepend=0)
    if costed:
        price = np.where(delta > 0, ask_e, np.where(delta < 0, bid_e, mid_e))
        fee_rate = TAKER_FEE
    else:
        price = mid_e
        fee_rate = 0.0
    traded = np.abs(delta) * price
    fees = traded * fee_rate
    cash = np.cumsum(-delta * price - fees)
    if costed:
        exit_price = np.where(positions > 0, bid_e, np.where(positions < 0, ask_e, mid_e))
    else:
        exit_price = mid_e
    equity = cash + positions * exit_price
    equity[0] = 0.0
    return {
        "equity": equity.tolist(),
        "pnl": float(equity[-1]),
        "fees_paid": float(fees.sum()),
        "traded_notional": float(traded.sum()),
        "start_mid": float(mid[0]),
    }


def summarize(day_results: list[dict]) -> dict:
    """Pool day results into PnL, Sharpe, max drawdown, and turnover."""
    equity = []
    offset = 0.0
    for day in day_results:
        for value in day["equity"]:
            equity.append(offset + value)
        offset += day["pnl"]

    capital = day_results[0]["start_mid"]
    changes = [equity[0]] + [equity[i] - equity[i - 1] for i in range(1, len(equity))]
    returns = [change / capital for change in changes]
    mean = sum(returns) / len(returns)
    variance = sum((r - mean) ** 2 for r in returns) / (len(returns) - 1)
    std = math.sqrt(variance)
    sharpe = 0.0 if std == 0 else (mean / std) * math.sqrt(SECONDS_PER_YEAR)

    peak = equity[0]
    max_drawdown = 0.0
    for value in equity:
        peak = max(peak, value)
        max_drawdown = max(max_drawdown, peak - value)

    traded = sum(day["traded_notional"] for day in day_results)
    return {
        "pnl_usdt": equity[-1],
        "fees_usdt": sum(day["fees_paid"] for day in day_results),
        "sharpe": sharpe,
        "max_drawdown_usdt": max_drawdown,
        "traded_notional_usdt": traded,
        "turnover": traded / capital,
        "capital_usdt": capital,
        "seconds": len(equity),
    }


def load_prediction_days(prediction_dir: Path = PREDICTION_DIR) -> list[pl.DataFrame]:
    paths = sorted(prediction_dir.glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(
            f"no predictions in {prediction_dir}. Run `uv run mlsignal-walkforward` first."
        )
    return [pl.read_parquet(path) for path in paths]


def run_backtest(prediction_dir: Path = PREDICTION_DIR) -> dict:
    days = load_prediction_days(prediction_dir)
    result = {"taker_fee": TAKER_FEE, "models": {}}
    for model in MODELS:
        result["models"][model] = {
            "costed": summarize([backtest_day(day, model, costed=True) for day in days]),
            "zero_cost": summarize([backtest_day(day, model, costed=False) for day in days]),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest walk-forward predictions with costs.")
    parser.add_argument("--prediction-dir", type=Path, default=PREDICTION_DIR)
    parser.add_argument("--metrics-out", type=Path, default=None)
    args = parser.parse_args()
    result = run_backtest(args.prediction_dir)
    print(json.dumps(result, indent=2))
    if args.metrics_out is not None:
        args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
