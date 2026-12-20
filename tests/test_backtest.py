import datetime as dt

import polars as pl
import pytest

from mlsignal.backtest import (
    TAKER_FEE,
    backtest_day,
    backtest_day_vectorized,
    summarize,
    target_position,
)


def _ts(second: int) -> dt.datetime:
    return dt.datetime(2024, 3, 1, 0, 0, second, tzinfo=dt.UTC)


def _day(signals: list[str], bid: float = 100.0, ask: float = 100.02) -> pl.DataFrame:
    """One row per second. The signal on a row is the decision that fills on the next row."""
    proba = {
        "up": (0.1, 0.1, 0.8),
        "down": (0.8, 0.1, 0.1),
        "flat": (0.1, 0.8, 0.1),
    }
    rows = []
    for i, signal in enumerate(signals):
        p_down, p_flat, p_up = proba[signal]
        rows.append(
            {
                "decision_ts": _ts(i),
                "bid_price_1": bid,
                "ask_price_1": ask,
                "mid": (bid + ask) / 2,
                "logistic_p_down": p_down,
                "logistic_p_flat": p_flat,
                "logistic_p_up": p_up,
            }
        )
    return pl.DataFrame(rows)


def test_target_position_follows_the_most_likely_class():
    assert target_position(0.1, 0.2, 0.7) == 1
    assert target_position(0.7, 0.2, 0.1) == -1
    assert target_position(0.2, 0.6, 0.2) == 0


def test_round_trip_on_an_unchanged_book_loses_spread_and_two_fees():
    # Decide long on second 0, fill at second 1. Decide flat on second 1, fill at second 2.
    # The last flatten is a no-op because the position is already flat.
    day = backtest_day(_day(["up", "flat", "flat", "flat"]), "logistic", costed=True)
    buy = 100.02
    sell = 100.0
    expected = (sell - buy) - TAKER_FEE * buy - TAKER_FEE * sell
    assert day["pnl"] == pytest.approx(expected)
    assert day["fees_paid"] == pytest.approx(TAKER_FEE * buy + TAKER_FEE * sell)


def test_zero_cost_round_trip_on_an_unchanged_mid_is_flat():
    day = backtest_day(_day(["up", "flat", "flat", "flat"]), "logistic", costed=False)
    assert day["pnl"] == pytest.approx(0.0)
    assert day["fees_paid"] == 0.0


def test_always_flat_never_trades():
    day = backtest_day(_day(["flat", "flat", "flat"]), "logistic", costed=True)
    assert day["pnl"] == 0.0
    assert day["traded_notional"] == 0.0


def test_fill_uses_the_next_quote_not_the_decision_quote():
    # Decision quote is 100 / 100.02. The next quote is 110 / 110.02. The long must fill at 110.02.
    frame = _day(["up", "flat", "flat"])
    frame = frame.with_columns(
        pl.when(pl.col("decision_ts") == _ts(0))
        .then(pl.col("bid_price_1"))
        .otherwise(110.0)
        .alias("bid_price_1"),
        pl.when(pl.col("decision_ts") == _ts(0))
        .then(pl.col("ask_price_1"))
        .otherwise(110.02)
        .alias("ask_price_1"),
    ).with_columns(mid=(pl.col("bid_price_1") + pl.col("ask_price_1")) / 2)
    day = backtest_day(frame, "logistic", costed=True)
    # Bought at 110.02, sold at 110.0 when the flat decision on second 1 fills on second 2.
    expected_fees = TAKER_FEE * 110.02 + TAKER_FEE * 110.0
    assert day["fees_paid"] == pytest.approx(expected_fees)
    assert day["pnl"] == pytest.approx((110.0 - 110.02) - expected_fees)


def test_vectorized_backtest_matches_the_loop():
    frame = _day(["up", "down", "flat", "up", "flat"])
    for costed in (True, False):
        loop = backtest_day(frame, "logistic", costed=costed)
        vector = backtest_day_vectorized(frame, "logistic", costed=costed)
        assert vector["pnl"] == pytest.approx(loop["pnl"])
        assert vector["fees_paid"] == pytest.approx(loop["fees_paid"])
        assert vector["traded_notional"] == pytest.approx(loop["traded_notional"])
        assert vector["equity"] == pytest.approx(loop["equity"])


def test_summarize_drawdown_and_turnover():
    day = backtest_day(_day(["up", "flat", "flat", "flat"]), "logistic", costed=True)
    summary = summarize([day])
    assert summary["pnl_usdt"] == pytest.approx(day["pnl"])
    assert summary["max_drawdown_usdt"] == pytest.approx(-day["pnl"])
    assert day["equity"][0] == 0.0
    assert summary["turnover"] > 0
    assert summary["capital_usdt"] == pytest.approx(100.01)
