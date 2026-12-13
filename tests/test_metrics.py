import math

import pandas as pd
import pytest

from polymarket_ml.metrics import (
    annualized_return,
    financial_metrics,
    max_drawdown,
    probability_scores,
    sharpe_ratio,
    table_text,
)


def test_given_two_markets_when_scoring_then_matches_hand_computed_brier_and_log_loss():
    scores = probability_scores(pd.Series([1, 0]), pd.Series([0.8, 0.4]))

    assert scores["brier"] == pytest.approx((0.2**2 + 0.4**2) / 2)
    assert scores["log_loss"] == pytest.approx(-(math.log(0.8) + math.log(0.6)) / 2)


def test_given_probability_outside_unit_interval_when_scoring_then_raises():
    with pytest.raises(ValueError):
        probability_scores(pd.Series([1, 0]), pd.Series([1.2, 0.4]))


def capital_series(values: list[float], dates: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {"timestamp": pd.to_datetime(dates, utc=True, format="ISO8601"), "capital_usd": values}
    )


def test_given_peak_then_fall_when_measuring_drawdown_then_it_is_relative_to_the_peak():
    capital = capital_series(
        [100.0, 120.0, 90.0, 110.0], ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"]
    )

    assert max_drawdown(capital) == pytest.approx(90 / 120 - 1)


def test_given_capital_growing_21_percent_in_two_years_when_annualizing_then_return_is_10_percent():
    capital = capital_series([100.0, 121.0], ["2024-01-01", "2025-12-31 12:00"])

    assert annualized_return(capital, initial_capital=100.0) == pytest.approx(0.10)


def test_given_symmetric_daily_changes_when_computing_sharpe_then_it_is_zero():
    capital = capital_series([100.0, 110.0, 99.0], ["2026-01-01", "2026-01-02", "2026-01-03"])

    assert sharpe_ratio(capital) == pytest.approx(0.0)


def test_given_one_win_and_one_loss_when_summarizing_then_unfunded_bets_are_ignored():
    ledger = pd.DataFrame({"stake_usd": [10.0, 50.0, 0.0], "payout_usd": [20.0, 0.0, 0.0]})
    capital = capital_series([100.0, 60.0], ["2026-01-01", "2026-01-20"])

    metrics = financial_metrics(ledger, capital, initial_capital=100.0)

    assert metrics["return_per_dollar"] == pytest.approx(-40 / 60)
    assert metrics["n_bets"] == 2
    assert metrics["win_rate"] == pytest.approx(0.5)
    assert metrics["total_return"] == pytest.approx(-0.4)


def test_given_ruined_strategy_when_summarizing_then_sharpe_and_annualized_return_are_dashes():
    ledger = pd.DataFrame({"stake_usd": [50.0, 50.0], "payout_usd": [200.0, 0.0]})
    # Falls to 0.5 % of the initial capital, then recovers: still ruined along the way.
    capital = capital_series([100.0, 0.5, 250.0], ["2026-01-01", "2026-01-02", "2026-01-03"])

    metrics = financial_metrics(ledger, capital, initial_capital=100.0)

    assert math.isnan(metrics["sharpe"])
    assert math.isnan(metrics["annualized_return"])
    assert metrics["return_per_dollar"] == pytest.approx(1.0)
    assert table_text(pd.DataFrame([metrics])).count("—") == 2
