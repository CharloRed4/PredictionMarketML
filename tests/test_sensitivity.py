import pandas as pd
import pytest

from polymarket_ml.sensitivity import (
    NO_BET,
    choose_threshold,
    model_bets,
    pay_spread_multiple,
    resolved_before,
)


def markets(prices: list[float], probabilities: list[float], outcomes: list[int]) -> pd.DataFrame:
    market_ids = []
    for index in range(len(prices)):
        market_ids.append(f"m{index}")
    return pd.DataFrame(
        {
            "market_id": market_ids,
            "snapshot_ts": pd.Timestamp("2026-02-01", tz="UTC"),
            "close_ts": pd.Timestamp("2026-02-10", tz="UTC"),
            "price_last": prices,
            "spread_est": 0.02,
            "fee_rate": 0.0,
            "probability": probabilities,
            "y": outcomes,
        }
    )


def test_given_validation_market_closing_after_test_start_when_filtering_then_it_is_dropped():
    validation = markets([0.3, 0.3], [0.5, 0.5], [1, 0])
    validation.loc[1, "close_ts"] = pd.Timestamp("2026-03-05", tz="UTC")

    known = resolved_before(validation, pd.Timestamp("2026-03-01", tz="UTC"))

    assert known["market_id"].tolist() == ["m0"]


def test_given_every_threshold_loses_on_validation_when_choosing_then_does_not_bet():
    # YES costs 0.30 + 0.01; edge 0.29 passes both thresholds, and the market resolves NO.
    validation = markets([0.30], [0.60], [0])

    threshold = choose_threshold(validation, (0.0, 0.1), 1.0, 0.0, initial_capital=100.0)

    assert threshold == NO_BET


def test_given_small_edge_bet_loses_on_validation_when_choosing_then_threshold_filters_it_out():
    # m0: edge 0.60 - 0.31 = 0.29, wins. m1: edge 0.36 - 0.31 = 0.05, loses.
    validation = markets([0.30, 0.30], [0.60, 0.36], [1, 0])

    threshold = choose_threshold(validation, (0.0, 0.1), 1.0, 0.0, initial_capital=100.0)

    assert threshold == 0.1


def test_given_equal_capital_for_two_thresholds_when_choosing_then_keeps_the_larger_one():
    # Only m0 is bet on with either threshold: same capital, so the stricter threshold is kept.
    validation = markets([0.30], [0.60], [1])

    threshold = choose_threshold(validation, (0.0, 0.1), 1.0, 0.0, initial_capital=100.0)

    assert threshold == 0.1


def test_given_bet_on_estimated_spread_when_paying_twice_the_spread_then_only_cost_changes():
    # Half-spread 0.01: YES decided at 0.30 + 0.01 = 0.31, paid 0.30 + 2 x 0.01 = 0.32.
    test = markets([0.30], [0.60], [1])
    bets = model_bets(test, threshold=0.0, spread_multiplier=1.0, fee_multiplier=0.0)

    repriced = pay_spread_multiple(bets, test, spread_multiplier=2.0)

    assert repriced["cost"].iloc[0] == pytest.approx(0.32)
    assert repriced["side"].tolist() == bets["side"].tolist()
    assert repriced["stake_fraction"].tolist() == bets["stake_fraction"].tolist()
