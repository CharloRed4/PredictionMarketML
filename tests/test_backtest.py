import pandas as pd
import pytest

from polymarket_ml.backtest import (
    buy_prices,
    choose_bets,
    half_spreads,
    kelly_fraction,
    plan_bets,
    simulate_capital,
)


def bet(market_id: str, opened: str, closed: str, side: str, y: int, cost: float, kelly: float):
    return {
        "market_id": market_id,
        "snapshot_ts": pd.Timestamp(opened, tz="UTC"),
        "close_ts": pd.Timestamp(closed, tz="UTC"),
        "side": side,
        "y": y,
        "cost": cost,
        "kelly": kelly,
    }


def test_given_price_and_spread_when_pricing_then_both_sides_pay_the_half_spread():
    costs = buy_prices(pd.Series([0.30]), pd.Series([0.02]), fee_per_share=0.0)

    assert costs["cost_yes"].iloc[0] == pytest.approx(0.32)
    assert costs["cost_no"].iloc[0] == pytest.approx(0.72)


def test_given_negative_spread_when_computing_half_spread_then_one_tick_floor_applies():
    half_spread = half_spreads(pd.Series([-0.05, 0.04]), min_spread=0.01)

    assert half_spread.tolist() == pytest.approx([0.005, 0.02])


def test_given_model_above_yes_cost_when_deciding_then_buys_yes_with_its_edge():
    costs = pd.DataFrame({"cost_yes": [0.32], "cost_no": [0.72]})

    decision = choose_bets(pd.Series([0.40]), costs, threshold=0.02).iloc[0]

    assert decision["side"] == "yes"
    assert decision["edge"] == pytest.approx(0.08)


def test_given_low_model_probability_when_deciding_then_buys_no():
    costs = pd.DataFrame({"cost_yes": [0.32], "cost_no": [0.72]})

    decision = choose_bets(pd.Series([0.10]), costs, threshold=0.02).iloc[0]

    assert decision["side"] == "no"
    assert decision["edge"] == pytest.approx(0.18)
    assert decision["win_probability"] == pytest.approx(0.90)


def test_given_edge_below_threshold_when_deciding_then_abstains():
    costs = pd.DataFrame({"cost_yes": [0.32], "cost_no": [0.72]})

    decision = choose_bets(pd.Series([0.40]), costs, threshold=0.10).iloc[0]

    assert decision["side"] == "none"


def test_given_even_contract_at_sixty_percent_when_sizing_then_quarter_kelly_is_five_percent():
    fraction = kelly_fraction(pd.Series([0.6]), pd.Series([0.5]), multiplier=0.25)

    assert fraction.iloc[0] == pytest.approx(0.05)


def test_given_overlapping_win_and_loss_when_simulating_then_capital_matches_hand_computation():
    bets = pd.DataFrame(
        [
            bet("a", "2026-01-01", "2026-01-10", side="yes", y=1, cost=0.5, kelly=0.1),
            bet("b", "2026-01-05", "2026-01-20", side="no", y=1, cost=0.4, kelly=0.5),
        ]
    )

    ledger, capital = simulate_capital(bets, initial_capital=100.0)

    # a: stake 10 of 100. b: stake 50 of capital 100 (90 cash + 10 locked). a wins 10 / 0.5 = 20.
    assert ledger["stake_usd"].tolist() == pytest.approx([10.0, 50.0])
    assert ledger["payout_usd"].tolist() == pytest.approx([20.0, 0.0])
    assert capital["capital_usd"].tolist() == pytest.approx([100.0, 100.0, 110.0, 60.0])


def test_given_capital_locked_in_open_bet_when_opening_another_then_stake_is_capped_by_cash():
    bets = pd.DataFrame(
        [
            bet("a", "2026-01-01", "2026-01-10", side="yes", y=0, cost=0.5, kelly=0.6),
            bet("b", "2026-01-05", "2026-01-20", side="yes", y=0, cost=0.5, kelly=0.6),
        ]
    )

    ledger, _ = simulate_capital(bets, initial_capital=100.0)

    assert ledger["stake_usd"].tolist() == pytest.approx([60.0, 40.0])


def test_given_resolution_at_same_time_as_opening_when_simulating_then_payout_is_available_first():
    bets = pd.DataFrame(
        [
            bet("b", "2026-01-01", "2026-01-10", side="yes", y=1, cost=0.5, kelly=1.0),
            bet("a", "2026-01-10", "2026-01-20", side="yes", y=1, cost=0.5, kelly=1.0),
        ]
    )

    ledger, _ = simulate_capital(bets, initial_capital=100.0)

    assert ledger["stake_usd"].tolist() == pytest.approx([100.0, 200.0])


def test_given_flipped_outcomes_when_planning_bets_then_sides_and_stakes_do_not_change():
    markets = pd.DataFrame(
        {
            "market_id": ["m0", "m1", "m2"],
            "snapshot_ts": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"], utc=True),
            "close_ts": pd.to_datetime(["2026-01-10", "2026-01-11", "2026-01-12"], utc=True),
            "price_last": [0.30, 0.50, 0.80],
            "probability": [0.40, 0.51, 0.60],
            "y": [1, 0, 1],
        }
    )
    flipped = markets.assign(y=1 - markets["y"])
    half_spread = pd.Series([0.02, 0.02, 0.02])

    original = plan_bets(markets, half_spread, 0.0, threshold=0.02, kelly_multiplier=0.25)
    with_flipped = plan_bets(flipped, half_spread, 0.0, threshold=0.02, kelly_multiplier=0.25)
    first_stake = simulate_capital(original, 100.0)[0]["stake_usd"].iloc[0]
    first_stake_flipped = simulate_capital(with_flipped, 100.0)[0]["stake_usd"].iloc[0]

    assert original["side"].tolist() == with_flipped["side"].tolist()
    assert original["kelly"].tolist() == with_flipped["kelly"].tolist()
    assert first_stake == first_stake_flipped
