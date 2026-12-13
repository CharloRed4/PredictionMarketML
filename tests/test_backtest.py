import pandas as pd
import pytest

from polymarket_ml.backtest import (
    buy_prices,
    choose_bets,
    cumulative_profit,
    fixed_stake_ledger,
    half_spreads,
    kelly_fraction,
    plan_bets,
    reference_bets,
    simulate_capital,
)


def bet(market_id: str, opened: str, closed: str, side: str, y: int, cost: float, fraction: float):
    return {
        "market_id": market_id,
        "snapshot_ts": pd.Timestamp(opened, tz="UTC"),
        "close_ts": pd.Timestamp(closed, tz="UTC"),
        "side": side,
        "y": y,
        "cost": cost,
        "stake_fraction": fraction,
    }


def test_given_price_and_spread_when_pricing_then_both_sides_pay_the_half_spread():
    costs = buy_prices(pd.Series([0.30]), pd.Series([0.02]), fee_rate=0.0)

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
            bet("a", "2026-01-01", "2026-01-10", side="yes", y=1, cost=0.5, fraction=0.1),
            bet("b", "2026-01-05", "2026-01-20", side="no", y=1, cost=0.4, fraction=0.5),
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
            bet("a", "2026-01-01", "2026-01-10", side="yes", y=0, cost=0.5, fraction=0.6),
            bet("b", "2026-01-05", "2026-01-20", side="yes", y=0, cost=0.5, fraction=0.6),
        ]
    )

    ledger, _ = simulate_capital(bets, initial_capital=100.0)

    assert ledger["stake_usd"].tolist() == pytest.approx([60.0, 40.0])


def test_given_resolution_at_same_time_as_opening_when_simulating_then_payout_is_available_first():
    bets = pd.DataFrame(
        [
            bet("b", "2026-01-01", "2026-01-10", side="yes", y=1, cost=0.5, fraction=1.0),
            bet("a", "2026-01-10", "2026-01-20", side="yes", y=1, cost=0.5, fraction=1.0),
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
    assert original["stake_fraction"].tolist() == with_flipped["stake_fraction"].tolist()
    assert first_stake == first_stake_flipped


def test_given_bets_opening_together_beyond_cash_when_simulating_then_stakes_shrink_alike():
    bets = pd.DataFrame(
        [
            bet("c", "2026-01-01", "2026-01-10", side="yes", y=0, cost=0.5, fraction=0.6),
            bet("b", "2026-01-01", "2026-01-10", side="yes", y=0, cost=0.5, fraction=0.3),
            bet("a", "2026-01-01", "2026-01-10", side="yes", y=0, cost=0.5, fraction=0.3),
        ]
    )

    ledger, _ = simulate_capital(bets, initial_capital=100.0)

    # Wanted 60 + 30 + 30 = 120 with 100 in cash: every stake is scaled by 100 / 120.
    assert ledger["stake_usd"].tolist() == pytest.approx([50.0, 25.0, 25.0])


@pytest.mark.filterwarnings("error")
def test_given_ruined_strategy_when_new_bets_open_then_stakes_and_capital_stay_at_zero():
    # Fractions chosen so that the shrunk stakes do not sum back to exactly 0 in floating point.
    bets = pd.DataFrame(
        [
            bet("a", "2026-01-01", "2026-01-03", side="yes", y=0, cost=0.5, fraction=0.1),
            bet("b", "2026-01-01", "2026-01-02", side="yes", y=0, cost=0.5, fraction=0.3),
            bet("c", "2026-01-01", "2026-01-02", side="yes", y=0, cost=0.5, fraction=1.0),
            bet("d", "2026-01-05", "2026-01-06", side="yes", y=1, cost=0.5, fraction=0.25),
            bet("e", "2026-01-05", "2026-01-07", side="no", y=1, cost=0.5, fraction=0.25),
        ]
    )

    ledger, capital = simulate_capital(bets, initial_capital=100.0)

    assert ledger["stake_usd"].iloc[3:].tolist() == [0.0, 0.0]
    assert capital["capital_usd"].iloc[2:].tolist() == [0.0, 0.0, 0.0, 0.0]


def reference_markets(prices: list[float]) -> pd.DataFrame:
    market_ids = []
    for index in range(len(prices)):
        market_ids.append(f"m{index}")
    return pd.DataFrame(
        {
            "market_id": market_ids,
            "snapshot_ts": pd.Timestamp("2026-01-01", tz="UTC"),
            "close_ts": pd.Timestamp("2026-01-10", tz="UTC"),
            "price_last": prices,
            "probability": prices,
            "y": 1,
        }
    )


def test_given_favorite_strategy_when_betting_then_buys_the_more_expensive_side_with_costs():
    markets = reference_markets([0.80, 0.30])

    bets = reference_bets(markets, pd.Series([0.02, 0.02]), 0.0, True, stake_fraction=0.01)

    assert bets["side"].tolist() == ["yes", "no"]
    assert bets["cost"].tolist() == pytest.approx([0.82, 0.72])
    assert bets["stake_fraction"].tolist() == [0.01, 0.01]


def test_given_longshot_strategy_when_betting_then_buys_the_cheaper_side():
    markets = reference_markets([0.80, 0.30])

    bets = reference_bets(markets, pd.Series([0.02, 0.02]), 0.0, False, stake_fraction=0.01)

    assert bets["side"].tolist() == ["no", "yes"]
    assert bets["cost"].tolist() == pytest.approx([0.22, 0.32])


def test_given_cost_above_one_dollar_when_betting_on_favorite_then_market_is_skipped():
    markets = reference_markets([0.99, 0.80])

    bets = reference_bets(markets, pd.Series([0.05, 0.02]), 0.0, True, stake_fraction=0.01)

    assert bets["market_id"].tolist() == ["m1"]


def test_given_fixed_stake_when_betting_then_profit_matches_hand_computation():
    bets = pd.DataFrame(
        [
            bet("a", "2026-01-01", "2026-01-20", side="yes", y=1, cost=0.5, fraction=0.1),
            bet("b", "2026-01-05", "2026-01-10", side="yes", y=0, cost=0.4, fraction=0.5),
        ]
    )

    ledger = fixed_stake_ledger(bets, stake_usd=10.0)

    # a pays 10 / 0.5 = 20. b is resolved first and loses its 10.
    assert ledger["payout_usd"].tolist() == pytest.approx([20.0, 0.0])
    assert cumulative_profit(ledger).tolist() == pytest.approx([-10.0, 0.0])


def test_given_taker_fee_when_pricing_then_fee_applies_to_the_price_paid():
    costs = buy_prices(pd.Series([0.30]), pd.Series([0.02]), fee_rate=pd.Series([0.05]))

    # YES: 0.32 + 0.05 x 0.32 x 0.68. NO: 0.72 + 0.05 x 0.72 x 0.28.
    assert costs["cost_yes"].iloc[0] == pytest.approx(0.33088)
    assert costs["cost_no"].iloc[0] == pytest.approx(0.73008)
