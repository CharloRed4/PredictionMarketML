"""Betting simulation on the walk-forward test months: buy YES, buy NO or abstain, fractional Kelly.

Usage: uv run python -m polymarket_ml.backtest
"""

import pandas as pd

from polymarket_ml import config
from polymarket_ml.models import PRICE_ONLY_FEATURES, price_only_model, walk_forward_predictions
from polymarket_ml.walk_forward import monthly_folds, tradable_markets

BET_COLUMNS = ["market_id", "snapshot_ts", "close_ts", "price_last", "probability", "y"]


def half_spreads(spread_est: pd.Series, min_spread: float) -> pd.Series:
    return spread_est.clip(lower=min_spread) / 2


def buy_prices(price: pd.Series, half_spread: pd.Series, fee_per_share: float) -> pd.DataFrame:
    """Price paid per share of YES and of NO, both crossing the half-spread and paying the fee."""
    if not price.between(0, 1).all():
        raise ValueError("prices must be in [0, 1] and not NaN")
    return pd.DataFrame(
        {
            "cost_yes": price + half_spread + fee_per_share,
            "cost_no": (1 - price) + half_spread + fee_per_share,
        }
    )


def choose_bets(probability: pd.Series, costs: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Side with the larger expected gain per share; "none" if that gain is not above threshold."""
    if not probability.between(0, 1).all():
        raise ValueError("probabilities must be in [0, 1] and not NaN")
    if threshold < 0:
        raise ValueError("a negative threshold would accept bets with a negative expected gain")

    edge_yes = probability - costs["cost_yes"]
    edge_no = (1 - probability) - costs["cost_no"]
    buy_yes = edge_yes >= edge_no

    decisions = pd.DataFrame(index=probability.index)
    decisions["side"] = buy_yes.map({True: "yes", False: "no"})
    decisions["cost"] = costs["cost_yes"].where(buy_yes, costs["cost_no"])
    decisions["edge"] = edge_yes.where(buy_yes, edge_no)
    decisions["win_probability"] = probability.where(buy_yes, 1 - probability)
    decisions.loc[decisions["edge"] <= threshold, "side"] = "none"
    return decisions


def kelly_fraction(win_probability: pd.Series, cost: pd.Series, multiplier: float) -> pd.Series:
    """Share of capital to stake on a contract paying 1 $ bought at cost: f* = (q - c) / (1 - c)."""
    if not (cost < win_probability).all():
        raise ValueError("Kelly sizing needs a positive edge on every bet")
    return multiplier * (win_probability - cost) / (1 - cost)


def plan_bets(
    markets: pd.DataFrame,
    half_spread: pd.Series,
    fee_per_share: float,
    threshold: float,
    kelly_multiplier: float,
) -> pd.DataFrame:
    """Bets placed at the snapshot, with side, cost per share and Kelly fraction."""
    costs = buy_prices(markets["price_last"], half_spread, fee_per_share)
    decisions = choose_bets(markets["probability"], costs, threshold)
    bets = pd.concat([markets[BET_COLUMNS], decisions], axis=1)
    bets = bets[bets["side"] != "none"].copy()
    bets["kelly"] = kelly_fraction(bets["win_probability"], bets["cost"], kelly_multiplier)
    return bets.reset_index(drop=True)


def side_won(bets: pd.DataFrame) -> pd.Series:
    return (bets["side"] == "yes") == (bets["y"] == 1)


def bet_events(bets: pd.DataFrame) -> pd.DataFrame:
    """Openings at the snapshot and resolutions at close, in time order.

    At equal timestamps a resolution comes first: its payout is already known and frees capital.
    """
    if not (bets["snapshot_ts"] < bets["close_ts"]).all():
        raise ValueError("every bet must be opened before its market closes")
    openings = pd.DataFrame(
        {"timestamp": bets["snapshot_ts"], "order": 1, "market_id": bets["market_id"]}
    )
    resolutions = pd.DataFrame(
        {"timestamp": bets["close_ts"], "order": 0, "market_id": bets["market_id"]}
    )
    openings["bet"] = bets.index
    resolutions["bet"] = bets.index
    events = pd.concat([openings, resolutions], ignore_index=True)
    return events.sort_values(["timestamp", "order", "market_id"], ignore_index=True)


def simulate_capital(
    bets: pd.DataFrame, initial_capital: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bet ledger and total capital after each event; a stake stays locked until its market closes.

    The stake is a Kelly fraction of total capital (cash plus open stakes at cost), capped by cash.
    """
    won = side_won(bets).to_numpy()
    kelly = bets["kelly"].to_numpy()
    cost = bets["cost"].to_numpy()
    stakes = [0.0] * len(bets)
    payouts = [0.0] * len(bets)
    cash = initial_capital
    locked = 0.0
    capital_rows = []

    for event in bet_events(bets).itertuples(index=False):
        if event.order == 1:
            stake = min(kelly[event.bet] * (cash + locked), cash)
            stakes[event.bet] = stake
            cash -= stake
            locked += stake
        else:
            stake = stakes[event.bet]
            if won[event.bet]:
                payouts[event.bet] = stake / cost[event.bet]
            cash += payouts[event.bet]
            locked -= stake
        capital_rows.append({"timestamp": event.timestamp, "capital_usd": cash + locked})

    ledger = bets.copy()
    ledger["stake_usd"] = stakes
    ledger["payout_usd"] = payouts
    return ledger, pd.DataFrame(capital_rows)


def summarize(ledger: pd.DataFrame, capital: pd.DataFrame, initial_capital: float) -> dict:
    """Funded bets only: a chosen bet gets no stake when all capital is locked in open bets."""
    final_capital = capital["capital_usd"].iloc[-1]
    funded = ledger[ledger["stake_usd"] > 0]
    return {
        "final_capital_usd": final_capital,
        "total_return": final_capital / initial_capital - 1,
        "n_bets": len(funded),
        "n_unfunded": len(ledger) - len(funded),
        "n_yes": int((funded["side"] == "yes").sum()),
        "n_no": int((funded["side"] == "no").sum()),
        "win_rate": side_won(funded).mean(),
        "staked_usd": funded["stake_usd"].sum(),
    }


def load_test_markets() -> pd.DataFrame:
    snapshots = tradable_markets(pd.read_parquet(config.dataset_path(full=True)))
    folds = monthly_folds(snapshots, config.MIN_TRAIN_MARKETS)
    predictions = walk_forward_predictions(folds, price_only_model, PRICE_ONLY_FEATURES)
    timing = snapshots[["market_id", "snapshot_ts", "close_ts", "spread_est"]]
    markets = predictions.merge(timing, on="market_id", how="inner", validate="one_to_one")
    if len(markets) != len(predictions):
        raise ValueError("some predicted markets are missing from the snapshot table")
    if markets["y"].isna().any():
        raise ValueError("y contains NaN")
    return markets


def main() -> None:
    markets = load_test_markets()
    scenarios = {
        "after costs": (
            half_spreads(markets["spread_est"], config.MIN_SPREAD),
            config.FEE_PER_SHARE,
        ),
        "before costs": (pd.Series(0.0, index=markets.index), 0.0),
    }
    rows = []
    for name, (half_spread, fee_per_share) in scenarios.items():
        bets = plan_bets(
            markets, half_spread, fee_per_share, config.BET_THRESHOLD, config.KELLY_FRACTION
        )
        ledger, capital = simulate_capital(bets, config.INITIAL_CAPITAL_USD)
        rows.append({"scenario": name, **summarize(ledger, capital, config.INITIAL_CAPITAL_USD)})
    print(f"{len(markets)} test markets, price-only logistic regression")
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
