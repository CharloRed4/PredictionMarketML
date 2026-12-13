"""Betting simulation on the walk-forward test months: buy YES, buy NO or abstain, fractional Kelly.

Each model of models.MODELS is compared with naive references (always the favorite, always the
longshot), before and after costs; the capital curves go to figures/backtest_capital.pdf.

Usage: uv run python -m polymarket_ml.backtest
"""

import numpy as np
import pandas as pd

from polymarket_ml import config
from polymarket_ml.metrics import financial_metrics
from polymarket_ml.models import MODELS, ModelSpec, walk_forward_predictions
from polymarket_ml.plotting import REFERENCE_COLOR, SERIES_COLORS, plt, save_figure
from polymarket_ml.walk_forward import monthly_folds, reporting_periods, tradable_markets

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
    bets["stake_fraction"] = kelly_fraction(bets["win_probability"], bets["cost"], kelly_multiplier)
    return bets.reset_index(drop=True)


def reference_bets(
    markets: pd.DataFrame,
    half_spread: pd.Series,
    fee_per_share: float,
    buy_favorite: bool,
    stake_fraction: float,
) -> pd.DataFrame:
    """Always the favorite (side priced at 0.5 or more) or always the longshot, on every market."""
    costs = buy_prices(markets["price_last"], half_spread, fee_per_share)
    buy_yes = (markets["price_last"] >= 0.5) == buy_favorite
    bets = markets[BET_COLUMNS].copy()
    bets["side"] = buy_yes.map({True: "yes", False: "no"})
    bets["cost"] = costs["cost_yes"].where(buy_yes, costs["cost_no"])
    bets["stake_fraction"] = stake_fraction
    # A share paying at most 1 $ is never bought above 1 $, even by a naive strategy.
    return bets[bets["cost"] < 1].reset_index(drop=True)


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
    """Bet ledger and capital at each event time; a stake stays locked until its market closes.

    The stake is a fraction of total capital (cash plus open stakes at cost). When the bets opening
    at one instant want more than the cash, all their stakes shrink by the same factor, so no bet is
    favored by its position in the table. A ruined strategy (total capital at 0) stakes nothing.
    """
    won = side_won(bets).to_numpy()
    stake_fraction = bets["stake_fraction"].to_numpy()
    cost = bets["cost"].to_numpy()
    stakes = np.zeros(len(bets))
    payouts = np.zeros(len(bets))
    cash = initial_capital
    locked = 0.0
    funded_open_bets = 0
    capital_rows = []

    for timestamp, events in bet_events(bets).groupby("timestamp", sort=True):
        for bet in events.loc[events["order"] == 0, "bet"]:
            if won[bet]:
                payouts[bet] = stakes[bet] / cost[bet]
            cash += payouts[bet]
            locked -= stakes[bet]
            if stakes[bet] > 0:
                funded_open_bets -= 1
        if funded_open_bets == 0:
            # Subtracting the stakes one by one leaves a rounding residue (about 1e-15) that would
            # make a ruined capital slightly negative, then give negative stakes.
            locked = 0.0

        opening = events.loc[events["order"] == 1, "bet"].to_numpy()
        wanted = stake_fraction[opening] * max(cash + locked, 0.0)
        if wanted.sum() > cash:
            stakes[opening] = wanted * (cash / wanted.sum())
            locked += cash
            # Set to exactly 0: subtracting the rounded sum could leave a tiny negative cash.
            cash = 0.0
        else:
            stakes[opening] = wanted
            cash -= wanted.sum()
            locked += wanted.sum()
        funded_open_bets += int((stakes[opening] > 0).sum())
        capital_rows.append({"timestamp": timestamp, "capital_usd": cash + locked})

    ledger = bets.copy()
    ledger["stake_usd"] = stakes
    ledger["payout_usd"] = payouts
    return ledger, pd.DataFrame(capital_rows)


def plot_capital_curves(
    curves: dict[str, dict[str, pd.DataFrame]], initial_capital: float
) -> plt.Figure:
    """One panel per reporting period (rows) and cost scenario (columns), one curve per strategy."""
    n_rows = len(curves) // 2
    figure, axes = plt.subplots(
        n_rows, 2, figsize=(12, 4.5 * n_rows), sharey=True, layout="constrained"
    )
    for axis, (scenario, strategies) in zip(axes.flat, curves.items(), strict=True):
        axis.axhline(
            initial_capital, linestyle="--", color=REFERENCE_COLOR, label="Capital initial"
        )
        if len(strategies) > len(SERIES_COLORS):
            raise ValueError("more strategies than SERIES_COLORS: add colors in plotting.py")
        for color, (strategy, capital) in zip(SERIES_COLORS, strategies.items(), strict=False):
            axis.step(
                capital["timestamp"],
                capital["capital_usd"],
                where="post",
                color=color,
                label=strategy,
            )
        axis.set_title(scenario)
        axis.set_yscale("log")
        axis.tick_params(axis="x", labelrotation=30)
    for axis in axes[:, 0]:
        axis.set_ylabel("Capital ($, échelle log)")
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=4)
    return figure


def load_test_markets(snapshots: pd.DataFrame, spec: ModelSpec) -> pd.DataFrame:
    folds = monthly_folds(snapshots, config.MIN_TRAIN_MARKETS)
    predictions = walk_forward_predictions(folds, spec)
    timing = snapshots[["market_id", "snapshot_ts", "close_ts", "spread_est"]]
    markets = predictions.merge(timing, on="market_id", how="inner", validate="one_to_one")
    if len(markets) != len(predictions):
        raise ValueError("some predicted markets are missing from the snapshot table")
    if markets["y"].isna().any():
        raise ValueError("y contains NaN")
    return markets


def load_test_markets_by_model(snapshots: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Test markets with each model's P(YES); every model must cover the same markets."""
    markets_by_model = {}
    for spec in MODELS:
        markets_by_model[spec.name] = load_test_markets(snapshots, spec)
    market_ids = None
    for markets in markets_by_model.values():
        if market_ids is not None and set(markets["market_id"]) != market_ids:
            raise ValueError("models were tested on different markets")
        market_ids = set(markets["market_id"])
    return markets_by_model


def markets_by_period(
    markets_by_model: dict[str, pd.DataFrame],
) -> dict[str, dict[str, pd.DataFrame]]:
    """Each model's test markets, for each reporting period."""
    periods = {}
    for name, markets in markets_by_model.items():
        for period, period_markets in reporting_periods(markets).items():
            periods.setdefault(period, {})[name] = period_markets
    return periods


def strategy_bets(
    markets_by_model: dict[str, pd.DataFrame], spread_multiplier: float, fee_per_share: float
) -> dict[str, pd.DataFrame]:
    """Each model's bets, then those of the naive references, under the same costs."""
    bets = {}
    for name, markets in markets_by_model.items():
        half_spread = half_spreads(markets["spread_est"], config.MIN_SPREAD) * spread_multiplier
        bets[name] = plan_bets(
            markets, half_spread, fee_per_share, config.BET_THRESHOLD, config.KELLY_FRACTION
        )
    # The references ignore the model: any model's table gives the same markets and prices.
    markets = next(iter(markets_by_model.values()))
    half_spread = half_spreads(markets["spread_est"], config.MIN_SPREAD) * spread_multiplier
    bets["Toujours le favori"] = reference_bets(
        markets, half_spread, fee_per_share, True, config.REFERENCE_STAKE_FRACTION
    )
    bets["Toujours le longshot"] = reference_bets(
        markets, half_spread, fee_per_share, False, config.REFERENCE_STAKE_FRACTION
    )
    return bets


def main() -> None:
    snapshots = tradable_markets(pd.read_parquet(config.dataset_path(full=True)))
    markets_by_model = load_test_markets_by_model(snapshots)
    scenarios = {
        "Avant coûts": (0.0, 0.0),
        "Après coûts (demi-écart + frais)": (1.0, config.FEE_PER_SHARE),
    }
    rows = []
    curves = {}
    for period, period_markets in markets_by_period(markets_by_model).items():
        for scenario, (spread_multiplier, fee_per_share) in scenarios.items():
            panel = f"{scenario}, {period.lower()}"
            curves[panel] = {}
            bets_by_strategy = strategy_bets(period_markets, spread_multiplier, fee_per_share)
            for strategy, bets in bets_by_strategy.items():
                ledger, capital = simulate_capital(bets, config.INITIAL_CAPITAL_USD)
                curves[panel][strategy] = capital
                metrics = financial_metrics(ledger, capital, config.INITIAL_CAPITAL_USD)
                rows.append(
                    {"period": period, "scenario": scenario, "strategy": strategy, **metrics}
                )

    save_figure(plot_capital_curves(curves, config.INITIAL_CAPITAL_USD), "backtest_capital")
    for period, period_markets in markets_by_period(markets_by_model).items():
        print(f"{period}: {len(next(iter(period_markets.values())))} test markets")
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
