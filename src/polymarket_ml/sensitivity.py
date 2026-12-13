"""Bet threshold chosen month by month on validation; sensitivity to the threshold and the spread.

For each model and test month M, the model fitted on the fold's training set also predicts
validation month M-1; the threshold giving the best capital on those validation markets is applied
to month M.
The threshold and spread sweeps on the test months are descriptive only: nothing is chosen there.
In the spread sweep the strategy always decides with the estimated spread; only the price paid
changes, so every hypothesis prices the same bets. Both sweeps stake the same amount on every bet;
the compounded capital is given only for the chosen thresholds, after costs.
The figure goes to figures/sensitivity.pdf.

Usage: uv run python -m polymarket_ml.sensitivity
"""

import numpy as np
import pandas as pd

from polymarket_ml import config
from polymarket_ml.backtest import (
    buy_prices,
    fixed_stake_ledger,
    half_spreads,
    plan_bets,
    simulate_capital,
)
from polymarket_ml.fees import tradable_markets_with_fees
from polymarket_ml.metrics import financial_metrics, fixed_stake_metrics, table_text
from polymarket_ml.models import MODELS, ModelSpec, fit_fold_model
from polymarket_ml.plotting import REFERENCE_COLOR, SERIES_COLORS, plt, save_figure
from polymarket_ml.walk_forward import (
    Fold,
    fold_test_start,
    monthly_folds,
    reporting_periods,
    resolved_before,
)

NO_BET = np.inf
MARKET_COLUMNS = [
    "market_id",
    "snapshot_ts",
    "close_ts",
    "price_last",
    "spread_est",
    "fee_rate",
    "y",
]


def fold_predictions(fold: Fold, spec: ModelSpec) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validation and test markets with P(YES) from a model fitted on the fold's training set.

    The model's own hyperparameters are tuned on the same resolved validation markets as the
    threshold: optimistic on validation, but the test month stays untouched.
    """
    model, _ = fit_fold_model(fold, spec)
    validation = fold.validation[MARKET_COLUMNS].copy()
    validation["probability"] = model.predict_proba(fold.validation[spec.features])[:, 1]
    test = fold.test[MARKET_COLUMNS].copy()
    test["probability"] = model.predict_proba(fold.test[spec.features])[:, 1]
    return validation, test


def model_bets(
    markets: pd.DataFrame, threshold: float, spread_multiplier: float, fee_multiplier: float
) -> pd.DataFrame:
    half_spread = half_spreads(markets["spread_est"], config.MIN_SPREAD) * spread_multiplier
    fee_rate = markets["fee_rate"] * fee_multiplier
    return plan_bets(markets, half_spread, fee_rate, threshold, config.KELLY_FRACTION)


def final_capital(bets: pd.DataFrame, initial_capital: float) -> float:
    if bets.empty:
        return initial_capital
    _, capital = simulate_capital(bets, initial_capital)
    return capital["capital_usd"].iloc[-1]


def choose_threshold(
    validation: pd.DataFrame,
    thresholds: tuple[float, ...],
    spread_multiplier: float,
    fee_multiplier: float,
    initial_capital: float,
) -> float:
    """Threshold with the best final capital on validation; NO_BET unless one beats not betting.

    Thresholds are tried from the largest down and must strictly improve, so ties go to fewer bets.
    """
    best_threshold = NO_BET
    best_capital = initial_capital
    for threshold in sorted(thresholds, reverse=True):
        bets = model_bets(validation, threshold, spread_multiplier, fee_multiplier)
        capital = final_capital(bets, initial_capital)
        if capital > best_capital:
            best_threshold = threshold
            best_capital = capital
    return best_threshold


def tuned_test_bets(
    predicted_folds: list[tuple[pd.Period, pd.DataFrame, pd.DataFrame]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bets of every test month with the threshold chosen on its validation month.

    Decisions use the estimated spread: the strategy cannot know the real one.
    """
    all_bets = []
    chosen = []
    for test_month, validation, test in predicted_folds:
        known = resolved_before(validation, fold_test_start(test_month))
        threshold = choose_threshold(
            known, config.THRESHOLD_GRID, 1.0, 1.0, config.INITIAL_CAPITAL_USD
        )
        chosen.append({"test_month": str(test_month), "threshold": threshold})
        all_bets.append(model_bets(test, threshold, 1.0, 1.0))
    return pd.concat(all_bets, ignore_index=True), pd.DataFrame(chosen)


def pay_spread_multiple(
    bets: pd.DataFrame, markets: pd.DataFrame, spread_multiplier: float
) -> pd.DataFrame:
    """Same bets, sides and stakes, but paying spread_multiplier times the estimated half-spread."""
    by_market = markets.set_index("market_id").loc[bets["market_id"]].reset_index()
    half_spread = half_spreads(by_market["spread_est"], config.MIN_SPREAD) * spread_multiplier
    costs = buy_prices(by_market["price_last"], half_spread, by_market["fee_rate"])
    repriced = bets.reset_index(drop=True)
    repriced["cost"] = costs["cost_yes"].where(repriced["side"] == "yes", costs["cost_no"])
    return repriced


def fixed_stake_summary(bets: pd.DataFrame) -> dict[str, float]:
    return fixed_stake_metrics(fixed_stake_ledger(bets, config.FIXED_STAKE_USD))


def compounded_summary(bets: pd.DataFrame) -> dict[str, float]:
    if bets.empty:
        return {"n_bets": 0, "final_capital_usd": config.INITIAL_CAPITAL_USD}
    ledger, capital = simulate_capital(bets, config.INITIAL_CAPITAL_USD)
    return financial_metrics(ledger, capital, config.INITIAL_CAPITAL_USD)


def plot_threshold_sweep(axis: plt.Axes, by_threshold: pd.DataFrame, period: str) -> None:
    # One color per model; the line style tells the cost scenario apart.
    line_styles = {"Avant coûts": "o--", "Après coûts": "o-"}
    for color, model in zip(SERIES_COLORS, by_threshold["model"].unique(), strict=False):
        for scenario, line_style in line_styles.items():
            rows = by_threshold[
                (by_threshold["model"] == model) & (by_threshold["scenario"] == scenario)
            ]
            axis.plot(
                rows["threshold"],
                rows["return_per_dollar"],
                line_style,
                color=color,
                label=f"{model}, {scenario.lower()}",
            )
    axis.axhline(0, linestyle="--", color=REFERENCE_COLOR)
    axis.set_xlabel("Seuil (gain espéré minimum par part, $)")
    axis.set_ylabel("Rendement par dollar misé")
    axis.set_title(f"Seuil fixe, {period.lower()}")


def plot_spread_sweep(axis: plt.Axes, by_spread: pd.DataFrame, period: str) -> None:
    spread_series = by_spread.groupby("model", sort=False)
    for color, (model, rows) in zip(SERIES_COLORS, spread_series, strict=False):
        axis.plot(
            rows["spread_multiplier"], rows["return_per_dollar"], "o-", color=color, label=model
        )
    axis.axhline(0, linestyle="--", color=REFERENCE_COLOR)
    axis.set_xlabel("Demi-écart payé (multiple de l'estimé, mêmes paris)")
    axis.set_title(f"Seuil choisi sur la validation, {period.lower()}")


def plot_sensitivity(by_threshold: pd.DataFrame, by_spread: pd.DataFrame) -> plt.Figure:
    """One row per reporting period: threshold sweep, then spread sweep."""
    if by_threshold["model"].nunique() > len(SERIES_COLORS):
        raise ValueError("more models than SERIES_COLORS: add colors in plotting.py")
    periods = by_threshold["period"].unique()
    figure, axes = plt.subplots(
        len(periods), 2, figsize=(12, 4.5 * len(periods)), squeeze=False, layout="constrained"
    )
    for (threshold_axis, spread_axis), period in zip(axes, periods, strict=True):
        plot_threshold_sweep(threshold_axis, by_threshold[by_threshold["period"] == period], period)
        plot_spread_sweep(spread_axis, by_spread[by_spread["period"] == period], period)
    # The spread panels use the same colors, so the threshold panel's legend covers both.
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    return figure


def threshold_sweep(test_markets: pd.DataFrame) -> pd.DataFrame:
    rows = []
    scenarios = {"Avant coûts": 0.0, "Après coûts": 1.0}
    for scenario, cost_multiplier in scenarios.items():
        for threshold in config.THRESHOLD_GRID:
            bets = model_bets(test_markets, threshold, cost_multiplier, cost_multiplier)
            rows.append({"scenario": scenario, "threshold": threshold, **fixed_stake_summary(bets)})
    return pd.DataFrame(rows)


def spread_sweep(tuned_bets: pd.DataFrame, test_markets: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for spread_multiplier in config.SPREAD_MULTIPLIERS:
        bets = pay_spread_multiple(tuned_bets, test_markets, spread_multiplier)
        rows.append({"spread_multiplier": spread_multiplier, **fixed_stake_summary(bets)})
    return pd.DataFrame(rows)


def model_sensitivity(
    spec: ModelSpec, folds: list[Fold]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Threshold sweep, thresholds chosen on validation, spread sweep and compounded capital."""
    predicted_folds = []
    test_sets = []
    for fold in folds:
        validation, test = fold_predictions(fold, spec)
        predicted_folds.append((fold.test_month, validation, test))
        test_sets.append(test.assign(test_month=str(fold.test_month)))
    test_markets = pd.concat(test_sets, ignore_index=True)
    tuned_bets, chosen = tuned_test_bets(predicted_folds)
    chosen.insert(0, "model", spec.name)

    threshold_tables = []
    spread_tables = []
    capital_rows = []
    for period, markets in reporting_periods(test_markets).items():
        labels = {"model": spec.name, "period": period}
        in_period = tuned_bets["market_id"].isin(markets["market_id"])
        period_bets = tuned_bets[in_period].reset_index(drop=True)
        threshold_tables.append(threshold_sweep(markets).assign(**labels))
        spread_tables.append(spread_sweep(period_bets, markets).assign(**labels))
        capital_rows.append({**labels, **compounded_summary(period_bets)})
    return (
        pd.concat(threshold_tables, ignore_index=True),
        chosen,
        pd.concat(spread_tables, ignore_index=True),
        pd.DataFrame(capital_rows),
    )


def main() -> None:
    snapshots = tradable_markets_with_fees()
    folds = monthly_folds(snapshots, config.MIN_TRAIN_MARKETS)
    threshold_tables = []
    chosen_tables = []
    spread_tables = []
    capital_tables = []
    for spec in MODELS:
        by_threshold, chosen, by_spread, capital = model_sensitivity(spec, folds)
        threshold_tables.append(by_threshold)
        chosen_tables.append(chosen)
        spread_tables.append(by_spread)
        capital_tables.append(capital)
    by_threshold = pd.concat(threshold_tables, ignore_index=True)
    chosen = pd.concat(chosen_tables, ignore_index=True)
    by_spread = pd.concat(spread_tables, ignore_index=True)

    save_figure(plot_sensitivity(by_threshold, by_spread), "sensitivity")
    print("Thresholds chosen on validation (inf = no bet that month):")
    print(chosen.pivot(index="test_month", columns="model", values="threshold").to_string())
    print(f"Seuil fixe, mise de {config.FIXED_STAKE_USD:.0f} $ par pari")
    print(table_text(by_threshold))
    print(f"Seuil choisi sur la validation, mise de {config.FIXED_STAKE_USD:.0f} $ par pari")
    print(table_text(by_spread))
    print("Seuil choisi sur la validation, capital composé après coûts (— : stratégie ruinée)")
    print(table_text(pd.concat(capital_tables, ignore_index=True)))


if __name__ == "__main__":
    main()
