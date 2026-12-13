"""Where do the models gain or lose against the market? By category, and by feature (#37).

Usage: uv run python -m polymarket_ml.analysis
"""

import numpy as np
import pandas as pd

from polymarket_ml import config
from polymarket_ml.backtest import fixed_stake_ledger, load_test_markets_by_model, strategy_bets
from polymarket_ml.calibration import category_groups
from polymarket_ml.fees import tradable_markets_with_fees
from polymarket_ml.metrics import fixed_stake_metrics, probability_scores, table_text
from polymarket_ml.models import MODELS, PRICE_ONLY, ModelSpec, fit_fold_model
from polymarket_ml.plotting import REFERENCE_COLOR, SERIES_COLORS, plt, save_figure
from polymarket_ml.walk_forward import Fold, monthly_folds, reporting_periods

FEATURE_LABELS = {
    "logit_price": "Prix (logit)",
    "spread_est": "Écart estimé",
    "volume_recent": "Volume 7 j",
    "n_trades_recent": "Transactions 7 j",
    "market_age_days": "Âge du marché",
    "volatility_recent": "Volatilité 7 j",
    "category": "Catégorie",
    "market_type": "Type de marché",
}


def shuffled_predictions(
    folds: list[Fold], spec: ModelSpec, n_repeats: int, seed: int
) -> pd.DataFrame:
    """Test predictions with the real features, then with each feature shuffled within its month."""
    generator = np.random.default_rng(seed)
    tables = []
    for fold in folds:
        model, _ = fit_fold_model(fold, spec)
        features = fold.test[spec.features]
        table = fold.test[["y"]].assign(test_month=str(fold.test_month))
        table["reference"] = model.predict_proba(features)[:, 1]
        for feature in spec.features:
            for repeat in range(n_repeats):
                order = generator.permutation(len(features))
                shuffled = features.assign(**{feature: features[feature].to_numpy()[order]})
                table[f"{feature}/{repeat}"] = model.predict_proba(shuffled)[:, 1]
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def feature_importance(predictions: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Mean increase of the Brier score when a feature is shuffled: 0 means it is not used.

    Brier rather than log-loss: k-NN predicts exact 0 and 1, where the log-loss explodes.
    """
    rows = []
    for period, group in reporting_periods(predictions).items():
        reference = probability_scores(group["y"], group["reference"])["brier"]
        for feature in features:
            increases = []
            for column in group.columns[group.columns.str.startswith(f"{feature}/")]:
                increases.append(probability_scores(group["y"], group[column])["brier"] - reference)
            rows.append(
                {"period": period, "feature": feature, "brier_increase": np.mean(increases)}
            )
    return pd.DataFrame(rows)


def brier_gap(markets: pd.DataFrame, n_samples: int, seed: int) -> dict[str, float]:
    """Brier of the model minus Brier of the market, with a bootstrap interval over events."""
    gap = (markets["probability"] - markets["y"]) ** 2 - (markets["price_last"] - markets["y"]) ** 2
    per_event = gap.groupby(markets["event_id"]).agg(["sum", "size"]).to_numpy()
    generator = np.random.default_rng(seed)
    draws = []
    for _ in range(n_samples):
        sample = per_event[generator.integers(len(per_event), size=len(per_event))]
        draws.append(sample[:, 0].sum() / sample[:, 1].sum())
    alpha = (1 - config.CONFIDENCE_LEVEL) / 2
    low, high = np.quantile(draws, [alpha, 1 - alpha])
    return {"brier_gap": gap.mean(), "gap_low": low, "gap_high": high}


def category_table(markets_by_model: dict[str, pd.DataFrame], groups: pd.Series) -> pd.DataFrame:
    """Per category and model: Brier gap with the market and fixed-stake return after costs."""
    rows = []
    for category in groups.cat.categories:
        members = groups.index[groups == category]
        category_markets = {}
        for name, markets in markets_by_model.items():
            category_markets[name] = markets[markets["market_id"].isin(members)]
        bets_by_strategy = strategy_bets(category_markets, 1.0, 1.0)
        for name, markets in category_markets.items():
            ledger = fixed_stake_ledger(bets_by_strategy[name], config.FIXED_STAKE_USD)
            summary = fixed_stake_metrics(ledger)
            rows.append(
                {
                    "category": category,
                    "model": name,
                    "n_markets": len(markets),
                    **brier_gap(markets, config.BOOTSTRAP_SAMPLES, config.RANDOM_SEED),
                    "return_per_dollar": summary["return_per_dollar"],
                    "n_bets": summary["n_bets"],
                }
            )
    return pd.DataFrame(rows)


def plot_importance(importance: pd.DataFrame) -> plt.Figure:
    """One panel per model, on the period without the atypical month."""
    period = importance["period"].iloc[-1]
    shown = importance[importance["period"] == period]
    models = shown["model"].unique()
    figure, axes = plt.subplots(
        1, len(models), figsize=(5 * len(models), 4.5), sharey=True, layout="constrained"
    )
    for color, axis, model in zip(SERIES_COLORS[1:], axes, models, strict=False):
        rows = shown[shown["model"] == model]
        axis.barh(rows["feature"].map(FEATURE_LABELS), rows["brier_increase"], color=color)
        axis.axvline(0, color=REFERENCE_COLOR)
        # The price matters far more than the rest: a linear axis would hide the other bars.
        axis.set_xscale("symlog", linthresh=1e-3)
        axis.set_title(model)
    axes[0].invert_yaxis()
    figure.supxlabel(f"Hausse du Brier si la variable est mélangée ({period.lower()})")
    return figure


def plot_category_gap(table: pd.DataFrame) -> plt.Figure:
    figure, axis = plt.subplots(figsize=(8, 5.5), layout="constrained")
    categories = list(table["category"].unique())
    models = table["model"].unique()
    for index, (color, model) in enumerate(zip(SERIES_COLORS, models, strict=False)):
        rows = table[table["model"] == model]
        offset = (index - (len(models) - 1) / 2) * 0.18
        axis.errorbar(
            rows["brier_gap"],
            np.arange(len(categories)) + offset,
            xerr=[rows["brier_gap"] - rows["gap_low"], rows["gap_high"] - rows["brier_gap"]],
            fmt="o",
            color=color,
            capsize=3,
            label=model,
        )
    axis.axvline(0, linestyle="--", color=REFERENCE_COLOR)
    axis.set_yticks(range(len(categories)), categories)
    axis.invert_yaxis()
    axis.set_xlabel("Brier du modèle − Brier du marché (IC 95 %) ; à gauche : modèle meilleur")
    figure.legend(loc="outside lower center", ncols=2)
    return figure


def main() -> None:
    snapshots = tradable_markets_with_fees()
    folds = monthly_folds(snapshots, config.MIN_TRAIN_MARKETS)

    tables = []
    for spec in MODELS:
        if spec is PRICE_ONLY:
            continue
        predictions = shuffled_predictions(
            folds, spec, config.IMPORTANCE_REPEATS, config.RANDOM_SEED
        )
        tables.append(feature_importance(predictions, spec.features).assign(model=spec.name))
    importance = pd.concat(tables, ignore_index=True)
    save_figure(plot_importance(importance), "feature_importance")
    print("Importance par permutation (hausse du Brier)")
    print(
        importance.pivot(index=["period", "feature"], columns="model", values="brier_increase")
        .round(5)
        .to_string()
    )

    details = snapshots[["market_id", "event_id", "category"]]
    markets_by_model = {}
    for name, markets in load_test_markets_by_model(snapshots).items():
        markets_by_model[name] = markets.merge(details, on="market_id", validate="one_to_one")
    test_markets = next(iter(markets_by_model.values())).set_index("market_id")
    groups = category_groups(
        test_markets, config.CATEGORIES_END_DATE, config.CALIBRATION_TOP_CATEGORIES
    )
    by_category = category_table(markets_by_model, groups)
    save_figure(plot_category_gap(by_category), "category_gap")
    print(f"Par catégorie (instantanés avant le {config.CATEGORIES_END_DATE}), après coûts")
    print(table_text(by_category))


if __name__ == "__main__":
    main()
