"""Brier and log-loss, and the raw market baseline on the walk-forward test months.

Usage: uv run python -m polymarket_ml.metrics
"""

import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

from polymarket_ml import config
from polymarket_ml.walk_forward import Fold, monthly_folds, tradable_markets


def probability_scores(outcomes: pd.Series, probabilities: pd.Series) -> dict[str, float]:
    if outcomes.isna().any():
        raise ValueError("outcomes contain NaN")
    
    if not probabilities.between(0, 1).all():
        raise ValueError("probabilities must be in [0, 1] and not NaN")
    
    return {
        "brier": brier_score_loss(outcomes, probabilities),
        "log_loss": log_loss(outcomes, probabilities, labels=[0, 1]),
    }


def market_baseline(folds: list[Fold]) -> pd.DataFrame:
    """Scores of the raw price on each test month, then on all test months pooled."""
    rows = []
    test_sets = []
    
    for fold in folds:
        scores = probability_scores(fold.test["y"], fold.test["price_last"])
        rows.append({"test_month": str(fold.test_month), "n_markets": len(fold.test), **scores})
        test_sets.append(fold.test)
        
    pooled = pd.concat(test_sets)
    scores = probability_scores(pooled["y"], pooled["price_last"])
    rows.append({"test_month": "all", "n_markets": len(pooled), **scores})
    
    return pd.DataFrame(rows)


def main() -> None:
    snapshots = tradable_markets(pd.read_parquet(config.dataset_path(full=True)))
    folds = monthly_folds(snapshots, config.MIN_TRAIN_MARKETS)
    
    print(market_baseline(folds).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
