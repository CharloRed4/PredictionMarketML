"""Models of P(YES | x), fitted fold by fold and compared with the raw market price.

Usage: uv run python -m polymarket_ml.models
"""

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from polymarket_ml import config
from polymarket_ml.metrics import probability_scores
from polymarket_ml.walk_forward import Fold, monthly_folds, tradable_markets

PRICE_ONLY_FEATURES = ["logit_price"]


def price_only_model() -> Pipeline:
    """Recalibration of the market: unpenalized logistic regression on logit(price)."""
    return Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(C=np.inf))])


def walk_forward_predictions(
    folds: list[Fold], make_model: Callable[[], Pipeline], features: list[str]
) -> pd.DataFrame:
    """Predicted P(YES) of each test market, from a model fitted on its fold's training set only."""
    predictions = []
    for fold in folds:
        model = make_model().fit(fold.train[features], fold.train["y"])
        test = fold.test[["market_id", "price_last", "y"]].copy()
        test["test_month"] = str(fold.test_month)
        test["probability"] = model.predict_proba(fold.test[features])[:, 1]
        predictions.append(test)
    return pd.concat(predictions, ignore_index=True)


def compare_with_market(predictions: pd.DataFrame) -> pd.DataFrame:
    """Brier and log-loss of the market and of the model, per test month and pooled."""
    groups = list(predictions.groupby("test_month"))
    groups.append(("all", predictions))
    rows = []
    for test_month, group in groups:
        market = probability_scores(group["y"], group["price_last"])
        model = probability_scores(group["y"], group["probability"])
        rows.append(
            {
                "test_month": test_month,
                "n_markets": len(group),
                "brier_market": market["brier"],
                "brier_model": model["brier"],
                "log_loss_market": market["log_loss"],
                "log_loss_model": model["log_loss"],
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    snapshots = tradable_markets(pd.read_parquet(config.dataset_path(full=True)))
    folds = monthly_folds(snapshots, config.MIN_TRAIN_MARKETS)
    predictions = walk_forward_predictions(folds, price_only_model, PRICE_ONLY_FEATURES)
    print(compare_with_market(predictions).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
