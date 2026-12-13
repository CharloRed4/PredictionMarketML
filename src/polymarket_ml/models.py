"""Models of P(YES | x), fitted fold by fold and compared with the raw market price.

Usage: uv run python -m polymarket_ml.models
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from polymarket_ml import config
from polymarket_ml.metrics import probability_scores, table_text
from polymarket_ml.walk_forward import (
    Fold,
    fold_test_start,
    monthly_folds,
    reporting_periods,
    resolved_before,
    tradable_markets,
)

PRICE_ONLY_FEATURES = ["logit_price"]
SCALED_FEATURES = ["logit_price", "spread_est"]
# Heavy-tailed (recent volume up to 1.2e8 $): log1p first, so a few huge markets do not dominate.
LOG_SCALED_FEATURES = ["volume_recent", "n_trades_recent", "market_age_days"]
IMPUTED_FEATURES = ["volatility_recent"]
CATEGORICAL_FEATURES = ["category", "market_type"]
ALL_FEATURES = SCALED_FEATURES + LOG_SCALED_FEATURES + IMPUTED_FEATURES + CATEGORICAL_FEATURES


@dataclass(frozen=True)
class ModelSpec:
    """A model family: one candidate per entry of param_grid, chosen on each fold's validation."""

    name: str
    features: list[str]
    make_model: Callable[..., Pipeline]
    param_grid: tuple[dict, ...] = ({},)


def price_only_model() -> Pipeline:
    """Recalibration of the market: unpenalized logistic regression on logit(price)."""
    return Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(C=np.inf))])


def all_features_preprocessing() -> ColumnTransformer:
    log_scale = Pipeline([("log", FunctionTransformer(np.log1p)), ("scale", StandardScaler())])
    impute_scale = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]
    )
    one_hot = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
            (
                "encode",
                OneHotEncoder(
                    min_frequency=config.MIN_CATEGORY_MARKETS,
                    handle_unknown="infrequent_if_exist",
                    sparse_output=False,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("scaled", StandardScaler(), SCALED_FEATURES),
            ("log_scaled", log_scale, LOG_SCALED_FEATURES),
            ("imputed", impute_scale, IMPUTED_FEATURES),
            ("categorical", one_hot, CATEGORICAL_FEATURES),
        ]
    )


def all_features_model(C: float) -> Pipeline:
    return Pipeline(
        [("preprocess", all_features_preprocessing()), ("model", LogisticRegression(C=C))]
    )


def logistic_c_grid() -> tuple[dict, ...]:
    grid = []
    for regularization in config.LOGISTIC_C_GRID:
        grid.append({"C": regularization})
    return tuple(grid)


def knn_model(n_neighbors: int) -> Pipeline:
    """Share of YES among the n_neighbors closest training markets, on the scaled features."""
    return Pipeline(
        [
            ("preprocess", all_features_preprocessing()),
            ("model", KNeighborsClassifier(n_neighbors=n_neighbors, weights="uniform")),
        ]
    )


def knn_grid() -> tuple[dict, ...]:
    grid = []
    for n_neighbors in config.KNN_NEIGHBORS_GRID:
        grid.append({"n_neighbors": n_neighbors})
    return tuple(grid)


PRICE_ONLY = ModelSpec("Logistique prix seul", PRICE_ONLY_FEATURES, price_only_model)
ALL_FEATURES_LOGISTIC = ModelSpec(
    "Logistique toutes variables", ALL_FEATURES, all_features_model, logistic_c_grid()
)


def mlp_model(hidden_layer_sizes: tuple[int, ...], alpha: float) -> Pipeline:
    """Multilayer perceptron on the same preprocessed features as the other models.

    early_stopping holds out a random 10 % of the training set to decide when to stop: it never sees
    the validation or test months, so the random draw leaks nothing from the future.
    """
    return Pipeline(
        [
            ("preprocess", all_features_preprocessing()),
            (
                "model",
                MLPClassifier(
                    hidden_layer_sizes=hidden_layer_sizes,
                    alpha=alpha,
                    early_stopping=True,
                    random_state=config.RANDOM_SEED,
                ),
            ),
        ]
    )


def mlp_grid() -> tuple[dict, ...]:
    grid = []
    for alpha in config.MLP_ALPHA_GRID:
        for hidden_layer_sizes in config.MLP_HIDDEN_LAYER_GRID:
            grid.append({"hidden_layer_sizes": hidden_layer_sizes, "alpha": alpha})
    return tuple(grid)


KNN = ModelSpec("k plus proches voisins", ALL_FEATURES, knn_model, knn_grid())
MLP = ModelSpec("Perceptron multicouche", ALL_FEATURES, mlp_model, mlp_grid())
MODELS = (PRICE_ONLY, ALL_FEATURES_LOGISTIC, KNN, MLP)


def fit_fold_model(fold: Fold, spec: ModelSpec) -> tuple[Pipeline, dict]:
    """Candidates fitted on the training set; the best validation log-loss wins (first on ties).

    Only validation markets resolved before the test month are scored: the others' outcomes are
    not known yet when the test month starts.
    """
    candidates = []
    for params in spec.param_grid:
        model = spec.make_model(**params).fit(fold.train[spec.features], fold.train["y"])
        candidates.append((model, params))
    if len(candidates) == 1:
        return candidates[0]

    known = resolved_before(fold.validation, fold_test_start(fold.test_month))
    if known.empty:
        raise ValueError(f"no resolved validation market to tune {spec.name} for {fold.test_month}")
    best_model, best_params = candidates[0]
    best_loss = np.inf
    for model, params in candidates:
        probabilities = pd.Series(
            model.predict_proba(known[spec.features])[:, 1], index=known.index
        )
        loss = probability_scores(known["y"], probabilities)["log_loss"]
        if loss < best_loss:
            best_model, best_params, best_loss = model, params, loss
    return best_model, best_params


def walk_forward_predictions(folds: list[Fold], spec: ModelSpec) -> pd.DataFrame:
    """Predicted P(YES) of each test market, from a model fitted on its fold's training set only."""
    predictions = []
    for fold in folds:
        model, params = fit_fold_model(fold, spec)
        test = fold.test[["market_id", "price_last", "y"]].copy()
        test["test_month"] = str(fold.test_month)
        test["params"] = str(params)
        test["probability"] = model.predict_proba(fold.test[spec.features])[:, 1]
        predictions.append(test)
    return pd.concat(predictions, ignore_index=True)


def compare_with_market(predictions: pd.DataFrame) -> pd.DataFrame:
    """Brier and log-loss of the market and of the model, per test month and per period."""
    groups = list(predictions.groupby("test_month"))
    groups.extend(reporting_periods(predictions).items())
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


def comparison_table(predictions_by_model: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Pooled Brier and log-loss of the raw market, then of each model, per reporting period."""
    market = next(iter(predictions_by_model.values()))
    probabilities = {"Prix brut du marché": market.assign(probability=market["price_last"])}
    probabilities.update(predictions_by_model)
    rows = []
    for name, predictions in probabilities.items():
        if set(predictions["market_id"]) != set(market["market_id"]):
            raise ValueError("models were tested on different markets")
        for period, group in reporting_periods(predictions).items():
            scores = probability_scores(group["y"], group["probability"])
            rows.append({"period": period, "model": name, "n_markets": len(group), **scores})
    return pd.DataFrame(rows).sort_values("period", kind="stable", ascending=False)


def main() -> None:
    snapshots = tradable_markets(pd.read_parquet(config.dataset_path(full=True)))
    folds = monthly_folds(snapshots, config.MIN_TRAIN_MARKETS)
    predictions_by_model = {}
    for spec in MODELS:
        predictions = walk_forward_predictions(folds, spec)
        predictions_by_model[spec.name] = predictions
        comparison = compare_with_market(predictions)
        chosen = predictions.groupby("test_month")["params"].first()
        comparison["params"] = comparison["test_month"].map(chosen)
        print(spec.name)
        print(table_text(comparison))
    print("Comparaison des modèles")
    print(table_text(comparison_table(predictions_by_model)))


if __name__ == "__main__":
    main()
