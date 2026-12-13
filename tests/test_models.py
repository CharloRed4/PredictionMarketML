import numpy as np
import pandas as pd
import pytest

from polymarket_ml.models import (
    ALL_FEATURES,
    ALL_FEATURES_LOGISTIC,
    KNN,
    MLP,
    PRICE_ONLY,
    all_features_model,
    comparison_table,
    fit_fold_model,
    walk_forward_predictions,
)
from polymarket_ml.walk_forward import Fold

TEST_MONTH = pd.Period("2026-03")


def markets(logit_prices: list[float], outcomes: list[int]) -> pd.DataFrame:
    market_ids = []
    for index in range(len(outcomes)):
        market_ids.append(f"m{index}")
    return pd.DataFrame(
        {
            "market_id": market_ids,
            "logit_price": logit_prices,
            "price_last": [0.5] * len(outcomes),
            "y": outcomes,
        }
    )


def featured_markets(n_markets: int, seed: int, close_ts: str) -> pd.DataFrame:
    """Markets with every model feature; outcomes drawn from the price, so the model has signal."""
    rng = np.random.default_rng(seed)
    price = rng.uniform(0.05, 0.95, n_markets)
    volatility = rng.uniform(0.0, 0.1, n_markets)
    volatility[::7] = np.nan
    category = rng.choice(np.array(["Sports", "Politics"], dtype=object), n_markets)
    category[::5] = None
    market_ids = []
    for index in range(n_markets):
        market_ids.append(f"s{seed}m{index}")
    return pd.DataFrame(
        {
            "market_id": market_ids,
            "close_ts": pd.Timestamp(close_ts, tz="UTC"),
            "price_last": price,
            "logit_price": np.log(price / (1 - price)),
            "spread_est": rng.uniform(-0.01, 0.05, n_markets),
            "volume_recent": rng.lognormal(7, 2, n_markets),
            "n_trades_recent": rng.integers(0, 500, n_markets),
            "market_age_days": rng.uniform(1, 200, n_markets),
            "volatility_recent": volatility,
            "category": category,
            "market_type": rng.choice(["binary", "multi"], n_markets),
            "y": (rng.uniform(size=n_markets) < price).astype(int),
        }
    )


def test_given_flipped_test_outcomes_when_predicting_then_predictions_do_not_change():
    train = markets([-2.0, -1.0, 1.0, 2.0, -1.5, 1.5], [0, 0, 1, 1, 1, 0])
    test = markets([-1.0, 0.0, 1.0], [0, 1, 1])
    flipped = test.assign(y=1 - test["y"])

    original = walk_forward_predictions([Fold(TEST_MONTH, train, test, test)], PRICE_ONLY)
    with_flipped = walk_forward_predictions([Fold(TEST_MONTH, train, flipped, flipped)], PRICE_ONLY)

    assert original["probability"].tolist() == with_flipped["probability"].tolist()


def test_given_flipped_test_outcomes_when_using_all_features_then_predictions_do_not_change():
    train = featured_markets(400, seed=0, close_ts="2026-01-20")
    validation = featured_markets(200, seed=1, close_ts="2026-02-20")
    test = featured_markets(100, seed=2, close_ts="2026-03-20")
    flipped = test.assign(y=1 - test["y"])

    original = walk_forward_predictions(
        [Fold(TEST_MONTH, train, validation, test)], ALL_FEATURES_LOGISTIC
    )
    with_flipped = walk_forward_predictions(
        [Fold(TEST_MONTH, train, validation, flipped)], ALL_FEATURES_LOGISTIC
    )

    assert original["probability"].tolist() == with_flipped["probability"].tolist()


def test_given_unresolved_validation_outcomes_flipped_when_tuning_c_then_same_choice():
    # Half of the validation closes after the test month starts: unknown when the choice is made.
    train = featured_markets(400, seed=0, close_ts="2026-01-20")
    resolved = featured_markets(100, seed=1, close_ts="2026-02-20")
    unresolved = featured_markets(100, seed=3, close_ts="2026-03-05")
    validation = pd.concat([resolved, unresolved], ignore_index=True)
    flipped = validation.copy()
    flipped.loc[flipped["close_ts"] >= TEST_MONTH.start_time.tz_localize("UTC"), "y"] ^= 1
    test = featured_markets(100, seed=2, close_ts="2026-03-20")

    original_model, original_params = fit_fold_model(
        Fold(TEST_MONTH, train, validation, test), ALL_FEATURES_LOGISTIC
    )
    flipped_model, flipped_params = fit_fold_model(
        Fold(TEST_MONTH, train, flipped, test), ALL_FEATURES_LOGISTIC
    )

    assert original_params == flipped_params
    assert (
        original_model.predict_proba(test[ALL_FEATURES]).tolist()
        == flipped_model.predict_proba(test[ALL_FEATURES]).tolist()
    )


def test_given_category_unseen_in_train_when_predicting_then_treated_as_infrequent():
    train = featured_markets(400, seed=0, close_ts="2026-01-20")
    train.loc[:9, "category"] = "Chess"
    model = all_features_model(C=1.0).fit(train[ALL_FEATURES], train["y"])
    rare = train.iloc[[20]].assign(category="Chess")
    unseen = train.iloc[[20]].assign(category="Brand new category")

    assert (
        model.predict_proba(unseen[ALL_FEATURES]).tolist()
        == model.predict_proba(rare[ALL_FEATURES]).tolist()
    )


def test_given_flipped_test_outcomes_when_using_knn_then_predictions_do_not_change():
    # 600 training markets: the k grid goes up to 400 neighbors.
    train = featured_markets(600, seed=0, close_ts="2026-01-20")
    validation = featured_markets(200, seed=1, close_ts="2026-02-20")
    test = featured_markets(100, seed=2, close_ts="2026-03-20")
    flipped = test.assign(y=1 - test["y"])

    original = walk_forward_predictions([Fold(TEST_MONTH, train, validation, test)], KNN)
    with_flipped = walk_forward_predictions([Fold(TEST_MONTH, train, validation, flipped)], KNN)

    assert original["probability"].tolist() == with_flipped["probability"].tolist()


def test_given_unresolved_validation_outcomes_flipped_when_tuning_k_then_same_choice():
    train = featured_markets(600, seed=0, close_ts="2026-01-20")
    resolved = featured_markets(100, seed=1, close_ts="2026-02-20")
    unresolved = featured_markets(100, seed=3, close_ts="2026-03-05")
    validation = pd.concat([resolved, unresolved], ignore_index=True)
    flipped = validation.copy()
    flipped.loc[flipped["close_ts"] >= TEST_MONTH.start_time.tz_localize("UTC"), "y"] ^= 1
    test = featured_markets(100, seed=2, close_ts="2026-03-20")

    _, original_params = fit_fold_model(Fold(TEST_MONTH, train, validation, test), KNN)
    _, flipped_params = fit_fold_model(Fold(TEST_MONTH, train, flipped, test), KNN)

    assert original_params == flipped_params


def test_given_flipped_test_outcomes_when_using_mlp_then_predictions_do_not_change():
    train = featured_markets(400, seed=0, close_ts="2026-01-20")
    validation = featured_markets(200, seed=1, close_ts="2026-02-20")
    test = featured_markets(100, seed=2, close_ts="2026-03-20")
    flipped = test.assign(y=1 - test["y"])

    original = walk_forward_predictions([Fold(TEST_MONTH, train, validation, test)], MLP)
    with_flipped = walk_forward_predictions([Fold(TEST_MONTH, train, validation, flipped)], MLP)

    assert original["probability"].tolist() == with_flipped["probability"].tolist()


def test_given_unresolved_validation_outcomes_flipped_when_tuning_mlp_then_same_choice():
    train = featured_markets(400, seed=0, close_ts="2026-01-20")
    resolved = featured_markets(100, seed=1, close_ts="2026-02-20")
    unresolved = featured_markets(100, seed=3, close_ts="2026-03-05")
    validation = pd.concat([resolved, unresolved], ignore_index=True)
    flipped = validation.copy()
    flipped.loc[flipped["close_ts"] >= TEST_MONTH.start_time.tz_localize("UTC"), "y"] ^= 1
    test = featured_markets(100, seed=2, close_ts="2026-03-20")

    _, original_params = fit_fold_model(Fold(TEST_MONTH, train, validation, test), MLP)
    _, flipped_params = fit_fold_model(Fold(TEST_MONTH, train, flipped, test), MLP)

    assert original_params == flipped_params


def test_given_same_fold_when_fitting_mlp_twice_then_predictions_are_identical():
    train = featured_markets(400, seed=0, close_ts="2026-01-20")
    validation = featured_markets(200, seed=1, close_ts="2026-02-20")
    test = featured_markets(100, seed=2, close_ts="2026-03-20")
    fold = Fold(TEST_MONTH, train, validation, test)

    first = walk_forward_predictions([fold], MLP)
    second = walk_forward_predictions([fold], MLP)

    assert first["probability"].tolist() == second["probability"].tolist()


def test_given_one_model_when_comparing_then_market_comes_first_in_each_period():
    predictions = pd.DataFrame(
        {
            "market_id": ["a", "b"],
            "test_month": ["2026-08", "2026-09"],
            "price_last": [0.8, 0.4],
            "probability": [0.9, 0.5],
            "y": [1, 0],
        }
    )

    table = comparison_table({"Modèle": predictions})

    assert table["period"].tolist() == ["Tous les mois"] * 2 + ["Sans 2026-09"] * 2
    assert table["model"].tolist() == ["Prix brut du marché", "Modèle"] * 2
    assert table["brier"].tolist() == pytest.approx([0.10, 0.13, 0.04, 0.01])
