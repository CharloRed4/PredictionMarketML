import pandas as pd

from polymarket_ml.models import PRICE_ONLY_FEATURES, price_only_model, walk_forward_predictions
from polymarket_ml.walk_forward import Fold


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


def test_given_flipped_test_outcomes_when_predicting_then_predictions_do_not_change():
    train = markets([-2.0, -1.0, 1.0, 2.0, -1.5, 1.5], [0, 0, 1, 1, 1, 0])
    test = markets([-1.0, 0.0, 1.0], [0, 1, 1])
    flipped = test.assign(y=1 - test["y"])

    original = walk_forward_predictions(
        [Fold(pd.Period("2026-03"), train, test, test)], price_only_model, PRICE_ONLY_FEATURES
    )
    with_flipped = walk_forward_predictions(
        [Fold(pd.Period("2026-03"), train, flipped, flipped)], price_only_model, PRICE_ONLY_FEATURES
    )

    assert original["probability"].tolist() == with_flipped["probability"].tolist()
