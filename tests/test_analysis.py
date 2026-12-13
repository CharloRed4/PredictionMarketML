import pandas as pd
import pytest

from polymarket_ml.analysis import brier_gap, feature_importance


def test_given_shuffled_feature_when_measuring_then_importance_is_the_brier_increase():
    predictions = pd.DataFrame(
        {
            "test_month": ["2026-08", "2026-08"],
            "y": [1, 0],
            "reference": [0.9, 0.1],
            "price/0": [0.1, 0.9],
            "unused/0": [0.9, 0.1],
        }
    )

    importance = feature_importance(predictions, ["price", "unused"])

    assert importance["brier_increase"].tolist() == pytest.approx([0.8, 0.0, 0.8, 0.0])


def test_given_model_better_than_market_when_comparing_then_gap_is_negative():
    markets = pd.DataFrame(
        {"event_id": ["e0", "e1"], "y": [1, 0], "price_last": [0.5, 0.5], "probability": [0.6, 0.4]}
    )

    gap = brier_gap(markets, n_samples=50, seed=0)

    assert gap["brier_gap"] == pytest.approx(0.16 - 0.25)
    assert gap["gap_low"] == pytest.approx(gap["gap_high"])
