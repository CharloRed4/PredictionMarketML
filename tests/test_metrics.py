import math

import pandas as pd
import pytest

from polymarket_ml.metrics import probability_scores


def test_given_two_markets_when_scoring_then_matches_hand_computed_brier_and_log_loss():
    scores = probability_scores(pd.Series([1, 0]), pd.Series([0.8, 0.4]))

    assert scores["brier"] == pytest.approx((0.2**2 + 0.4**2) / 2)
    assert scores["log_loss"] == pytest.approx(-(math.log(0.8) + math.log(0.6)) / 2)


def test_given_probability_outside_unit_interval_when_scoring_then_raises():
    with pytest.raises(ValueError):
        probability_scores(pd.Series([1, 0]), pd.Series([1.2, 0.4]))
