import numpy as np
import pandas as pd

from polymarket_ml.calibration import bootstrap_interval, calibration_table


def test_given_prices_in_two_bins_when_building_table_then_returns_yes_frequency_per_bin():
    prices = pd.Series([0.1, 0.2, 0.2, 0.8, 0.9])
    outcomes = pd.Series([0, 0, 1, 1, 1])

    table = calibration_table(prices, outcomes, np.array([0.0, 0.5, 1.0]))

    assert table["yes_frequency"].tolist() == [1 / 3, 1.0]
    assert table["n_markets"].tolist() == [3, 2]


def test_given_one_event_when_bootstrapping_then_interval_is_its_frequency():
    snapshots = pd.DataFrame(
        {"event_id": ["e1"] * 4, "price_last": [0.1, 0.2, 0.3, 0.4], "y": [0, 1, 1, 0]}
    )

    interval = bootstrap_interval(snapshots, np.array([0.0, 1.0]), n_samples=20, seed=0)

    assert interval["low"].tolist() == [0.5]
    assert interval["high"].tolist() == [0.5]
