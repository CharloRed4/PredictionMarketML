import numpy as np
import pandas as pd

from polymarket_ml.calibration import (
    OTHER_CATEGORIES,
    bootstrap_interval,
    calibration_table,
    category_groups,
    grouped_calibration,
    volume_groups,
)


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


def test_given_volume_on_an_edge_when_grouping_then_goes_to_the_higher_tranche():
    volumes = pd.Series([0.0, 999.0, 1_000.0, 9_999.0, 10_000.0])

    groups = volume_groups(volumes, (1_000.0, 10_000.0))

    assert groups.tolist() == [
        "< 1 000 $",
        "< 1 000 $",
        "1 000 – 10 000 $",
        "1 000 – 10 000 $",
        "10 000 $ et plus",
    ]


def test_given_snapshot_on_categories_end_date_when_grouping_then_market_is_left_out():
    snapshots = pd.DataFrame(
        {
            "snapshot_ts": pd.to_datetime(
                ["2026-04-27 23:59", "2026-04-28 00:00", "2026-05-01 00:00"], utc=True
            ),
            "category": ["Sports", "Sports", "Sports"],
        }
    )

    groups = category_groups(snapshots, "2026-04-28", top_n=5)

    assert groups.index.tolist() == [0]


def test_given_rare_category_when_grouping_then_pooled_with_others():
    snapshots = pd.DataFrame(
        {
            "snapshot_ts": pd.Timestamp("2026-01-01", tz="UTC"),
            "category": ["Sports", "Sports", "Politics", "Chess", None],
        }
    )

    groups = category_groups(snapshots, "2026-04-28", top_n=2)

    assert groups.tolist() == ["Sports", "Sports", "Politics", OTHER_CATEGORIES]
    assert groups.index.tolist() == [0, 1, 2, 3]


def test_given_two_groups_when_calibrating_then_each_table_uses_only_its_markets():
    snapshots = pd.DataFrame(
        {
            "event_id": ["e1", "e2", "e3", "e4"],
            "price_last": [0.2, 0.4, 0.2, 0.4],
            "y": [1, 1, 0, 0],
        }
    )
    groups = pd.Series(pd.Categorical(["a", "a", "b", "b"]), index=snapshots.index)

    tables = grouped_calibration(snapshots, groups, n_bins=1, n_samples=10, seed=0)

    assert list(tables) == ["a", "b"]
    assert tables["a"]["yes_frequency"].tolist() == [1.0]
    assert tables["b"]["yes_frequency"].tolist() == [0.0]
    assert tables["a"]["n_markets"].tolist() == [2]
