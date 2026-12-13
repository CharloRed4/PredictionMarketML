import pandas as pd

from polymarket_ml.walk_forward import monthly_folds, reporting_periods, tradable_markets


def market(market_id: str, event_id: str, snapshot: str, close: str) -> dict:
    return {
        "market_id": market_id,
        "event_id": event_id,
        "snapshot_ts": pd.Timestamp(snapshot, tz="UTC"),
        "close_ts": pd.Timestamp(close, tz="UTC"),
        "spread_est": 0.02,
        "volume_recent": 5_000.0,
    }


def test_given_event_spanning_two_months_when_splitting_then_all_its_markets_are_in_one_fold():
    snapshots = pd.DataFrame(
        [
            market("old", "e0", "2026-01-05", "2026-01-10"),
            market("val", "e1", "2026-02-10", "2026-02-20"),
            market("a", "e2", "2026-03-25", "2026-04-01"),
            market("b", "e2", "2026-04-10", "2026-04-15"),
        ]
    )

    folds = monthly_folds(snapshots, min_train_markets=1)

    assert [str(fold.test_month) for fold in folds] == ["2026-03"]
    assert folds[0].test["market_id"].tolist() == ["a", "b"]


def test_given_market_resolving_after_validation_start_when_splitting_then_it_is_not_trained_on():
    snapshots = pd.DataFrame(
        [
            market("resolved", "e0", "2026-01-05", "2026-01-10"),
            market("still_open", "e1", "2026-01-20", "2026-02-05"),
            market("val", "e2", "2026-02-10", "2026-02-20"),
            market("test", "e3", "2026-03-10", "2026-03-20"),
        ]
    )

    fold = monthly_folds(snapshots, min_train_markets=1)[-1]

    assert fold.train["market_id"].tolist() == ["resolved"]
    assert fold.validation["market_id"].tolist() == ["val"]


def test_given_too_few_training_markets_when_splitting_then_month_is_skipped():
    snapshots = pd.DataFrame(
        [
            market("old", "e0", "2026-01-05", "2026-01-10"),
            market("val", "e1", "2026-02-10", "2026-02-20"),
            market("test", "e2", "2026-03-10", "2026-03-20"),
        ]
    )

    assert monthly_folds(snapshots, min_train_markets=2) == []


def test_given_market_without_spread_when_filtering_then_it_is_dropped():
    snapshots = pd.DataFrame(
        [
            market("liquid", "e0", "2026-01-05", "2026-01-10"),
            market("dead", "e1", "2026-01-05", "2026-01-10"),
        ]
    )
    snapshots.loc[1, "spread_est"] = None

    assert tradable_markets(snapshots)["market_id"].tolist() == ["liquid"]


def test_given_recent_volume_below_minimum_when_filtering_then_market_is_dropped():
    snapshots = pd.DataFrame(
        [
            market("at_minimum", "e0", "2026-01-05", "2026-01-10"),
            market("below", "e1", "2026-01-05", "2026-01-10"),
        ]
    )
    snapshots["volume_recent"] = [1_000.0, 999.99]

    assert tradable_markets(snapshots)["market_id"].tolist() == ["at_minimum"]


def test_given_atypical_month_when_reporting_then_results_come_with_and_without_it():
    test_markets = pd.DataFrame({"market_id": ["a", "b"], "test_month": ["2026-08", "2026-09"]})

    all_months, without_month = reporting_periods(test_markets).values()

    assert all_months["market_id"].tolist() == ["a", "b"]
    assert without_month["market_id"].tolist() == ["a"]
