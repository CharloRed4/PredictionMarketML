"""Monthly walk-forward split: train on markets resolved before M-1, validate on M-1, test on M.

Usage: uv run python -m polymarket_ml.walk_forward
"""

from dataclasses import dataclass

import pandas as pd

from polymarket_ml import config


@dataclass(frozen=True)
class Fold:
    test_month: pd.Period
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def tradable_markets(snapshots: pd.DataFrame) -> pd.DataFrame:
    """Drop illiquid markets, judged only on what is known at the snapshot."""
    has_spread = snapshots["spread_est"].notna()
    has_volume = snapshots["volume_recent"] >= config.MIN_RECENT_VOLUME_USD
    return snapshots[has_spread & has_volume]


def reporting_periods(test_markets: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Test markets to pool for the results: all of them, then without the atypical month."""
    typical = test_markets["test_month"] != config.ATYPICAL_TEST_MONTH
    return {
        "Tous les mois": test_markets,
        f"Sans {config.ATYPICAL_TEST_MONTH}": test_markets[typical],
    }


def resolved_before(markets: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Markets whose outcome is already known at cutoff; the others cannot be scored yet."""
    return markets[markets["close_ts"] < cutoff]


def fold_test_start(test_month: pd.Period) -> pd.Timestamp:
    return test_month.start_time.tz_localize("UTC")


def fold_months(snapshots: pd.DataFrame) -> pd.Series:
    """Month of the first snapshot of each market's event, so an event never spans two folds."""
    first_snapshot = snapshots.groupby("event_id")["snapshot_ts"].transform("min")
    return first_snapshot.dt.tz_localize(None).dt.to_period("M")


def check_fold(train: pd.DataFrame, validation: pd.DataFrame, test: pd.DataFrame) -> None:
    train_events = set(train["event_id"])
    validation_events = set(validation["event_id"])
    test_events = set(test["event_id"])

    if train_events & validation_events or train_events & test_events:
        raise ValueError("an event is split between train and validation/test")

    if validation_events & test_events:
        raise ValueError("an event is split between validation and test")

    if train["close_ts"].max() >= validation["snapshot_ts"].min():
        raise ValueError("a training market resolves after the validation period starts")


def monthly_folds(snapshots: pd.DataFrame, min_train_markets: int) -> list[Fold]:
    months = fold_months(snapshots)
    folds = []

    for test_month in sorted(months.unique()):
        validation_month = test_month - 1
        validation_start = validation_month.start_time.tz_localize("UTC")

        train = snapshots[snapshots["close_ts"] < validation_start]
        validation = snapshots[months == validation_month]
        test = snapshots[months == test_month]

        if len(train) < min_train_markets or validation.empty:
            continue
        check_fold(train, validation, test)

        folds.append(Fold(test_month, train, validation, test))

    return folds


def main() -> None:
    snapshots = tradable_markets(pd.read_parquet(config.dataset_path(full=True)))
    rows = []

    for fold in monthly_folds(snapshots, config.MIN_TRAIN_MARKETS):
        rows.append(
            {
                "test_month": str(fold.test_month),
                "train": len(fold.train),
                "validation": len(fold.validation),
                "test": len(fold.test),
            }
        )

    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
