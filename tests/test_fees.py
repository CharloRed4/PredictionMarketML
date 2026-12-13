import pandas as pd
import pytest

from polymarket_ml.fees import taker_fee_rates


def markets(market_ids: list[str], snapshots: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {"market_id": market_ids, "snapshot_ts": pd.to_datetime(snapshots, utc=True)}
    )


def test_given_snapshot_before_fees_start_when_rating_then_fee_is_zero():
    fee_types = pd.DataFrame(
        {"market_id": ["a", "b", "c"], "fee_type": ["politics_fees", "politics_fees", "none"]}
    )

    rates = taker_fee_rates(
        markets(["a", "b", "c"], ["2026-03-29", "2026-03-30", "2026-04-02"]), fee_types
    )

    assert rates.tolist() == [0.0, 0.04, 0.0]


def test_given_market_missing_from_cache_when_rating_then_raises():
    fee_types = pd.DataFrame({"market_id": ["a"], "fee_type": ["none"]})

    with pytest.raises(ValueError):
        taker_fee_rates(markets(["b"], ["2026-04-02"]), fee_types)
