import pandas as pd
import pytest

from polymarket_ml.ingestion import connect
from polymarket_ml.snapshots import build_snapshots

END_DATE = pd.Timestamp("2026-03-31", tz="UTC")
SNAPSHOT_TS = END_DATE - pd.Timedelta(days=7)


def write_market(path) -> None:
    market = {
        "market_id": ["m1"],
        "event_id": ["e1"],
        "end_date": [END_DATE],
        "market_type": ["binary"],
        "category": ["Sports"],
        "y": [1],
    }
    pd.DataFrame(market).to_parquet(path)


def write_trades(path, trades: list[tuple[str, float, float, str]]) -> None:
    rows = []
    for offset, price, usd_amount, side in trades:
        rows.append(
            {
                "market_id": "m1",
                "trade_ts": SNAPSHOT_TS + pd.Timedelta(offset),
                "price": price,
                "usd_amount": usd_amount,
                "side": side,
            }
        )
    pd.DataFrame(rows).to_parquet(path)


@pytest.fixture
def snapshot_of(tmp_path):
    def build(trades: list[tuple[str, float, float, str]]) -> pd.DataFrame:
        write_market(tmp_path / "markets.parquet")
        write_trades(tmp_path / "trades.parquet", trades)
        return build_snapshots(connect(), tmp_path / "markets.parquet", tmp_path / "trades.parquet")

    return build


def test_given_trades_after_snapshot_when_building_snapshot_then_features_ignore_them(snapshot_of):
    snapshots = snapshot_of(
        [
            ("-2D", 0.30, 100.0, "BUY"),
            ("-1D", 0.40, 50.0, "SELL"),
            ("1h", 0.95, 10_000.0, "BUY"),
            ("6D", 0.99, 10_000.0, "BUY"),
        ]
    )

    row = snapshots.iloc[0]
    assert row["price_last"] == 0.40
    assert row["volume_recent"] == 150.0
    assert row["n_trades_recent"] == 2
    assert row["market_age_days"] == 2
    assert row["snapshot_ts"] == SNAPSHOT_TS
    assert row["close_ts"] == SNAPSHOT_TS + pd.Timedelta("6D")


def test_given_trades_older_than_window_when_building_snapshot_then_recent_stats_exclude_them(
    snapshot_of,
):
    snapshots = snapshot_of(
        [
            ("-30D", 0.10, 500.0, "BUY"),
            ("-1D", 0.40, 50.0, "BUY"),
            ("1D", 0.50, 10.0, "BUY"),
        ]
    )

    row = snapshots.iloc[0]
    assert row["volume_recent"] == 50.0
    assert row["n_trades_recent"] == 1


def test_given_zero_dollar_last_trade_when_building_snapshot_then_last_price_skips_it(snapshot_of):
    snapshots = snapshot_of(
        [
            ("-2D", 0.40, 50.0, "BUY"),
            ("-1h", 0.001, 0.0, "SELL"),
            ("1D", 0.50, 10.0, "BUY"),
        ]
    )

    assert snapshots.iloc[0]["price_last"] == 0.40


def test_given_market_closed_before_snapshot_when_building_snapshot_then_market_excluded(
    snapshot_of,
):
    snapshots = snapshot_of([("-3D", 0.40, 50.0, "BUY"), ("-1D", 0.99, 50.0, "BUY")])

    assert snapshots.empty


def test_given_market_without_trade_before_snapshot_when_building_snapshot_then_market_excluded(
    snapshot_of,
):
    snapshots = snapshot_of([("1D", 0.40, 50.0, "BUY")])

    assert snapshots.empty
