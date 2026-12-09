"""Build the modelling table: one row per market, described as it looked at its snapshot.

Usage: uv run python -m polymarket_ml.snapshots [--full] [--force]
"""

import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from polymarket_ml import config
from polymarket_ml.ingestion import connect

SNAPSHOT_QUERY = """
    WITH markets AS (
        SELECT market_id, event_id, market_type, category, y,
               end_date - to_days($horizon_days) AS snapshot_ts
        FROM read_parquet($markets_path)
    ),
    -- Zero-dollar fills are dust at extreme prices: they would distort the last price.
    trades AS (
        SELECT * FROM read_parquet($trades_path) WHERE usd_amount > 0
    ),
    closes AS (
        SELECT market_id, max(trade_ts) AS close_ts FROM trades GROUP BY market_id
    ),
    before_snapshot AS (
        SELECT trades.*, markets.snapshot_ts
        FROM trades JOIN markets USING (market_id)
        WHERE trades.trade_ts < markets.snapshot_ts
    ),
    last_prices AS (
        -- Several fills can share a second: ordering on price too keeps the result reproducible.
        SELECT market_id, last(price ORDER BY trade_ts, price) AS price_last,
               min(trade_ts) AS first_trade_ts
        FROM before_snapshot GROUP BY market_id
    ),
    recent AS (
        SELECT market_id, price, usd_amount, side,
               price - lag(price) OVER (PARTITION BY market_id ORDER BY trade_ts, price)
                   AS price_change
        FROM before_snapshot
        WHERE trade_ts >= snapshot_ts - to_days($window_days)
    ),
    recent_stats AS (
        -- side is the taker's direction: takers buy at the ask and sell at the bid.
        SELECT market_id,
               sum(usd_amount) AS volume_recent,
               count(*) AS n_trades_recent,
               stddev_samp(price_change) AS volatility_recent,
               avg(price) FILTER (WHERE side = 'BUY') - avg(price) FILTER (WHERE side = 'SELL')
                   AS spread_est
        FROM recent GROUP BY market_id
    )
    SELECT markets.market_id, markets.event_id, markets.snapshot_ts, closes.close_ts,
           last_prices.price_last,
           coalesce(recent_stats.volume_recent, 0) AS volume_recent,
           coalesce(recent_stats.n_trades_recent, 0) AS n_trades_recent,
           recent_stats.volatility_recent,
           recent_stats.spread_est,
           -- created_at is sometimes later than the first trade (once by two years).
           date_diff('second', last_prices.first_trade_ts, markets.snapshot_ts) / 86400
               AS market_age_days,
           markets.market_type, markets.category, markets.y
    FROM markets
    JOIN closes USING (market_id)
    JOIN last_prices USING (market_id)
    LEFT JOIN recent_stats USING (market_id)
    -- A market already closed at the snapshot cannot be bet on (known at snapshot time).
    WHERE closes.close_ts > markets.snapshot_ts
    ORDER BY markets.market_id
"""


def build_snapshots(
    connection: duckdb.DuckDBPyConnection, markets_path: Path, trades_path: Path
) -> pd.DataFrame:
    snapshots = connection.execute(
        SNAPSHOT_QUERY,
        {
            "markets_path": str(markets_path),
            "trades_path": str(trades_path),
            "horizon_days": config.SNAPSHOT_HORIZON_DAYS,
            "window_days": config.FEATURE_WINDOW_DAYS,
        },
    ).df()

    snapshots["logit_price"] = np.log(snapshots["price_last"] / (1 - snapshots["price_last"]))

    assert snapshots["market_id"].is_unique, "duplicate market_id in snapshots"
    assert snapshots["y"].notna().all(), "missing y"
    assert snapshots["price_last"].between(0, 1, inclusive="neither").all(), "price outside (0, 1)"
    assert (snapshots["snapshot_ts"] < snapshots["close_ts"]).all(), "snapshot after close"

    return snapshots


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--full", action="store_true", help="all months instead of the sample")
    parser.add_argument("--force", action="store_true", help="recompute existing output")
    args = parser.parse_args()

    output_path = config.dataset_path(args.full)
    if output_path.exists() and not args.force:
        return

    snapshots = build_snapshots(
        connect(),
        config.markets_filtered_path(args.full),
        config.trades_filtered_path(args.full),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    snapshots.to_parquet(output_path, index=False)
    print(f"{len(snapshots):,} markets -> {output_path}")


if __name__ == "__main__":
    main()
