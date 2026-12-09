"""Download the raw Polymarket files and reduce them to the markets and trades we study.

Usage: uv run python -m polymarket_ml.ingestion [--full] [--force]
"""

import argparse
import ast
from pathlib import Path

import duckdb
import pandas as pd
from huggingface_hub import hf_hub_download, snapshot_download

from polymarket_ml import config


def download_raw() -> None:
    for path in (config.RAW_MARKETS_PATH, config.RAW_TRADES_PATH):
        if not path.exists():
            hf_hub_download(
                config.HF_REPO_ID, path.name, repo_type="dataset", local_dir=config.RAW_DIR
            )


def outcome_to_label(outcome_prices: str) -> int | None:
    """Map final ['yes_price', 'no_price'] to 1 (YES won), 0 (NO won) or None (no winner)."""

    prices = []
    for price_text in ast.literal_eval(outcome_prices):
        prices.append(float(price_text))

    if not prices:
        return None

    if len(prices) != 2:
        raise ValueError(f"Expected two outcome prices, got {outcome_prices!r}")

    yes_price = prices[0]

    if yes_price >= config.OUTCOME_CERTAINTY_THRESHOLD:
        return 1

    if yes_price <= 1 - config.OUTCOME_CERTAINTY_THRESHOLD:
        return 0

    return None


def connect() -> duckdb.DuckDBPyConnection:
    connection = duckdb.connect()
    connection.execute("SET TimeZone = 'UTC'")
    return connection


def download_categories(connection: duckdb.DuckDBPyConnection) -> None:
    if config.RAW_CATEGORIES_PATH.exists():
        return

    snapshot_download(
        config.CATEGORIES_HF_REPO_ID,
        repo_type="dataset",
        allow_patterns=list(config.CATEGORIES_FILE_PATTERNS),
        local_dir=config.RAW_CATEGORIES_SOURCE_DIR,
    )

    source_files = []
    for pattern in config.CATEGORIES_FILE_PATTERNS:
        source_files.append(str(config.RAW_CATEGORIES_SOURCE_DIR / pattern))

    categories = connection.execute(
        "SELECT DISTINCT condition_id, category_refined AS category FROM read_parquet($files)",
        {"files": source_files},
    ).df()

    assert categories["condition_id"].is_unique, "a condition_id has several categories"

    categories.to_parquet(config.RAW_CATEGORIES_PATH, index=False)


def filter_markets(connection: duckdb.DuckDBPyConnection, full: bool) -> pd.DataFrame:
    # answer1 = 'Yes' guarantees token1 is the YES token, which quant.parquet prices are based on.
    sample_clause = "" if full else "AND strftime(end_date, '%Y-%m') = $sample_month"

    query = f"""
        SELECT markets.id AS market_id, event_id, question, created_at, end_date,
               CASE WHEN neg_risk = 1 THEN 'multi' ELSE 'binary' END AS market_type,
               volume AS volume_total_usd, categories.category, outcome_prices
        FROM read_parquet($path) AS markets
        LEFT JOIN read_parquet($categories_path) AS categories USING (condition_id)
        WHERE closed = 1 AND answer1 = 'Yes' AND answer2 = 'No'
          AND volume >= $min_volume {sample_clause}
    """

    parameters = {
        "path": str(config.RAW_MARKETS_PATH),
        "categories_path": str(config.RAW_CATEGORIES_PATH),
        "min_volume": config.MIN_TOTAL_VOLUME_USD,
    }

    if not full:
        parameters["sample_month"] = config.SAMPLE_MONTH

    markets = connection.execute(query, parameters).df()
    markets["y"] = markets["outcome_prices"].map(outcome_to_label)
    markets = markets.dropna(subset=["y"]).drop(columns="outcome_prices")
    markets["y"] = markets["y"].astype("int8")

    assert markets["market_id"].is_unique, "duplicate market_id in markets.parquet"
    assert markets[["market_id", "event_id", "end_date"]].notna().all().all()

    return markets.reset_index(drop=True)


def extract_trades(
    connection: duckdb.DuckDBPyConnection, markets_path: Path, output_path: Path
) -> None:
    connection.execute(
        """
        COPY (
            SELECT trades.market_id, to_timestamp(trades.timestamp) AS trade_ts,
                   trades.price, trades.usd_amount, trades.side
            FROM read_parquet($trades_path) AS trades
            SEMI JOIN read_parquet($markets_path) AS markets USING (market_id)
        ) TO $output_path (FORMAT parquet, COMPRESSION zstd)
        """,
        {
            "trades_path": str(config.RAW_TRADES_PATH),
            "markets_path": str(markets_path),
            "output_path": str(output_path),
        },
    )

    price_min, price_max = connection.execute(
        "SELECT min(price), max(price) FROM read_parquet($path)", {"path": str(output_path)}
    ).fetchall()[0]

    assert 0 <= price_min and price_max <= 1, f"prices outside [0, 1]: {price_min}, {price_max}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--full", action="store_true", help="all months instead of the sample")
    parser.add_argument("--force", action="store_true", help="recompute existing outputs")
    args = parser.parse_args()

    download_raw()
    connection = connect()
    download_categories(connection)
    markets_path = config.markets_filtered_path(args.full)
    trades_path = config.trades_filtered_path(args.full)

    if args.force or not markets_path.exists():
        markets = filter_markets(connection, args.full)
        markets.to_parquet(markets_path, index=False)
        print(f"{len(markets):,} markets -> {markets_path}")

    if args.force or not trades_path.exists():
        extract_trades(connection, markets_path, trades_path)
        print(f"trades -> {trades_path}")


if __name__ == "__main__":
    main()
