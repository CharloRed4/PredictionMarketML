"""Taker fee rate of each market: its fee type from the Gamma API, cached, and the official rates.

Usage: uv run python -m polymarket_ml.fees [--force]
"""

import argparse

import pandas as pd
import requests
from tqdm import tqdm

from polymarket_ml import config
from polymarket_ml.walk_forward import tradable_markets

NO_FEE = "none"


def charged_period(markets: pd.DataFrame) -> pd.Series:
    return markets["snapshot_ts"] >= pd.Timestamp(config.FEES_START_DATE, tz="UTC")


def download_fee_types(market_ids: list[str]) -> pd.DataFrame:
    rows = []
    for start in tqdm(range(0, len(market_ids), config.GAMMA_BATCH_SIZE)):
        batch = market_ids[start : start + config.GAMMA_BATCH_SIZE]
        response = requests.get(
            config.GAMMA_MARKETS_URL,
            params={"id": batch, "closed": "true", "limit": len(batch)},
            timeout=60,
        )
        response.raise_for_status()
        for market in response.json():
            fee_type = market["feeType"] if market["feesEnabled"] else NO_FEE
            rows.append({"market_id": market["id"], "fee_type": fee_type})
    fee_types = pd.DataFrame(rows)
    if set(fee_types["market_id"]) != set(market_ids):
        raise ValueError("the Gamma API did not return every market")
    return fee_types


def taker_fee_rates(markets: pd.DataFrame, fee_types: pd.DataFrame) -> pd.Series:
    """Fee rate of each market at its snapshot: 0 before FEES_START_DATE or without fees."""
    rate_by_type = {NO_FEE: 0.0, **config.TAKER_FEE_RATES}
    unknown = set(fee_types["fee_type"]) - set(rate_by_type)
    if unknown:
        raise ValueError(f"fee types without a rate in config: {unknown}")
    rate_by_market = fee_types.set_index("market_id")["fee_type"].map(rate_by_type)
    rates = markets["market_id"].map(rate_by_market).where(charged_period(markets), 0.0)
    if rates.isna().any():
        raise ValueError("markets without a fee type: run polymarket_ml.fees --force")
    return rates


def tradable_markets_with_fees() -> pd.DataFrame:
    """Markets of the models and backtest, with their fee_rate column."""
    if not config.RAW_FEE_TYPES_PATH.exists():
        raise FileNotFoundError("fee types missing: run python -m polymarket_ml.fees first")
    markets = tradable_markets(pd.read_parquet(config.dataset_path(full=True)))
    return markets.assign(
        fee_rate=taker_fee_rates(markets, pd.read_parquet(config.RAW_FEE_TYPES_PATH))
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="download the fee types again")
    args = parser.parse_args()

    if args.force or not config.RAW_FEE_TYPES_PATH.exists():
        markets = tradable_markets(pd.read_parquet(config.dataset_path(full=True)))
        market_ids = markets.loc[charged_period(markets), "market_id"].tolist()
        download_fee_types(market_ids).to_parquet(config.RAW_FEE_TYPES_PATH, index=False)

    markets = tradable_markets_with_fees()
    charged = markets[charged_period(markets)]
    print(f"{len(charged)} markets since {config.FEES_START_DATE}, by fee rate:")
    print(charged["fee_rate"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
