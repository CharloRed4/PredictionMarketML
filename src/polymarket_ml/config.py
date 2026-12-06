"""Single source of truth for paths and pipeline parameters."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"

HF_REPO_ID = "SII-WANGZJ/Polymarket_data"
RAW_MARKETS_PATH = RAW_DIR / "markets.parquet"
# quant.parquet already expresses every trade from the YES (token1) point of view.
RAW_TRADES_PATH = RAW_DIR / "quant.parquet"

OUTCOME_CERTAINTY_THRESHOLD = 0.99
# Pre-filter on lifetime volume. Lifetime volume >= pre-snapshot volume, so this drops nothing
# that a later pre-snapshot volume filter with the same threshold would keep.
MIN_TOTAL_VOLUME_USD = 1_000.0

# Development sample: markets whose end_date (UTC) falls in this month.
SAMPLE_MONTH = "2026-03"


def markets_filtered_path(full: bool) -> Path:
    suffix = "" if full else f"_sample_{SAMPLE_MONTH}"
    return DATA_DIR / f"markets_filtered{suffix}.parquet"


def trades_filtered_path(full: bool) -> Path:
    suffix = "" if full else f"_sample_{SAMPLE_MONTH}"
    return DATA_DIR / f"trades_filtered{suffix}.parquet"
