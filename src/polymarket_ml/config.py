"""Single source of truth for paths and pipeline parameters."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"

HF_REPO_ID = "SII-WANGZJ/Polymarket_data"
RAW_MARKETS_PATH = RAW_DIR / "markets.parquet"
# quant.parquet already expresses every trade from the YES (token1) point of view.
RAW_TRADES_PATH = RAW_DIR / "quant.parquet"

# Categories come from a second dataset, joined on condition_id. It stops on 2026-04-28,
# so later markets have no category.
CATEGORIES_HF_REPO_ID = "TimeSeventeen/Polymarket-v1"
# Downloaded rather than read over hf://: remote reads cost several requests per file and hit
# HuggingFace's 5,000 requests / 5 min limit (HTTP 429).
CATEGORIES_FILE_PATTERNS = ("daily_aligned/*.parquet", "daily_aligned_multi/*.parquet")
RAW_CATEGORIES_SOURCE_DIR = RAW_DIR / "timeseventeen"
RAW_CATEGORIES_PATH = RAW_DIR / "categories.parquet"

OUTCOME_CERTAINTY_THRESHOLD = 0.99
# Pre-filter on lifetime volume. Lifetime volume >= pre-snapshot volume, so this drops nothing
# that a later pre-snapshot volume filter with the same threshold would keep.
MIN_TOTAL_VOLUME_USD = 1_000.0

# Development sample: markets whose end_date (UTC) falls in this month.
SAMPLE_MONTH = "2026-03"


PROCESSED_DIR = DATA_DIR / "processed"
# The snapshot is placed SNAPSHOT_HORIZON_DAYS before the scheduled end_date, which is known in
# advance; placing it before the last trade would use the future to choose when to look.
SNAPSHOT_HORIZON_DAYS = 7
# Recent activity, volatility and spread are measured over this window before the snapshot.
FEATURE_WINDOW_DAYS = 7


def dataset_path(full: bool) -> Path:
    suffix = "" if full else f"_sample_{SAMPLE_MONTH}"
    return PROCESSED_DIR / f"dataset{suffix}.parquet"


def markets_filtered_path(full: bool) -> Path:
    suffix = "" if full else f"_sample_{SAMPLE_MONTH}"
    return DATA_DIR / f"markets_filtered{suffix}.parquet"


def trades_filtered_path(full: bool) -> Path:
    suffix = "" if full else f"_sample_{SAMPLE_MONTH}"
    return DATA_DIR / f"trades_filtered{suffix}.parquet"
