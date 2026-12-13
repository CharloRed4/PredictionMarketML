"""Single source of truth for paths and pipeline parameters."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"

HF_REPO_ID = "SII-WANGZJ/Polymarket_data"
RAW_MARKETS_PATH = RAW_DIR / "markets.parquet"
RAW_TRADES_PATH = RAW_DIR / "quant.parquet"

CATEGORIES_HF_REPO_ID = "TimeSeventeen/Polymarket-v1"
CATEGORIES_FILE_PATTERNS = ("daily_aligned/*.parquet", "daily_aligned_multi/*.parquet")
RAW_CATEGORIES_SOURCE_DIR = RAW_DIR / "timeseventeen"
RAW_CATEGORIES_PATH = RAW_DIR / "categories.parquet"

OUTCOME_CERTAINTY_THRESHOLD = 0.99
MIN_TOTAL_VOLUME_USD = 1_000.0

SAMPLE_MONTH = "2026-03"

PROCESSED_DIR = DATA_DIR / "processed"
# The snapshot is placed SNAPSHOT_HORIZON_DAYS before the scheduled end_date, which is known in
# advance; placing it before the last trade would use the future to choose when to look.
SNAPSHOT_HORIZON_DAYS = 7
# Recent activity, volatility and spread are measured over this window before the snapshot.
FEATURE_WINDOW_DAYS = 7


FIGURES_DIR = PROJECT_ROOT / "figures"
RANDOM_SEED = 42
# Quantile bins: most prices sit near 0, equal-width bins would put most markets in one bin.
CALIBRATION_BINS = 20
BOOTSTRAP_SAMPLES = 1_000
CONFIDENCE_LEVEL = 0.95
# Decided in #20: per-group curves have fewer markets, so fewer bins keep each point stable.
CALIBRATION_GROUP_BINS = 10
# volume_recent (7 d before the snapshot), not the lifetime volume that includes the future.
CALIBRATION_VOLUME_EDGES_USD = (1_000.0, 10_000.0)
# More than 300 fine labels: the most frequent get a panel each, the rest are pooled.
CALIBRATION_TOP_CATEGORIES = 5
# The TimeSeventeen categories stop here: later snapshots almost never have a category.
CATEGORIES_END_DATE = "2026-04-28"

# Test months with a smaller training set are skipped: 2023 has only ~30 markets a month.
MIN_TRAIN_MARKETS = 1_000

# Decided in #24: C is chosen per test month on the resolved validation markets. Ordered from the
# most regularized, so ties go to the simpler model.
LOGISTIC_C_GRID = (0.01, 0.1, 1.0, 10.0)
# Decided in #25: k chosen like C. A small k gives many probabilities of exactly 0 or 1 (23 % at
# k = 25 on the largest fold), which the validation log-loss punishes. Most smoothed first.
KNN_NEIGHBORS_GRID = (400, 200, 100, 50, 25)
# Decided in #26: on the largest fold every candidate is within 0.003 of validation log-loss and two
# layers do no better than one. Simplest first (strongest penalty, smallest layer) so ties keep it.
MLP_ALPHA_GRID = (1.0, 1e-4)
MLP_HIDDEN_LAYER_GRID = ((16,), (32,))
# Categories with fewer training markets share one "infrequent" column (> 30 categories, long tail).
MIN_CATEGORY_MARKETS = 100

# Decided in #49: 15 % of spread estimates are negative, but a taker crosses at least one tick.
MIN_SPREAD = 0.01
# Decided in #59: volume over the FEATURE_WINDOW_DAYS before the snapshot, known when betting. It
# implies MIN_TOTAL_VOLUME_USD, whose lifetime volume includes trades made after the snapshot.
MIN_RECENT_VOLUME_USD = 1_000.0
# Decided in #58: one test month is full of tennis "Completed Match" markets whose snapshot falls at
# the start of the match. They are kept, but pooled results are also given without that month.
ATYPICAL_TEST_MONTH = "2026-09"
# Decided in #61: taker fee per share = rate * p * (1 - p), p being the price paid. Fees cover
# most categories since 2026-03-30; earlier ones (some crypto and sports markets) are ignored.
FEES_START_DATE = "2026-03-30"
GAMMA_MARKETS_URL = "https://gamma-api.polymarket.com/markets"
GAMMA_BATCH_SIZE = 50
RAW_FEE_TYPES_PATH = RAW_DIR / "market_fee_types.parquet"
# Official rates before the 2026-11-20 change, which is after our last market. The API now returns
# the new rates, so only the fee type is taken from it. Sports: v2 until 2026-07-10, then v3.
TAKER_FEE_RATES = {
    "crypto_fees_v2": 0.07,
    "culture_fees": 0.05,
    "economics_fees": 0.05,
    "finance_prices_fees": 0.04,
    "general_fees": 0.05,
    "mentions_fees": 0.04,
    "politics_fees": 0.04,
    "sports_fees_v2": 0.03,
    "sports_fees_v3": 0.05,
    "tech_fees": 0.04,
    "weather_fees": 0.05,
    "zero_fees": 0.0,
}
# Minimum expected gain per share to bet; provisional, to be tuned on validation months (#36).
BET_THRESHOLD = 0.02
KELLY_FRACTION = 0.25
INITIAL_CAPITAL_USD = 1_000.0
# Reference strategies have no probability of their own, so no Kelly sizing: a fixed share of
# capital per bet, close to the model's median Kelly stake (~1.2 %).
REFERENCE_STAKE_FRACTION = 0.01
# Decided in #60: main results use the same stake on every bet, so returns do not compound. The
# amount only scales the dollar gains, not the return per dollar.
FIXED_STAKE_USD = 10.0
# Decided in #60: a strategy whose capital ever falls below this share of the initial capital is
# ruined; its Sharpe and annualized return mean nothing and are not reported.
RUINED_CAPITAL_SHARE = 0.01
# Candidate bet thresholds, chosen month by month on validation (#36); "no bet" is always a choice.
THRESHOLD_GRID = (0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2)
# Spread hypotheses: the half-spread paid is multiplied by each factor (0 = no spread); decisions
# still use the estimated spread.
SPREAD_MULTIPLIERS = (0.0, 0.5, 1.0, 1.5, 2.0)
# Shuffles of each feature averaged in the permutation importance (#37).
IMPORTANCE_REPEATS = 5


def dataset_path(full: bool) -> Path:
    suffix = "" if full else f"_sample_{SAMPLE_MONTH}"
    return PROCESSED_DIR / f"dataset{suffix}.parquet"


def markets_filtered_path(full: bool) -> Path:
    suffix = "" if full else f"_sample_{SAMPLE_MONTH}"
    return DATA_DIR / f"markets_filtered{suffix}.parquet"


def trades_filtered_path(full: bool) -> Path:
    suffix = "" if full else f"_sample_{SAMPLE_MONTH}"
    return DATA_DIR / f"trades_filtered{suffix}.parquet"
