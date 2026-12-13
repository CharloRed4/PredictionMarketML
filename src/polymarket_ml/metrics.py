"""Brier and log-loss, the raw market baseline on the walk-forward test months, backtest metrics.

Usage: uv run python -m polymarket_ml.metrics
"""

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

from polymarket_ml import config
from polymarket_ml.walk_forward import Fold, monthly_folds, reporting_periods, tradable_markets


def probability_scores(outcomes: pd.Series, probabilities: pd.Series) -> dict[str, float]:
    if outcomes.isna().any():
        raise ValueError("outcomes contain NaN")

    if not probabilities.between(0, 1).all():
        raise ValueError("probabilities must be in [0, 1] and not NaN")

    return {
        "brier": brier_score_loss(outcomes, probabilities),
        "log_loss": log_loss(outcomes, probabilities, labels=[0, 1]),
    }


def market_baseline(folds: list[Fold]) -> pd.DataFrame:
    """Scores of the raw price on each test month, then pooled over each reporting period."""
    rows = []
    test_sets = []

    for fold in folds:
        scores = probability_scores(fold.test["y"], fold.test["price_last"])
        rows.append({"test_month": str(fold.test_month), "n_markets": len(fold.test), **scores})
        test_sets.append(fold.test.assign(test_month=str(fold.test_month)))

    for period, pooled in reporting_periods(pd.concat(test_sets)).items():
        scores = probability_scores(pooled["y"], pooled["price_last"])
        rows.append({"test_month": period, "n_markets": len(pooled), **scores})

    return pd.DataFrame(rows)


def annualized_return(capital: pd.DataFrame, initial_capital: float) -> float:
    days = (capital["timestamp"].iloc[-1] - capital["timestamp"].iloc[0]).total_seconds() / 86_400
    growth = capital["capital_usd"].iloc[-1] / initial_capital
    return growth ** (365.25 / days) - 1


def sharpe_ratio(capital: pd.DataFrame) -> float:
    """Annualized Sharpe of daily capital changes (risk-free rate 0; open stakes valued at cost)."""
    daily = capital.set_index("timestamp")["capital_usd"].resample("D").last().ffill()
    returns = daily.pct_change().dropna()
    return returns.mean() / returns.std() * np.sqrt(365.25)


def max_drawdown(capital: pd.DataFrame) -> float:
    """Largest fall from a previous peak, as a negative fraction of that peak."""
    values = capital["capital_usd"]
    return (values / values.cummax() - 1).min()


def return_per_dollar(ledger: pd.DataFrame) -> float:
    return (ledger["payout_usd"] - ledger["stake_usd"]).sum() / ledger["stake_usd"].sum()


def financial_metrics(
    ledger: pd.DataFrame, capital: pd.DataFrame, initial_capital: float
) -> dict[str, float]:
    """Backtest summary; a bet counts only if it got a stake (cash can run out)."""
    funded = ledger[ledger["stake_usd"] > 0]
    final_capital = capital["capital_usd"].iloc[-1]
    return {
        "final_capital_usd": final_capital,
        "total_return": final_capital / initial_capital - 1,
        "annualized_return": annualized_return(capital, initial_capital),
        "sharpe": sharpe_ratio(capital),
        "max_drawdown": max_drawdown(capital),
        "return_per_dollar": return_per_dollar(funded),
        "n_bets": len(funded),
        "win_rate": (funded["payout_usd"] > 0).mean(),
    }


def main() -> None:
    snapshots = tradable_markets(pd.read_parquet(config.dataset_path(full=True)))
    folds = monthly_folds(snapshots, config.MIN_TRAIN_MARKETS)

    print(market_baseline(folds).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
