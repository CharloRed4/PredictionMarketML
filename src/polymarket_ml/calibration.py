"""Calibration of raw market prices: does a price of p resolve YES p% of the time?

Usage: uv run python -m polymarket_ml.calibration [--full]
"""

import argparse

import numpy as np
import pandas as pd

from polymarket_ml import config
from polymarket_ml.plotting import MARKET_COLOR, REFERENCE_COLOR, plt, save_figure


def quantile_bin_edges(prices: pd.Series, n_bins: int) -> np.ndarray:
    edges = np.unique(np.quantile(prices, np.linspace(0, 1, n_bins + 1)))
    edges[0] = 0.0
    edges[-1] = 1.0
    return edges


def calibration_table(prices: pd.Series, outcomes: pd.Series, edges: np.ndarray) -> pd.DataFrame:
    bins = pd.cut(prices, edges, include_lowest=True, labels=False)
    table = pd.DataFrame({"bin": bins, "price": prices, "y": outcomes}).groupby("bin")
    return table.agg(
        mean_price=("price", "mean"), yes_frequency=("y", "mean"), n_markets=("y", "size")
    )


def bootstrap_interval(
    snapshots: pd.DataFrame, edges: np.ndarray, n_samples: int, seed: int
) -> pd.DataFrame:
    """Confidence interval of the YES frequency per bin, resampling whole events.

    Markets of one event (e.g. each candidate of an election) are not independent: resampling
    them one by one would give intervals that are too narrow.
    """
    bins = pd.cut(snapshots["price_last"], edges, include_lowest=True, labels=False)
    per_event = pd.DataFrame({"event_id": snapshots["event_id"], "bin": bins, "y": snapshots["y"]})
    grouped = per_event.groupby(["event_id", "bin"])["y"]
    yes_counts = grouped.sum().unstack(fill_value=0).to_numpy()
    market_counts = grouped.size().unstack(fill_value=0).to_numpy()

    generator = np.random.default_rng(seed)
    n_events = len(yes_counts)
    frequencies = []
    for _ in range(n_samples):
        weights = np.bincount(generator.integers(n_events, size=n_events), minlength=n_events)
        frequencies.append((weights @ yes_counts) / (weights @ market_counts))

    alpha = (1 - config.CONFIDENCE_LEVEL) / 2
    low, high = np.nanquantile(np.array(frequencies), [alpha, 1 - alpha], axis=0)
    return pd.DataFrame({"low": low, "high": high})


def plot_calibration(table: pd.DataFrame, title: str) -> plt.Figure:
    figure, axis = plt.subplots()
    axis.plot([0, 1], [0, 1], linestyle="--", color=REFERENCE_COLOR, label="Calibration parfaite")
    axis.errorbar(
        table["mean_price"],
        table["yes_frequency"],
        yerr=[table["yes_frequency"] - table["low"], table["high"] - table["yes_frequency"]],
        fmt="o",
        color=MARKET_COLOR,
        capsize=3,
        label="Marché (IC 95 %)",
    )
    axis.set_xlabel("Prix du OUI 7 jours avant la fin prévue")
    axis.set_ylabel("Fréquence observée du OUI")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_title(title)
    axis.legend(loc="upper left")
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--full", action="store_true", help="all months instead of the sample")
    args = parser.parse_args()

    snapshots = pd.read_parquet(config.dataset_path(args.full))
    edges = quantile_bin_edges(snapshots["price_last"], config.CALIBRATION_BINS)
    table = calibration_table(snapshots["price_last"], snapshots["y"], edges)
    interval = bootstrap_interval(snapshots, edges, config.BOOTSTRAP_SAMPLES, config.RANDOM_SEED)
    table = table.join(interval)

    suffix = "" if args.full else f"_sample_{config.SAMPLE_MONTH}"
    title = f"{len(snapshots):,} marchés".replace(",", " ")
    save_figure(plot_calibration(table, title), f"calibration_global{suffix}")
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
