"""Calibration of raw market prices: does a price of p resolve YES p% of the time?

Global curve, then one panel per group: recent volume, category, market type.

Usage: uv run python -m polymarket_ml.calibration [--full]
"""

import argparse
import math

import numpy as np
import pandas as pd

from polymarket_ml import config
from polymarket_ml.metrics import probability_scores
from polymarket_ml.plotting import MARKET_COLOR, REFERENCE_COLOR, plt, save_figure

OTHER_CATEGORIES = "Autres"
MARKET_TYPE_LABELS = {"binary": "Binaire simple", "multi": "Multi-issues"}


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


def calibrated_table(
    snapshots: pd.DataFrame, n_bins: int, n_samples: int, seed: int
) -> pd.DataFrame:
    """Calibration table on quantile bins of these markets, with the event bootstrap interval."""
    edges = quantile_bin_edges(snapshots["price_last"], n_bins)
    table = calibration_table(snapshots["price_last"], snapshots["y"], edges)
    return table.join(bootstrap_interval(snapshots, edges, n_samples, seed))


def french_count(count: float) -> str:
    return f"{count:,.0f}".replace(",", " ")


def volume_groups(volume_recent: pd.Series, edges_usd: tuple[float, float]) -> pd.Series:
    """Recent-volume tranche of each market; a volume on an edge goes to the higher tranche."""
    if volume_recent.isna().any():
        raise ValueError("volume_recent contains NaN")
    low, high = edges_usd
    labels = [
        f"< {french_count(low)} $",
        f"{french_count(low)} – {french_count(high)} $",
        f"{french_count(high)} $ et plus",
    ]
    return pd.cut(volume_recent, [-np.inf, low, high, np.inf], right=False, labels=labels)


def category_groups(snapshots: pd.DataFrame, end_date: str, top_n: int) -> pd.Series:
    """Category of each market snapshotted before end_date; the less frequent ones are pooled.

    Only the markets kept are in the index: later snapshots almost never have a category.
    """
    before_end = snapshots[snapshots["snapshot_ts"] < pd.Timestamp(end_date, tz="UTC")]
    # A handful of markets (6 of 39 297) have no category even before end_date: left out.
    categories = before_end["category"].dropna()
    top = list(categories.value_counts().index[:top_n])
    pooled = categories.where(categories.isin(top), OTHER_CATEGORIES)
    return pd.Series(
        pd.Categorical(pooled, categories=[*top, OTHER_CATEGORIES]), index=pooled.index
    )


def market_type_groups(market_type: pd.Series) -> pd.Series:
    unknown = set(market_type.unique()) - set(MARKET_TYPE_LABELS)
    if unknown:
        raise ValueError(f"unknown market_type values: {unknown}")
    labels = list(MARKET_TYPE_LABELS.values())
    return pd.Series(
        pd.Categorical(market_type.map(MARKET_TYPE_LABELS), categories=labels),
        index=market_type.index,
    )


def grouped_calibration(
    snapshots: pd.DataFrame, groups: pd.Series, n_bins: int, n_samples: int, seed: int
) -> dict[str, pd.DataFrame]:
    """One calibration table per group, each on its own markets only, in the groups' order."""
    tables = {}
    members = snapshots.loc[groups.index]
    for group, group_snapshots in members.groupby(groups, observed=True, sort=True):
        tables[str(group)] = calibrated_table(group_snapshots, n_bins, n_samples, seed)
    return tables


def group_summary(snapshots: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    rows = []
    members = snapshots.loc[groups.index]
    for group, group_snapshots in members.groupby(groups, observed=True, sort=True):
        scores = probability_scores(group_snapshots["y"], group_snapshots["price_last"])
        rows.append(
            {
                "group": group,
                "n_markets": len(group_snapshots),
                "n_events": group_snapshots["event_id"].nunique(),
                "yes_rate": group_snapshots["y"].mean(),
                "brier_market": scores["brier"],
            }
        )
    return pd.DataFrame(rows)


def draw_calibration(axis: plt.Axes, table: pd.DataFrame, title: str) -> None:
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


def plot_calibration(table: pd.DataFrame, title: str) -> plt.Figure:
    figure, axis = plt.subplots()
    draw_calibration(axis, table, title)
    axis.legend(loc="upper left")
    return figure


def plot_calibration_grid(tables: dict[str, pd.DataFrame], title: str) -> plt.Figure:
    """Small multiples: one calibration panel per group, sharing both axes."""
    n_columns = min(3, len(tables))
    n_rows = math.ceil(len(tables) / n_columns)
    figure, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(4 * n_columns, 4 * n_rows),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    flat_axes = axes.flatten()
    for axis, (group, table) in zip(flat_axes, tables.items(), strict=False):
        n_markets = int(table["n_markets"].sum())
        draw_calibration(axis, table, f"{group}\n{french_count(n_markets)} marchés")
        axis.label_outer()
    for axis in flat_axes[len(tables) :]:
        axis.set_visible(False)
    flat_axes[0].legend(loc="upper left", fontsize="small")
    figure.suptitle(title)
    figure.tight_layout()
    return figure


def report_groups(snapshots: pd.DataFrame, groups: pd.Series, title: str, figure_name: str) -> None:
    tables = grouped_calibration(
        snapshots,
        groups,
        config.CALIBRATION_GROUP_BINS,
        config.BOOTSTRAP_SAMPLES,
        config.RANDOM_SEED,
    )
    save_figure(plot_calibration_grid(tables, title), figure_name)
    print(title)
    print(group_summary(snapshots, groups).round(4).to_string(index=False))
    for group, table in tables.items():
        with_bias = table.assign(bias_points=(table["mean_price"] - table["yes_frequency"]) * 100)
        print(f"\n{group}")
        print(with_bias.round(3).to_string())
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--full", action="store_true", help="all months instead of the sample")
    args = parser.parse_args()

    snapshots = pd.read_parquet(config.dataset_path(args.full))
    suffix = "" if args.full else f"_sample_{config.SAMPLE_MONTH}"

    table = calibrated_table(
        snapshots, config.CALIBRATION_BINS, config.BOOTSTRAP_SAMPLES, config.RANDOM_SEED
    )
    title = f"{french_count(len(snapshots))} marchés"
    save_figure(plot_calibration(table, title), f"calibration_global{suffix}")
    print(table.round(3).to_string())
    print()

    report_groups(
        snapshots,
        volume_groups(snapshots["volume_recent"], config.CALIBRATION_VOLUME_EDGES_USD),
        "Par volume des 7 jours avant l'instantané",
        f"calibration_volume{suffix}",
    )

    categories = category_groups(
        snapshots, config.CATEGORIES_END_DATE, config.CALIBRATION_TOP_CATEGORIES
    )
    report_groups(
        snapshots,
        categories,
        f"Par catégorie (instantanés avant le {config.CATEGORIES_END_DATE})",
        f"calibration_category{suffix}",
    )

    report_groups(
        snapshots,
        market_type_groups(snapshots["market_type"]),
        "Par type de marché",
        f"calibration_market_type{suffix}",
    )


if __name__ == "__main__":
    main()
