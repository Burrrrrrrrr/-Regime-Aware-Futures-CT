from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

ENV_COLORS = {
    "S0_TrendFriendly": "#2f9e44",
    "S1_ChoppyRangeBound": "#f08c00",
    "S2_CarryFriendly": "#1971c2",
    "S3_LowVolCompression": "#7048e8",
}

STRESS_HIGH = "S_STRESS_HighVolMarginLiquidity"
STRESS_COLOR = "#d9480f"


def load_stage_data(project_root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    price = pd.read_parquet(project_root / "outputs/stage1_tradable_futures_panel/research_continuous_panel.parquet")
    env = pd.read_parquet(project_root / "outputs/stage4_regime_models/environment_regime_timeline.parquet")
    stress = pd.read_parquet(project_root / "outputs/stage4_regime_models/stress_regime_timeline.parquet")
    for frame in [price, env, stress]:
        frame["trade_date"] = pd.to_datetime(frame["trade_date"], errors="coerce")
    return price, env, stress


def contiguous_segments(labels: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp, str]]:
    labels = labels.dropna()
    if labels.empty:
        return []
    dates = pd.DatetimeIndex(labels.index)
    values = labels.astype(str).to_numpy()
    segments = []
    start = dates[0]
    current = values[0]
    for pos in range(1, len(values)):
        if values[pos] != current:
            segments.append((start, dates[pos - 1], current))
            start = dates[pos]
            current = values[pos]
    segments.append((start, dates[-1], current))
    return segments


def shade_environment(ax: plt.Axes, env_by_date: pd.Series) -> None:
    for start, end, label in contiguous_segments(env_by_date):
        ax.axvspan(start, end + pd.Timedelta(days=1), color=ENV_COLORS.get(label, "#868e96"), alpha=0.13, lw=0)


def shade_stress(ax: plt.Axes, stress_by_date: pd.Series) -> None:
    high = stress_by_date.eq(STRESS_HIGH)
    if high.empty or not bool(high.any()):
        return
    for start, end, label in contiguous_segments(high.astype(int).map({1: "high", 0: "normal"})):
        if label == "high":
            ax.axvspan(start, end + pd.Timedelta(days=1), color=STRESS_COLOR, alpha=0.10, lw=0)


def normalized_price(frame: pd.DataFrame) -> pd.Series:
    close = frame.set_index("trade_date")["continuous_close"].astype(float).sort_index()
    close = close.replace([np.inf, -np.inf], np.nan).dropna()
    if close.empty:
        return close
    return close / close.iloc[0]


def representative_instruments(price: pd.DataFrame) -> list[str]:
    preferred = ["CU", "RB", "SC", "IF", "T", "CF"]
    available = set(price["instrument"].dropna().astype(str).unique())
    selected = [instrument for instrument in preferred if instrument in available]
    by_sector = (
        price[["sector", "instrument"]]
        .drop_duplicates()
        .sort_values(["sector", "instrument"])
        .groupby("sector")["instrument"]
        .first()
        .astype(str)
        .tolist()
    )
    for instrument in by_sector:
        if instrument not in selected:
            selected.append(instrument)
    return selected[:6]


def plot_representatives(
    price: pd.DataFrame,
    env: pd.DataFrame,
    stress: pd.DataFrame,
    instruments: list[str],
    out_path: Path,
    start: pd.Timestamp | None,
    end: pd.Timestamp | None,
) -> None:
    env_by_date = env.set_index("trade_date")["state"].sort_index()
    stress_by_date = stress.set_index("trade_date")["state"].sort_index()
    if start is None:
        start = env_by_date.index.min()
    if end is None:
        end = env_by_date.index.max()
    env_by_date = env_by_date.loc[(env_by_date.index >= start) & (env_by_date.index <= end)]
    stress_by_date = stress_by_date.loc[(stress_by_date.index >= start) & (stress_by_date.index <= end)]
    fig, axes = plt.subplots(len(instruments), 1, figsize=(15, 2.15 * len(instruments)), sharex=True, constrained_layout=True)
    if len(instruments) == 1:
        axes = [axes]
    for ax, instrument in zip(axes, instruments):
        panel = price.loc[
            price["instrument"].astype(str).eq(instrument)
            & (price["trade_date"] >= start)
            & (price["trade_date"] <= end)
        ].copy()
        series = normalized_price(panel)
        shade_environment(ax, env_by_date)
        shade_stress(ax, stress_by_date)
        ax.plot(series.index, series.to_numpy(), color="#212529", lw=1.35, label=instrument)
        sector = panel["sector"].dropna().iloc[0] if not panel.empty and panel["sector"].notna().any() else ""
        ax.set_ylabel(f"{instrument}\n{sector}", rotation=0, ha="right", va="center", labelpad=46, fontsize=9)
        ax.grid(True, axis="y", color="#dee2e6", lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_title("Stage4 Regime Overlay on Representative Continuous Futures", loc="left", fontsize=14, fontweight="bold")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=color, alpha=0.25, label=label)
        for label, color in ENV_COLORS.items()
    ]
    handles.append(plt.Rectangle((0, 0), 1, 1, color=STRESS_COLOR, alpha=0.25, label="Stress high"))
    axes[0].legend(handles=handles, ncol=3, fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.42))
    axes[-1].xaxis.set_major_locator(mdates.YearLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_all_instruments(
    price: pd.DataFrame,
    env: pd.DataFrame,
    stress: pd.DataFrame,
    out_path: Path,
    start: pd.Timestamp | None,
    end: pd.Timestamp | None,
) -> None:
    instruments = sorted(price["instrument"].dropna().astype(str).unique())
    env_by_date = env.set_index("trade_date")["state"].sort_index()
    stress_by_date = stress.set_index("trade_date")["state"].sort_index()
    if start is None:
        start = env_by_date.index.min()
    if end is None:
        end = env_by_date.index.max()
    env_by_date = env_by_date.loc[(env_by_date.index >= start) & (env_by_date.index <= end)]
    stress_by_date = stress_by_date.loc[(stress_by_date.index >= start) & (stress_by_date.index <= end)]
    ncols = 4
    nrows = int(np.ceil(len(instruments) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(17, 2.7 * nrows), sharex=True, constrained_layout=True)
    axes = np.ravel(axes)
    for ax, instrument in zip(axes, instruments):
        panel = price.loc[
            price["instrument"].astype(str).eq(instrument)
            & (price["trade_date"] >= start)
            & (price["trade_date"] <= end)
        ].copy()
        series = normalized_price(panel)
        shade_environment(ax, env_by_date)
        shade_stress(ax, stress_by_date)
        ax.plot(series.index, series.to_numpy(), color="#212529", lw=1.05)
        sector = panel["sector"].dropna().iloc[0] if not panel.empty and panel["sector"].notna().any() else ""
        ax.set_title(f"{instrument}  {sector}", loc="left", fontsize=9, fontweight="bold")
        ax.grid(True, axis="y", color="#e9ecef", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[len(instruments) :]:
        ax.set_visible(False)
    axes[0].figure.suptitle("Stage4 Regime Overlay on All Continuous Futures", x=0.01, ha="left", fontsize=15, fontweight="bold")
    for ax in axes[-ncols:]:
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_timeline(env: pd.DataFrame, stress: pd.DataFrame, out_path: Path, start: pd.Timestamp | None, end: pd.Timestamp | None) -> None:
    env_by_date = env.set_index("trade_date")["state"].sort_index()
    stress_by_date = stress.set_index("trade_date")["state"].sort_index()
    if start is None:
        start = env_by_date.index.min()
    if end is None:
        end = env_by_date.index.max()
    env_by_date = env_by_date.loc[(env_by_date.index >= start) & (env_by_date.index <= end)]
    stress_by_date = stress_by_date.loc[(stress_by_date.index >= start) & (stress_by_date.index <= end)]
    fig, axes = plt.subplots(2, 1, figsize=(15, 3.2), sharex=True, constrained_layout=True)
    axes[0].set_title("Stage4 Environment and Stress Regime Timeline", loc="left", fontsize=14, fontweight="bold")
    for start_date, end_date, label in contiguous_segments(env_by_date):
        axes[0].axvspan(start_date, end_date + pd.Timedelta(days=1), color=ENV_COLORS.get(label, "#868e96"), alpha=0.85, lw=0)
    for start_date, end_date, label in contiguous_segments(stress_by_date):
        color = STRESS_COLOR if label == STRESS_HIGH else "#adb5bd"
        axes[1].axvspan(start_date, end_date + pd.Timedelta(days=1), color=color, alpha=0.85, lw=0)
    axes[0].set_ylabel("Environment", rotation=0, ha="right", va="center", labelpad=74)
    axes[1].set_ylabel("Stress", rotation=0, ha="right", va="center", labelpad=74)
    for ax in axes:
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
    axes[-1].xaxis.set_major_locator(mdates.YearLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=color, alpha=0.85, label=label)
        for label, color in ENV_COLORS.items()
    ]
    handles.append(plt.Rectangle((0, 0), 1, 1, color=STRESS_COLOR, alpha=0.85, label="Stress high"))
    handles.append(plt.Rectangle((0, 0), 1, 1, color="#adb5bd", alpha=0.85, label="Stress normal"))
    axes[0].legend(handles=handles, ncol=3, fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.7))
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Stage4 regimes over continuous futures prices.")
    parser.add_argument("--instruments", default="", help="Comma-separated instrument list. Defaults to one representative per sector.")
    parser.add_argument("--start", default="", help="Inclusive start date, for example 2019-01-02.")
    parser.add_argument("--end", default="", help="Inclusive end date, for example 2026-06-02.")
    args = parser.parse_args()

    price, env, stress = load_stage_data(ROOT)
    instruments = [item.strip().upper() for item in args.instruments.split(",") if item.strip()]
    if not instruments:
        instruments = representative_instruments(price)
    start = pd.Timestamp(args.start) if args.start else None
    end = pd.Timestamp(args.end) if args.end else None

    out_dir = ROOT / "outputs/stage4_regime_models/plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_representatives(price, env, stress, instruments, out_dir / "stage4_regime_overlay_representatives.png", start, end)
    plot_all_instruments(price, env, stress, out_dir / "stage4_regime_overlay_all_instruments.png", start, end)
    plot_timeline(env, stress, out_dir / "stage4_regime_timeline.png", start, end)
    print(f"Wrote {out_dir / 'stage4_regime_overlay_representatives.png'}")
    print(f"Wrote {out_dir / 'stage4_regime_overlay_all_instruments.png'}")
    print(f"Wrote {out_dir / 'stage4_regime_timeline.png'}")


if __name__ == "__main__":
    main()
