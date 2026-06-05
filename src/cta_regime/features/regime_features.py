"""Stage3 regime feature construction.

Stage3 turns Stage1 market panels and Stage2 candidate signals into features for
the Stage4 environment head and stress overlay head.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

from cta_regime.artifacts import empty_frame
from cta_regime.schemas import REGIME_FEATURE_COLUMNS


REGIME_FEATURE_METADATA_COLUMNS = [
    "feature_name",
    "feature_group",
    "scope",
    "source_stage",
    "source_signal_name",
    "source",
    "transform",
    "asof_policy",
    "intended_head",
    "description",
]

REGIME_FEATURE_QUALITY_COLUMNS = [
    "scope",
    "sector",
    "instrument",
    "feature_name",
    "feature_group",
    "n_rows",
    "n_non_null",
    "non_null_ratio",
    "first_date",
    "last_date",
    "min_value",
    "max_value",
    "mean_value",
    "std_value",
    "status",
    "notes",
]


@dataclass(frozen=True)
class Stage3Build:
    tables: dict[str, pd.DataFrame]
    notes: list[str]


def _empty_metadata() -> pd.DataFrame:
    return empty_frame(REGIME_FEATURE_METADATA_COLUMNS)


def _empty_quality() -> pd.DataFrame:
    return empty_frame(REGIME_FEATURE_QUALITY_COLUMNS)


def _load_output_table(project_root: Path, stage_name: str, table_name: str) -> pd.DataFrame:
    base = project_root / "outputs" / stage_name / table_name
    parquet_path = base.with_suffix(".parquet")
    csv_path = base.with_suffix(".csv")
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    if csv_path.exists():
        return pd.read_csv(csv_path)
    return pd.DataFrame()


def _numeric_column(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(np.nan, index=frame.index, dtype="float64")
    return pd.to_numeric(frame[column], errors="coerce")


def _sanitize_name(value: object) -> str:
    text = str(value).strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_") or "unknown"


def _rolling_mean_by_instrument(series: pd.Series, instruments: pd.Series, window: int) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    min_periods = window if window <= 20 else max(20, window // 3)
    return values.groupby(instruments, sort=False).transform(lambda s: s.rolling(window, min_periods=min_periods).mean())


def _rolling_std_by_instrument(series: pd.Series, instruments: pd.Series, window: int) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    min_periods = window if window <= 20 else max(20, window // 3)
    return values.groupby(instruments, sort=False).transform(lambda s: s.rolling(window, min_periods=min_periods).std(ddof=0))


def _rolling_min_by_instrument(series: pd.Series, instruments: pd.Series, window: int) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    return values.groupby(instruments, sort=False).transform(lambda s: s.rolling(window, min_periods=window).min())


def _rolling_max_by_instrument(series: pd.Series, instruments: pd.Series, window: int) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    return values.groupby(instruments, sort=False).transform(lambda s: s.rolling(window, min_periods=window).max())


def _rolling_sum_by_instrument(series: pd.Series, instruments: pd.Series, window: int) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    return values.groupby(instruments, sort=False).transform(lambda s: s.rolling(window, min_periods=window).sum())


def _pct_change_by_instrument(series: pd.Series, instruments: pd.Series, window: int) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    return values.groupby(instruments, sort=False).pct_change(window, fill_method=None)


def _prepare_base_panel(research: pd.DataFrame, tradable: pd.DataFrame) -> pd.DataFrame:
    if research.empty or tradable.empty:
        return pd.DataFrame()

    research = research.copy()
    tradable = tradable.copy()
    research["trade_date"] = pd.to_datetime(research["trade_date"], errors="coerce")
    tradable["trade_date"] = pd.to_datetime(tradable["trade_date"], errors="coerce")

    keep = [
        "trade_date",
        "instrument",
        "active_contract",
        "next_contract",
        "open",
        "high",
        "low",
        "close",
        "settlement",
        "volume",
        "amount",
        "open_interest",
        "upper_limit",
        "lower_limit",
        "multiplier",
        "margin_rate",
        "roll_flag",
    ]
    keep = [column for column in keep if column in tradable.columns]
    base = research.merge(tradable.loc[:, keep], on=["trade_date", "instrument"], how="left")
    return base.sort_values(["instrument", "trade_date"]).reset_index(drop=True)


def _add_instrument_features(base: pd.DataFrame) -> pd.DataFrame:
    out = base.copy()
    instruments = out["instrument"]
    price = _numeric_column(out, "continuous_close")
    returns = _numeric_column(out, "continuous_return")
    high = _numeric_column(out, "high")
    low = _numeric_column(out, "low")

    out["abs_return"] = returns.abs()
    for window in [5, 20, 60, 120]:
        out[f"momentum_{window}"] = _pct_change_by_instrument(price, instruments, window)
    for window in [20, 60]:
        out[f"realized_vol_{window}"] = _rolling_std_by_instrument(returns, instruments, window) * np.sqrt(252.0)
        path = _pct_change_by_instrument(price, instruments, window).abs()
        churn = _rolling_sum_by_instrument(returns.abs(), instruments, window)
        out[f"trend_efficiency_{window}"] = (path / churn.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)
        rolling_high = _rolling_max_by_instrument(price, instruments, window)
        out[f"drawdown_{window}"] = (price / rolling_high.replace(0.0, np.nan) - 1.0).replace([np.inf, -np.inf], np.nan)

    out["realized_vol_ratio_20_60"] = (
        out["realized_vol_20"] / pd.to_numeric(out["realized_vol_60"], errors="coerce").replace(0.0, np.nan)
    ).replace([np.inf, -np.inf], np.nan)
    out["vol_of_vol_60"] = _rolling_std_by_instrument(out["realized_vol_20"], instruments, 60)
    ma20 = _rolling_mean_by_instrument(price, instruments, 20)
    ma120 = _rolling_mean_by_instrument(price, instruments, 120)
    out["ma_alignment_20_120"] = (ma20 > ma120).where(ma20.notna() & ma120.notna()).astype("float64")

    breakout_low = _rolling_min_by_instrument(price, instruments, 60)
    breakout_high = _rolling_max_by_instrument(price, instruments, 60)
    out["breakout_position_60"] = (
        (price - breakout_low) / (breakout_high - breakout_low).replace(0.0, np.nan)
    ).replace([np.inf, -np.inf], np.nan)

    range_ratio = (high / low.replace(0.0, np.nan) - 1.0).replace([np.inf, -np.inf], np.nan)
    out["high_low_range_vol_20"] = _rolling_mean_by_instrument(range_ratio, instruments, 20) * np.sqrt(252.0)

    close = _numeric_column(out, "close")
    upper = _numeric_column(out, "upper_limit")
    lower = _numeric_column(out, "lower_limit")
    out["limit_hit_flag"] = ((close >= upper * 0.999) | (close <= lower * 1.001)).astype(float)
    band = (upper - lower).replace(0.0, np.nan)
    upper_distance = (upper - close) / band
    lower_distance = (close - lower) / band
    out["near_limit_flag"] = (upper_distance.between(0.0, 0.03) | lower_distance.between(0.0, 0.03)).astype(float)
    out["missing_price_flag"] = close.isna().astype(float)
    return out.replace([np.inf, -np.inf], np.nan)


def _aggregate_by_date(
    frame: pd.DataFrame,
    column: str,
    *,
    name: str,
    group: str,
    agg: str = "median",
    scope: str = "global",
    sector: object = pd.NA,
    source_stage: str = "stage1_market_panel",
    source_signal_name: object = pd.NA,
) -> pd.DataFrame:
    if frame.empty or column not in frame.columns:
        return pd.DataFrame(columns=REGIME_FEATURE_COLUMNS)
    values = pd.to_numeric(frame[column], errors="coerce")
    work = pd.DataFrame({"trade_date": frame["trade_date"], "value": values})
    grouped = work.groupby("trade_date", sort=True)["value"]
    if agg == "mean":
        series = grouped.mean()
    elif agg == "std":
        series = grouped.std(ddof=0)
    elif agg == "p90":
        series = grouped.quantile(0.90)
    elif agg == "p10":
        series = grouped.quantile(0.10)
    else:
        series = grouped.median()
    return _series_to_feature(
        series,
        name,
        group,
        scope=scope,
        sector=sector,
        source_stage=source_stage,
        source_signal_name=source_signal_name,
    )


def _breadth_by_date(
    frame: pd.DataFrame,
    column: str,
    *,
    name: str,
    group: str,
    threshold: float = 0.0,
    scope: str = "global",
    sector: object = pd.NA,
    source_stage: str = "stage1_market_panel",
    source_signal_name: object = pd.NA,
) -> pd.DataFrame:
    if frame.empty or column not in frame.columns:
        return pd.DataFrame(columns=REGIME_FEATURE_COLUMNS)
    values = pd.to_numeric(frame[column], errors="coerce")
    work = pd.DataFrame({"trade_date": frame["trade_date"], "value": (values > threshold).where(values.notna())})
    series = work.groupby("trade_date", sort=True)["value"].mean()
    return _series_to_feature(
        series.astype("float64"),
        name,
        group,
        scope=scope,
        sector=sector,
        source_stage=source_stage,
        source_signal_name=source_signal_name,
    )


def _ratio_by_date(frame: pd.DataFrame, column: str, *, name: str, group: str, threshold: float = 0.0) -> pd.DataFrame:
    return _breadth_by_date(frame, column, name=name, group=group, threshold=threshold)


def _series_to_feature(
    series: pd.Series,
    feature_name: str,
    feature_group: str,
    *,
    scope: str = "global",
    sector: object = pd.NA,
    instrument: object = pd.NA,
    source_stage: str = "stage1_market_panel",
    source_signal_name: object = pd.NA,
) -> pd.DataFrame:
    out = series.rename("feature_value").reset_index()
    out = out.rename(columns={out.columns[0]: "trade_date"})
    out["trade_date"] = pd.to_datetime(out["trade_date"], errors="coerce").dt.date.astype(str)
    out["scope"] = scope
    out["sector"] = sector
    out["instrument"] = instrument
    out["feature_name"] = feature_name
    out["feature_group"] = feature_group
    out["source_stage"] = source_stage
    out["source_signal_name"] = source_signal_name
    out["asof_date"] = out["trade_date"]
    return out.loc[:, REGIME_FEATURE_COLUMNS]


def _instrument_column_to_feature(
    frame: pd.DataFrame,
    column: str,
    *,
    feature_name: str,
    feature_group: str,
    source_stage: str = "stage1_market_panel",
    source_signal_name: object = pd.NA,
) -> pd.DataFrame:
    if frame.empty or column not in frame.columns:
        return pd.DataFrame(columns=REGIME_FEATURE_COLUMNS)
    out = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(frame["trade_date"], errors="coerce").dt.date.astype(str),
            "scope": "instrument",
            "sector": frame.get("sector", pd.Series(pd.NA, index=frame.index)),
            "instrument": frame["instrument"],
            "feature_name": feature_name,
            "feature_value": pd.to_numeric(frame[column], errors="coerce"),
            "feature_group": feature_group,
            "source_stage": source_stage,
            "source_signal_name": source_signal_name,
            "asof_date": pd.to_datetime(frame["trade_date"], errors="coerce").dt.date.astype(str),
        }
    )
    return out.reindex(columns=REGIME_FEATURE_COLUMNS)


def _build_stage1_features(base: pd.DataFrame) -> list[pd.DataFrame]:
    parts: list[pd.DataFrame] = []
    parts.extend(
        [
            _breadth_by_date(base, "momentum_20", name="universe.trend_breadth_20", group="trend"),
            _breadth_by_date(base, "momentum_60", name="universe.trend_breadth_60", group="trend"),
            _breadth_by_date(base, "momentum_120", name="universe.trend_breadth_120", group="trend"),
            _aggregate_by_date(base, "momentum_20", name="universe.momentum_median_20", group="trend"),
            _aggregate_by_date(base, "momentum_60", name="universe.momentum_median_60", group="trend"),
            _aggregate_by_date(base, "momentum_120", name="universe.momentum_median_120", group="trend"),
            _aggregate_by_date(base, "momentum_60", name="universe.momentum_dispersion_60", group="trend", agg="std"),
            _aggregate_by_date(base, "ma_alignment_20_120", name="universe.ma_alignment_breadth_20_120", group="trend", agg="mean"),
            _breadth_by_date(base, "breakout_position_60", name="universe.breakout_breadth_60", group="trend", threshold=0.8),
            _aggregate_by_date(base, "trend_efficiency_20", name="universe.trend_efficiency_median_20", group="choppiness"),
            _aggregate_by_date(base, "trend_efficiency_60", name="universe.trend_efficiency_median_60", group="choppiness"),
            _aggregate_by_date(base, "realized_vol_20", name="universe.realized_vol_median_20", group="volatility"),
            _aggregate_by_date(base, "realized_vol_60", name="universe.realized_vol_median_60", group="volatility"),
            _aggregate_by_date(base, "realized_vol_ratio_20_60", name="universe.realized_vol_ratio_20_60", group="volatility"),
            _aggregate_by_date(base, "realized_vol_20", name="universe.vol_dispersion_20", group="volatility", agg="std"),
            _aggregate_by_date(base, "vol_of_vol_60", name="universe.vol_of_vol_60", group="volatility"),
            _aggregate_by_date(base, "high_low_range_vol_20", name="universe.high_low_range_vol_20", group="volatility"),
            _aggregate_by_date(base, "limit_hit_flag", name="stress.limit_hit_ratio", group="stress_overlay", agg="mean"),
            _aggregate_by_date(base, "near_limit_flag", name="stress.near_limit_ratio_from_prices", group="stress_overlay", agg="mean"),
            _aggregate_by_date(base, "missing_price_flag", name="stress.missing_price_ratio_from_prices", group="stress_overlay", agg="mean"),
            _aggregate_by_date(base, "margin_rate", name="stress.margin_rate_median", group="margin_limit"),
            _aggregate_by_date(base, "margin_rate", name="stress.margin_rate_p90", group="margin_limit", agg="p90"),
        ]
    )

    low_vol = base.copy()
    low_vol["low_vol_flag"] = (
        pd.to_numeric(low_vol["realized_vol_20"], errors="coerce")
        < pd.to_numeric(low_vol["realized_vol_60"], errors="coerce")
    ).where(low_vol["realized_vol_20"].notna() & low_vol["realized_vol_60"].notna())
    parts.append(_aggregate_by_date(low_vol, "low_vol_flag", name="universe.low_vol_compression_ratio", group="volatility", agg="mean"))

    drawdown = base.copy()
    drawdown["drawdown_pressure_20"] = -pd.to_numeric(drawdown["drawdown_20"], errors="coerce").clip(upper=0.0)
    drawdown["drawdown_pressure_60"] = -pd.to_numeric(drawdown["drawdown_60"], errors="coerce").clip(upper=0.0)
    parts.append(_aggregate_by_date(drawdown, "drawdown_pressure_20", name="stress.drawdown_pressure_20", group="stress_overlay", agg="p90"))
    parts.append(_aggregate_by_date(drawdown, "drawdown_pressure_60", name="stress.drawdown_pressure_60", group="stress_overlay", agg="p90"))

    choppy = base.copy()
    choppy["choppiness_20"] = 1.0 - pd.to_numeric(choppy["trend_efficiency_20"], errors="coerce")
    choppy["choppiness_60"] = 1.0 - pd.to_numeric(choppy["trend_efficiency_60"], errors="coerce")
    parts.append(_aggregate_by_date(choppy, "choppiness_20", name="universe.choppiness_20", group="choppiness"))
    parts.append(_aggregate_by_date(choppy, "choppiness_60", name="universe.choppiness_60", group="choppiness"))

    for sector, sector_frame in base.dropna(subset=["sector"]).groupby("sector", sort=True):
        sector_name = _sanitize_name(sector)
        parts.extend(
            [
                _breadth_by_date(
                    sector_frame,
                    "momentum_60",
                    name=f"sector.{sector_name}.trend_breadth_60",
                    group="sector_trend",
                    scope="sector",
                    sector=sector,
                ),
                _aggregate_by_date(
                    sector_frame,
                    "realized_vol_20",
                    name=f"sector.{sector_name}.realized_vol_median_20",
                    group="sector_volatility",
                    scope="sector",
                    sector=sector,
                ),
                _aggregate_by_date(
                    sector_frame,
                    "trend_efficiency_20",
                    name=f"sector.{sector_name}.trend_efficiency_median_20",
                    group="sector_choppiness",
                    scope="sector",
                    sector=sector,
                ),
            ]
        )
    return parts


def _build_correlation_features(base: pd.DataFrame) -> list[pd.DataFrame]:
    returns = base.pivot(index="trade_date", columns="instrument", values="continuous_return").sort_index()
    parts: list[pd.DataFrame] = []
    for window in [20, 60]:
        avg_abs_corr: dict[pd.Timestamp, float] = {}
        top_eigen_share: dict[pd.Timestamp, float] = {}
        min_periods = max(10, window // 2)
        for end_pos in range(len(returns)):
            sample = returns.iloc[max(0, end_pos - window + 1) : end_pos + 1].dropna(axis=1, thresh=min_periods)
            date = returns.index[end_pos]
            if len(sample) < min_periods or sample.shape[1] < 2:
                avg_abs_corr[date] = np.nan
                top_eigen_share[date] = np.nan
                continue
            corr = sample.corr().replace([np.inf, -np.inf], np.nan).dropna(axis=0, how="all").dropna(axis=1, how="all")
            if corr.shape[0] < 2:
                avg_abs_corr[date] = np.nan
                top_eigen_share[date] = np.nan
                continue
            values = corr.to_numpy(dtype="float64")
            mask = ~np.eye(values.shape[0], dtype=bool)
            avg_abs_corr[date] = float(np.nanmean(np.abs(values[mask])))
            eigvals = np.linalg.eigvalsh(np.nan_to_num(values, nan=0.0))
            total = float(np.maximum(eigvals, 0.0).sum())
            top_eigen_share[date] = float(np.maximum(eigvals.max(), 0.0) / total) if total > 0.0 else np.nan
        parts.append(_series_to_feature(pd.Series(avg_abs_corr), f"universe.avg_abs_corr_{window}", "correlation"))
        parts.append(
            _series_to_feature(pd.Series(top_eigen_share), f"universe.top_eigenvalue_share_{window}", "correlation")
        )

    daily_dispersion = returns.std(axis=1, ddof=0)
    parts.append(_series_to_feature(daily_dispersion.rolling(20, min_periods=10).mean(), "universe.return_dispersion_20", "dispersion"))

    sector_returns = (
        base.dropna(subset=["sector"])
        .groupby(["trade_date", "sector"], sort=True)["continuous_return"]
        .mean()
        .unstack("sector")
        .sort_index()
    )
    sector_dispersion = sector_returns.std(axis=1, ddof=0).rolling(20, min_periods=10).mean()
    parts.append(_series_to_feature(sector_dispersion, "universe.sector_dispersion_20", "dispersion"))
    return parts


def _signal_subset(signal_panel: pd.DataFrame, signal_name: str, value_column: str = "raw_signal") -> pd.DataFrame:
    if signal_panel.empty or "signal_name" not in signal_panel.columns:
        return pd.DataFrame()
    frame = signal_panel[signal_panel["signal_name"].eq(signal_name)].copy()
    if frame.empty:
        return pd.DataFrame()
    frame["trade_date"] = pd.to_datetime(frame["trade_date"], errors="coerce")
    frame["value"] = pd.to_numeric(frame[value_column], errors="coerce")
    return frame


def _signal_aggregate(
    signal_panel: pd.DataFrame,
    signal_name: str,
    *,
    feature_name: str,
    feature_group: str,
    agg: str = "median",
    value_column: str = "raw_signal",
) -> pd.DataFrame:
    frame = _signal_subset(signal_panel, signal_name, value_column=value_column)
    if frame.empty:
        return pd.DataFrame(columns=REGIME_FEATURE_COLUMNS)
    return _aggregate_by_date(
        frame,
        "value",
        name=feature_name,
        group=feature_group,
        agg=agg,
        source_stage="stage2_signal_sleeves",
        source_signal_name=signal_name,
    )


def _signal_breadth(
    signal_panel: pd.DataFrame,
    signal_name: str,
    *,
    feature_name: str,
    feature_group: str,
    threshold: float = 0.0,
    value_column: str = "raw_signal",
) -> pd.DataFrame:
    frame = _signal_subset(signal_panel, signal_name, value_column=value_column)
    if frame.empty:
        return pd.DataFrame(columns=REGIME_FEATURE_COLUMNS)
    return _breadth_by_date(
        frame,
        "value",
        name=feature_name,
        group=feature_group,
        threshold=threshold,
        source_stage="stage2_signal_sleeves",
        source_signal_name=signal_name,
    )


def _build_stage2_signal_features(signal_panel: pd.DataFrame) -> list[pd.DataFrame]:
    parts: list[pd.DataFrame] = []
    parts.extend(
        [
            _signal_aggregate(
                signal_panel,
                "annualized_carry_active_next",
                feature_name="universe.carry_median",
                feature_group="carry_environment",
            ),
            _signal_breadth(
                signal_panel,
                "annualized_carry_active_next",
                feature_name="universe.carry_breadth_positive",
                feature_group="carry_environment",
            ),
            _signal_breadth(
                signal_panel,
                "carry_active_next",
                feature_name="universe.backwardation_ratio",
                feature_group="carry_environment",
            ),
            _signal_aggregate(
                signal_panel,
                "contango_pressure",
                feature_name="universe.contango_pressure_median",
                feature_group="carry_environment",
            ),
            _signal_aggregate(
                signal_panel,
                "annualized_carry_active_next",
                feature_name="universe.carry_dispersion",
                feature_group="carry_environment",
                agg="std",
            ),
            _signal_aggregate(
                signal_panel,
                "basis_proxy_zscore_60",
                feature_name="universe.basis_proxy_zscore_median_60",
                feature_group="carry_environment",
            ),
            _signal_aggregate(
                signal_panel,
                "reversal_5",
                feature_name="universe.reversal_pressure_5",
                feature_group="choppiness",
            ),
            _signal_aggregate(
                signal_panel,
                "large_move_reversal_5",
                feature_name="universe.large_move_reversal_pressure_5",
                feature_group="choppiness",
            ),
            _signal_aggregate(
                signal_panel,
                "volume_stress_20",
                feature_name="stress.volume_stress_20",
                feature_group="liquidity",
            ),
            _signal_aggregate(
                signal_panel,
                "volume_stress_20",
                feature_name="stress.volume_stress_p90_20",
                feature_group="liquidity",
                agg="p90",
            ),
            _signal_aggregate(
                signal_panel,
                "amount_stress_20",
                feature_name="stress.amount_stress_20",
                feature_group="liquidity",
            ),
            _signal_aggregate(
                signal_panel,
                "open_interest_stress_20",
                feature_name="stress.open_interest_stress_20",
                feature_group="liquidity",
            ),
            _signal_aggregate(
                signal_panel,
                "turnover_collapse_20",
                feature_name="stress.turnover_collapse_20",
                feature_group="liquidity",
            ),
            _signal_aggregate(
                signal_panel,
                "active_next_liquidity_gap",
                feature_name="stress.active_next_liquidity_gap_median",
                feature_group="liquidity",
            ),
            _signal_breadth(
                signal_panel,
                "roll_day_stress",
                feature_name="stress.roll_day_stress_ratio",
                feature_group="stress_overlay",
            ),
            _signal_breadth(
                signal_panel,
                "near_limit_stress",
                feature_name="stress.near_limit_ratio",
                feature_group="stress_overlay",
            ),
            _signal_breadth(
                signal_panel,
                "missing_price_stress",
                feature_name="stress.missing_price_ratio",
                feature_group="stress_overlay",
            ),
        ]
    )

    carry_frame = _signal_subset(signal_panel, "annualized_carry_active_next")
    if not carry_frame.empty and "sector" in carry_frame.columns:
        for sector, sector_frame in carry_frame.dropna(subset=["sector"]).groupby("sector", sort=True):
            sector_name = _sanitize_name(sector)
            parts.append(
                _aggregate_by_date(
                    sector_frame,
                    "value",
                    name=f"sector.{sector_name}.carry_median",
                    group="sector_carry",
                    scope="sector",
                    sector=sector,
                    source_stage="stage2_signal_sleeves",
                    source_signal_name="annualized_carry_active_next",
                )
            )
            parts.append(
                _breadth_by_date(
                    sector_frame,
                    "value",
                    name=f"sector.{sector_name}.carry_breadth_positive",
                    group="sector_carry",
                    scope="sector",
                    sector=sector,
                    source_stage="stage2_signal_sleeves",
                    source_signal_name="annualized_carry_active_next",
                )
            )
    return parts


def _scope_group_from_sleeve(sleeve: object, *, scope: str) -> str:
    name = _sanitize_name(sleeve)
    if name == "instrument_state":
        return f"{scope}_state"
    if name == "liquidity_stress":
        return f"{scope}_liquidity"
    if name == "volume_oi":
        return f"{scope}_volume_oi"
    if name == "basis":
        return f"{scope}_basis_proxy"
    return f"{scope}_{name}"


def _build_instrument_signal_features(signal_panel: pd.DataFrame) -> list[pd.DataFrame]:
    if signal_panel.empty:
        return []
    required = {"trade_date", "instrument", "signal_name", "raw_signal"}
    if not required.issubset(signal_panel.columns):
        return []
    frame = signal_panel.copy()
    frame["trade_date"] = pd.to_datetime(frame["trade_date"], errors="coerce")
    frame["feature_value"] = pd.to_numeric(frame["raw_signal"], errors="coerce")
    frame["sleeve"] = frame.get("sleeve", "unknown")
    frame["sector"] = frame.get("sector", pd.Series(pd.NA, index=frame.index))
    frame["feature_name"] = "instrument." + frame["signal_name"].astype(str)
    frame["feature_group"] = [_scope_group_from_sleeve(sleeve, scope="instrument") for sleeve in frame["sleeve"]]
    out = pd.DataFrame(
        {
            "trade_date": frame["trade_date"].dt.date.astype(str),
            "scope": "instrument",
            "sector": frame["sector"],
            "instrument": frame["instrument"],
            "feature_name": frame["feature_name"],
            "feature_value": frame["feature_value"],
            "feature_group": frame["feature_group"],
            "source_stage": "stage2_signal_sleeves",
            "source_signal_name": frame["signal_name"],
            "asof_date": pd.to_datetime(frame.get("feature_asof_date", frame["trade_date"]), errors="coerce").dt.date.astype(str),
        }
    )
    return [out.reindex(columns=REGIME_FEATURE_COLUMNS)]


def _build_sector_signal_features(signal_panel: pd.DataFrame) -> list[pd.DataFrame]:
    if signal_panel.empty:
        return []
    required = {"trade_date", "sector", "signal_name", "raw_signal"}
    if not required.issubset(signal_panel.columns):
        return []
    frame = signal_panel.dropna(subset=["sector"]).copy()
    if frame.empty:
        return []
    frame["trade_date"] = pd.to_datetime(frame["trade_date"], errors="coerce")
    frame["value"] = pd.to_numeric(frame["raw_signal"], errors="coerce")
    frame["sleeve"] = frame.get("sleeve", "unknown")
    parts: list[pd.DataFrame] = []
    for (sector, sleeve, signal_name), group in frame.groupby(["sector", "sleeve", "signal_name"], sort=True):
        sector_name = _sanitize_name(sector)
        feature_name = f"sector.{sector_name}.{signal_name}_median"
        feature_group = _scope_group_from_sleeve(sleeve, scope="sector")
        parts.append(
            _aggregate_by_date(
                group,
                "value",
                name=feature_name,
                group=feature_group,
                agg="median",
                scope="sector",
                sector=sector,
                source_stage="stage2_signal_sleeves",
                source_signal_name=signal_name,
            )
        )
    return parts


def _concat_feature_parts(parts: list[pd.DataFrame]) -> pd.DataFrame:
    valid = [part for part in parts if not part.empty]
    if not valid:
        return empty_frame(REGIME_FEATURE_COLUMNS)
    panel = pd.concat(valid, ignore_index=True)
    panel["trade_date"] = pd.to_datetime(panel["trade_date"], errors="coerce").dt.date.astype(str)
    panel["asof_date"] = pd.to_datetime(panel["asof_date"], errors="coerce").dt.date.astype(str)
    panel["scope"] = panel["scope"].fillna("global").astype(str)
    panel["sector"] = panel["sector"].where(panel["sector"].notna(), pd.NA)
    panel["instrument"] = panel["instrument"].where(panel["instrument"].notna(), pd.NA)
    panel["source_stage"] = panel["source_stage"].fillna("unknown").astype(str)
    panel["source_signal_name"] = panel["source_signal_name"].where(panel["source_signal_name"].notna(), pd.NA)
    panel["feature_value"] = pd.to_numeric(panel["feature_value"], errors="coerce")
    panel = panel.dropna(subset=["trade_date", "feature_name"])
    panel = panel.drop_duplicates(["trade_date", "scope", "sector", "instrument", "feature_name"], keep="last")
    return panel.sort_values(["scope", "sector", "instrument", "feature_name", "trade_date"]).reset_index(drop=True).reindex(columns=REGIME_FEATURE_COLUMNS)


def build_regime_feature_metadata(feature_panel: pd.DataFrame) -> pd.DataFrame:
    if feature_panel.empty:
        return _empty_metadata()

    rows = []
    metadata_cols = ["feature_name", "feature_group", "scope", "source_stage", "source_signal_name"]
    for row in feature_panel.loc[:, metadata_cols].drop_duplicates().to_dict("records"):
        name = str(row["feature_name"])
        group = str(row["feature_group"])
        scope = str(row.get("scope") or (name.split(".", 1)[0] if "." in name else "global"))
        source_stage = str(row.get("source_stage") or "unknown")
        source_signal_name = row.get("source_signal_name", pd.NA)
        rows.append(
            {
                "feature_name": name,
                "feature_group": group,
                "scope": scope,
                "source_stage": source_stage,
                "source_signal_name": source_signal_name,
                "source": source_stage,
                "transform": "rolling_or_cross_sectional_aggregate",
                "asof_policy": "trade_date_t_close_visible_for_t_plus_1_execution",
                "intended_head": "stress_overlay" if any(key in group for key in ["stress", "liquidity", "margin_limit"]) else "environment",
                "description": f"{group} regime feature derived without future data.",
            }
        )
    return pd.DataFrame(rows, columns=REGIME_FEATURE_METADATA_COLUMNS).sort_values(["scope", "feature_group", "feature_name"])


def build_regime_feature_quality_report(feature_panel: pd.DataFrame) -> pd.DataFrame:
    if feature_panel.empty:
        return _empty_quality()
    rows = []
    group_cols = ["scope", "sector", "instrument", "feature_name", "feature_group"]
    work = feature_panel.copy()
    work["sector"] = work["sector"].astype("object").where(work["sector"].notna(), "")
    work["instrument"] = work["instrument"].astype("object").where(work["instrument"].notna(), "")
    for (scope, sector, instrument, feature_name, feature_group), group in work.groupby(group_cols, sort=True, dropna=False):
        values = pd.to_numeric(group["feature_value"], errors="coerce")
        non_null = values.dropna()
        non_null_ratio = float(values.notna().mean()) if len(values) else 0.0
        status = "ready" if len(non_null) > 0 else "empty"
        notes = ""
        if non_null_ratio < 0.50:
            status = "sparse"
            notes = "Non-null coverage below 50%; review before Stage4 model fitting."
        if len(non_null) > 0 and float(non_null.std(ddof=0)) == 0.0:
            notes = "Constant feature over available sample."
        rows.append(
            {
                "scope": scope,
                "sector": sector or pd.NA,
                "instrument": instrument or pd.NA,
                "feature_name": feature_name,
                "feature_group": feature_group,
                "n_rows": len(group),
                "n_non_null": len(non_null),
                "non_null_ratio": non_null_ratio,
                "first_date": group["trade_date"].min(),
                "last_date": group["trade_date"].max(),
                "min_value": float(non_null.min()) if len(non_null) else pd.NA,
                "max_value": float(non_null.max()) if len(non_null) else pd.NA,
                "mean_value": float(non_null.mean()) if len(non_null) else pd.NA,
                "std_value": float(non_null.std(ddof=0)) if len(non_null) else pd.NA,
                "status": status,
                "notes": notes,
            }
        )
    return pd.DataFrame(rows, columns=REGIME_FEATURE_QUALITY_COLUMNS)


def build_regime_feature_panel_from_frames(
    research_panel: pd.DataFrame,
    tradable_panel: pd.DataFrame,
    signal_panel: pd.DataFrame,
    regime_config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    base = _prepare_base_panel(research_panel, tradable_panel)
    if base.empty:
        return empty_frame(REGIME_FEATURE_COLUMNS)
    base = _add_instrument_features(base)
    parts = []
    parts.extend(_build_stage1_features(base))
    parts.extend(_build_correlation_features(base))
    parts.extend(_build_stage2_signal_features(signal_panel))
    parts.extend(_build_sector_signal_features(signal_panel))
    parts.extend(_build_instrument_signal_features(signal_panel))
    return _concat_feature_parts(parts)


def build_regime_feature_panel(regime_config: dict[str, Any], *, project_root: Path | None = None) -> pd.DataFrame:
    if project_root is None:
        return empty_frame(REGIME_FEATURE_COLUMNS)
    research = _load_output_table(project_root, "stage1_tradable_futures_panel", "research_continuous_panel")
    tradable = _load_output_table(project_root, "stage1_tradable_futures_panel", "tradable_contract_panel")
    signals = _load_output_table(project_root, "stage2_signal_sleeves", "signal_sleeves")
    return build_regime_feature_panel_from_frames(research, tradable, signals, regime_config)


def build_stage3_dataset(configs: dict[str, dict[str, Any]], *, project_root: Path) -> Stage3Build:
    regime_config = configs.get("regime_model", {})
    feature_panel = build_regime_feature_panel(regime_config, project_root=project_root)
    metadata = build_regime_feature_metadata(feature_panel)
    quality = build_regime_feature_quality_report(feature_panel)
    notes = [
        "Stage3 builds regime features from Stage1 market panels and Stage2 candidate signals using t-asof data.",
        "Environment features describe trend, volatility, correlation, carry, dispersion, and choppiness.",
        "Stress overlay features describe drawdown, limits, margin, roll, liquidity, and missing-price pressure.",
    ]
    if feature_panel.empty:
        notes.append("Stage3 feature panel is empty; run Stage1 and Stage2 before Stage3.")
    return Stage3Build(
        tables={
            "regime_feature_panel": feature_panel,
            "regime_feature_metadata": metadata,
            "regime_feature_quality_report": quality,
        },
        notes=notes,
    )
