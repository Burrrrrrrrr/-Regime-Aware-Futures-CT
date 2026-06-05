"""Stage2 CTA signal sleeve construction.

这个模块负责把 Stage1 的连续价格面板和逐合约日频快照转成第一版可用信号。

约定：
- trade_date=t 的特征只使用 t 日及之前可见的数据。
- 项目执行约定是 t+1 下单，所以 t 日收盘/结算价可以用于 t 日特征。
- 除 liquidity_stress 外，raw signal 为正表示“更偏多”。
- 当前没有接入现货/指数 benchmark，basis 先使用 active-vs-deferred futures curve proxy。
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

from cta_regime.artifacts import empty_frame
from cta_regime.schemas import SIGNAL_COLUMNS


SIGNAL_QUALITY_COLUMNS = [
    "sleeve",
    "signal_name",
    "enabled",
    "use_as_alpha",
    "status",
    "n_rows",
    "n_raw_non_null",
    "n_standardized_non_null",
    "n_instruments",
    "first_date",
    "last_date",
    "notes",
]

SIGNAL_METADATA_COLUMNS = [
    "sleeve",
    "signal_name",
    "enabled",
    "use_as_alpha",
    "intended_usage",
    "valid_scopes",
    "kind",
    "parameters",
    "expected_direction",
    "source_stage",
    "source_columns",
    "asof_policy",
    "aggregation_method_hint",
    "is_proxy",
    "proxy_description",
    "requires_spot_data_for_true_basis",
    "data_quality_dependency",
    "implementation_status",
]


@dataclass(frozen=True)
class Stage2Build:
    tables: dict[str, pd.DataFrame]
    notes: list[str]


def configured_sleeves(signal_config: dict[str, Any]) -> list[str]:
    sleeves = signal_config.get("signal_sleeves", {})
    return [name for name, spec in sleeves.items() if spec.get("enabled", False)]


def _load_stage1_panel(project_root: Path, name: str) -> pd.DataFrame:
    parquet_path = project_root / "outputs" / "stage1_tradable_futures_panel" / f"{name}.parquet"
    csv_path = parquet_path.with_suffix(".csv")
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    if csv_path.exists():
        return pd.read_csv(csv_path)
    return pd.DataFrame()


def _is_missing(value: object) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except TypeError:
        return False


def _contract_product(contract: object) -> str | object:
    if _is_missing(contract):
        return pd.NA
    match = re.match(r"([A-Za-z]+)", str(contract).strip())
    return match.group(1).upper() if match else pd.NA


def _numeric_from_frame(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(np.nan, index=frame.index, dtype="float64")
    return pd.to_numeric(frame[column], errors="coerce")


def _stage1_raw_snapshot_paths(project_root: Path) -> list[Path]:
    audit_path = project_root / "outputs" / "stage1_tradable_futures_panel" / "daily_source_audit.csv"
    if not audit_path.exists():
        return []
    audit = pd.read_csv(audit_path)
    if "raw_path" not in audit.columns:
        return []
    paths = []
    for raw_path in audit["raw_path"].dropna().astype(str):
        if not raw_path:
            continue
        path = Path(raw_path)
        if path.exists() and path.suffix.lower() == ".csv":
            paths.append(path)
    return sorted(set(paths))


def _load_stage1_contract_quotes(project_root: Path) -> pd.DataFrame:
    """读取 Stage1 AkShare raw snapshot，得到逐合约 quote 表。

    Stage1 输出的 tradable panel 只有 active contract；carry/basis 需要 deferred contract
    价格，所以这里从 Stage1 已经缓存的 raw csv 中恢复逐合约日频价格。
    """

    parts: list[pd.DataFrame] = []
    for path in _stage1_raw_snapshot_paths(project_root):
        try:
            raw = pd.read_csv(path)
        except Exception:
            continue
        if raw.empty or "date" not in raw.columns or "symbol" not in raw.columns:
            continue

        out = pd.DataFrame(index=raw.index)
        date_text = raw["date"].astype(str).str.replace(r"\.0$", "", regex=True)
        out["trade_date"] = pd.to_datetime(date_text, format="%Y%m%d", errors="coerce")
        bad_dates = out["trade_date"].isna()
        if bad_dates.any():
            out.loc[bad_dates, "trade_date"] = pd.to_datetime(raw.loc[bad_dates, "date"], errors="coerce")

        out["contract"] = raw["symbol"].astype(str).str.upper().str.strip()
        if "variety" in raw.columns:
            out["instrument"] = raw["variety"].astype(str).str.upper().str.strip()
        else:
            out["instrument"] = out["contract"].map(_contract_product)
        out["settlement"] = _numeric_from_frame(raw, "settle")
        out["close"] = _numeric_from_frame(raw, "close")
        out["volume"] = _numeric_from_frame(raw, "volume")
        out["open_interest"] = _numeric_from_frame(raw, "open_interest")
        out = out.dropna(subset=["trade_date", "instrument", "contract"])
        if not out.empty:
            parts.append(out)

    columns = ["trade_date", "instrument", "contract", "settlement", "close", "volume", "open_interest"]
    if not parts:
        return pd.DataFrame(columns=columns)

    quotes = pd.concat(parts, ignore_index=True)
    quotes["settlement"] = quotes["settlement"].fillna(quotes["close"])
    quotes = quotes.drop_duplicates(["trade_date", "instrument", "contract"], keep="last")
    return quotes.reindex(columns=columns)


def _delivery_month_number(contract: object, trade_date: object) -> float:
    if _is_missing(contract):
        return np.nan
    match = re.search(r"(\d{3,4})$", str(contract).strip())
    if not match:
        return np.nan
    digits = match.group(1)
    month = int(digits[-2:])
    if month < 1 or month > 12:
        return np.nan

    trade_ts = pd.Timestamp(trade_date) if not _is_missing(trade_date) else pd.NaT
    trade_year = None if pd.isna(trade_ts) else int(trade_ts.year)
    if len(digits) == 4:
        yy = int(digits[:2])
        year = 2000 + yy if yy < 80 else 1900 + yy
    else:
        y = int(digits[0])
        candidates = [2000 + decade * 10 + y for decade in range(0, 5)]
        if trade_year is None:
            year = candidates[0]
        else:
            valid = [candidate for candidate in candidates if trade_year - 1 <= candidate <= trade_year + 5]
            pool = valid if valid else candidates
            year = min(pool, key=lambda candidate: (abs(candidate - trade_year), candidate))
    return float(year * 12 + month)


def _delivery_month_numbers(contracts: pd.Series, dates: pd.Series) -> pd.Series:
    values = [_delivery_month_number(contract, date) for contract, date in zip(contracts, dates, strict=False)]
    return pd.Series(values, index=contracts.index, dtype="float64")


def _enrich_curve_contracts(base: pd.DataFrame, project_root: Path) -> pd.DataFrame:
    out = base.copy()
    out["_row_id"] = np.arange(len(out))
    out["active_delivery_month_number"] = _delivery_month_numbers(out["active_contract"], out["trade_date"])
    out["stage1_next_delivery_month_number"] = _delivery_month_numbers(out["next_contract"], out["trade_date"])
    out["stage1_next_month_gap"] = out["stage1_next_delivery_month_number"] - out["active_delivery_month_number"]

    quotes = _load_stage1_contract_quotes(project_root)
    quote_columns = ["next_settlement", "next_close", "next_volume", "next_open_interest"]
    curve_columns = [
        "curve_next_contract",
        "curve_next_settlement",
        "curve_next_close",
        "curve_next_volume",
        "curve_next_open_interest",
        "curve_next_delivery_month_number",
        "curve_month_gap",
    ]
    for column in quote_columns + curve_columns:
        out[column] = np.nan

    if quotes.empty:
        return out.drop(columns=["_row_id"])

    next_quotes = quotes.rename(
        columns={
            "contract": "next_contract",
            "settlement": "next_settlement",
            "close": "next_close",
            "volume": "next_volume",
            "open_interest": "next_open_interest",
        }
    )
    out = out.drop(columns=quote_columns).merge(
        next_quotes,
        on=["trade_date", "instrument", "next_contract"],
        how="left",
    )

    curve_quotes = quotes.copy()
    curve_quotes["curve_next_delivery_month_number"] = _delivery_month_numbers(
        curve_quotes["contract"], curve_quotes["trade_date"]
    )
    curve_quotes = curve_quotes.rename(
        columns={
            "contract": "curve_next_contract",
            "settlement": "curve_next_settlement",
            "close": "curve_next_close",
            "volume": "curve_next_volume",
            "open_interest": "curve_next_open_interest",
        }
    )
    curve_quotes = curve_quotes.dropna(subset=["curve_next_delivery_month_number"])

    candidates = out.loc[:, ["_row_id", "trade_date", "instrument", "active_delivery_month_number"]].merge(
        curve_quotes,
        on=["trade_date", "instrument"],
        how="left",
    )
    candidate_price = candidates["curve_next_settlement"].fillna(candidates["curve_next_close"])
    candidates = candidates[
        candidates["active_delivery_month_number"].notna()
        & candidates["curve_next_delivery_month_number"].notna()
        & (candidates["curve_next_delivery_month_number"] > candidates["active_delivery_month_number"])
        & candidate_price.notna()
    ]
    if not candidates.empty:
        candidates = candidates.sort_values(
            ["_row_id", "curve_next_delivery_month_number", "curve_next_open_interest", "curve_next_volume"],
            ascending=[True, True, False, False],
        )
        picked = candidates.drop_duplicates("_row_id", keep="first").copy()
        picked.loc[:, "curve_month_gap"] = (
            picked["curve_next_delivery_month_number"] - picked["active_delivery_month_number"]
        )
        picked = picked.loc[:, ["_row_id", *curve_columns]]
        out = out.drop(columns=curve_columns).merge(picked, on="_row_id", how="left")

    fallback = out["curve_month_gap"].isna() & out["stage1_next_month_gap"].gt(0)
    out.loc[fallback, "curve_next_contract"] = out.loc[fallback, "next_contract"]
    out.loc[fallback, "curve_next_settlement"] = out.loc[fallback, "next_settlement"]
    out.loc[fallback, "curve_next_close"] = out.loc[fallback, "next_close"]
    out.loc[fallback, "curve_next_volume"] = out.loc[fallback, "next_volume"]
    out.loc[fallback, "curve_next_open_interest"] = out.loc[fallback, "next_open_interest"]
    out.loc[fallback, "curve_next_delivery_month_number"] = out.loc[fallback, "stage1_next_delivery_month_number"]
    out.loc[fallback, "curve_month_gap"] = out.loc[fallback, "stage1_next_month_gap"]
    return out.drop(columns=["_row_id"])


def _prepare_base_panel(project_root: Path) -> pd.DataFrame:
    research = _load_stage1_panel(project_root, "research_continuous_panel")
    tradable = _load_stage1_panel(project_root, "tradable_contract_panel")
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
    base = research.merge(tradable.loc[:, keep], on=["trade_date", "instrument"], how="left")
    base = base.sort_values(["instrument", "trade_date"]).reset_index(drop=True)
    base = _enrich_curve_contracts(base, project_root)
    return base


def _empty_aligned_signal(base: pd.DataFrame) -> pd.Series:
    return pd.Series(np.nan, index=base.index, dtype="float64")


def _average_signal_parts(parts: list[pd.Series], index: pd.Index) -> pd.Series:
    valid_parts = [pd.to_numeric(part, errors="coerce").reindex(index) for part in parts]
    if not valid_parts:
        return pd.Series(np.nan, index=index, dtype="float64")
    return pd.concat(valid_parts, axis=1).mean(axis=1, skipna=True).astype("float64")


def _rolling_sum_by_instrument(series: pd.Series, instruments: pd.Series, window: int) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    return values.groupby(instruments, sort=False).transform(lambda s: s.rolling(window, min_periods=window).sum())


def _rolling_mean_by_instrument(series: pd.Series, instruments: pd.Series, window: int) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    min_periods = window if window <= 20 else max(20, window // 3)
    return values.groupby(instruments, sort=False).transform(lambda s: s.rolling(window, min_periods=min_periods).mean())


def _rolling_zscore_by_instrument(series: pd.Series, instruments: pd.Series, window: int) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    min_periods = window if window <= 20 else max(20, window // 3)
    mean = values.groupby(instruments, sort=False).transform(lambda s: s.rolling(window, min_periods=min_periods).mean())
    std = values.groupby(instruments, sort=False).transform(lambda s: s.rolling(window, min_periods=min_periods).std(ddof=0))
    return ((values - mean) / std.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)


def _rolling_percentile_by_instrument(series: pd.Series, instruments: pd.Series, window: int) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")

    def _last_percentile(window_values: np.ndarray) -> float:
        clean = window_values[np.isfinite(window_values)]
        if clean.size == 0 or not np.isfinite(window_values[-1]):
            return np.nan
        return float((clean <= window_values[-1]).mean())

    min_periods = window if window <= 20 else max(20, window // 3)
    return values.groupby(instruments, sort=False).transform(
        lambda s: s.rolling(window, min_periods=min_periods).apply(_last_percentile, raw=True)
    )


def _safe_log(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    return np.log(values.where(values > 0.0))


def _numeric_column(base: pd.DataFrame, column: str) -> pd.Series:
    if column not in base.columns:
        return pd.Series(np.nan, index=base.index, dtype="float64")
    return pd.to_numeric(base[column], errors="coerce")


def _price_series(base: pd.DataFrame) -> pd.Series:
    return _numeric_column(base, "continuous_close")


def _return_series(base: pd.DataFrame) -> pd.Series:
    return _numeric_column(base, "continuous_return")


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


def _rolling_slope_by_instrument(series: pd.Series, instruments: pd.Series, window: int) -> pd.Series:
    values = _safe_log(series)

    def _slope(window_values: np.ndarray) -> float:
        if not np.isfinite(window_values).all():
            return np.nan
        x = np.arange(len(window_values), dtype="float64")
        x = x - x.mean()
        y = window_values - window_values.mean()
        denominator = float(np.square(x).sum())
        if denominator == 0.0:
            return np.nan
        return float((x * y).sum() / denominator * len(window_values))

    return values.groupby(instruments, sort=False).transform(
        lambda s: s.rolling(window, min_periods=window).apply(_slope, raw=True)
    )


def _momentum(base: pd.DataFrame, window: int) -> pd.Series:
    price = _price_series(base)
    return price.groupby(base["instrument"], sort=False).pct_change(window, fill_method=None)


def _signed_rolling_return(base: pd.DataFrame, window: int) -> pd.Series:
    return np.sign(_rolling_sum_by_instrument(_return_series(base), base["instrument"], window))


def _active_price(base: pd.DataFrame) -> pd.Series:
    return _numeric_column(base, "settlement").fillna(_numeric_column(base, "close"))


def _trade_value(base: pd.DataFrame) -> pd.Series:
    amount = _numeric_column(base, "amount")
    proxy = _numeric_column(base, "volume") * _numeric_column(base, "close") * _numeric_column(base, "multiplier").fillna(1.0)
    return amount.fillna(proxy)


def _curve_spread(base: pd.DataFrame) -> pd.Series:
    active_price = pd.to_numeric(base["settlement"], errors="coerce").fillna(pd.to_numeric(base["close"], errors="coerce"))
    deferred_price = pd.to_numeric(base["curve_next_settlement"], errors="coerce").fillna(
        pd.to_numeric(base["curve_next_close"], errors="coerce")
    )
    spread = active_price / deferred_price.replace(0.0, np.nan) - 1.0
    return spread.replace([np.inf, -np.inf], np.nan)


def _annualized_carry(base: pd.DataFrame) -> pd.Series:
    month_gap = _numeric_column(base, "curve_month_gap")
    carry = _curve_spread(base) * 12.0 / month_gap.replace(0.0, np.nan)
    return carry.where(month_gap > 0.0).replace([np.inf, -np.inf], np.nan)


def _basis_raw(base: pd.DataFrame) -> pd.Series:
    active_price = _active_price(base)
    if "spot_close" in base.columns:
        benchmark = _numeric_column(base, "spot_close")
        raw = benchmark / active_price.replace(0.0, np.nan) - 1.0
    elif "benchmark_close" in base.columns:
        benchmark = _numeric_column(base, "benchmark_close")
        raw = benchmark / active_price.replace(0.0, np.nan) - 1.0
    else:
        raw = _curve_spread(base)
    return raw.replace([np.inf, -np.inf], np.nan)


def _price_zscore(base: pd.DataFrame, window: int) -> pd.Series:
    price = _price_series(base)
    mean = _rolling_mean_by_instrument(price, base["instrument"], window)
    std = _rolling_std_by_instrument(price, base["instrument"], window)
    return ((price - mean) / std.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)


def _rsi_reversal(base: pd.DataFrame, window: int) -> pd.Series:
    price = _price_series(base)
    delta = price.groupby(base["instrument"], sort=False).diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = _rolling_mean_by_instrument(gain, base["instrument"], window)
    avg_loss = _rolling_mean_by_instrument(loss, base["instrument"], window)
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    return (-(rsi - 50.0) / 50.0).replace([np.inf, -np.inf], np.nan)


def calculate_trend_signal(base: pd.DataFrame, windows: list[int]) -> pd.Series:
    """趋势信号：多个窗口的过去收益率均值，正数表示上涨趋势更强。"""

    price = pd.to_numeric(base["continuous_close"], errors="coerce")
    parts = [price.groupby(base["instrument"], sort=False).pct_change(window, fill_method=None) for window in windows]
    return _average_signal_parts(parts, base.index)


def calculate_carry_signal(base: pd.DataFrame, windows: list[int]) -> pd.Series:
    """期限结构 carry：近月相对远月越贵，第一版定义为越偏多。

    经济含义：
    - active/deferred - 1 > 0 代表 backwardation，长仓滚动收益直觉更友好。
    - active/deferred - 1 < 0 代表 contango，长仓滚动收益直觉更差。
    - 用 month_gap 做年化，避免 1 个月价差和 6 个月价差直接混比。
    """

    spread = _curve_spread(base)
    month_gap = pd.to_numeric(base["curve_month_gap"], errors="coerce")
    annualized_carry = spread * 12.0 / month_gap.replace(0.0, np.nan)
    annualized_carry = annualized_carry.where(month_gap > 0.0).replace([np.inf, -np.inf], np.nan)
    if not windows:
        return annualized_carry.astype("float64")
    parts = [_rolling_mean_by_instrument(annualized_carry, base["instrument"], window) for window in windows]
    return _average_signal_parts(parts, base.index)


def calculate_basis_signal(base: pd.DataFrame, windows: list[int]) -> pd.Series:
    """基差信号第一版：优先使用 spot/benchmark；没有时使用期货曲线代理。

    如果后续 base 中接入 spot_close 或 benchmark_close：
    - futures 相对 spot 越便宜，信号越偏多。

    当前 Stage1 尚未接现货，所以使用 active-vs-deferred curve spread 的时间序列 z-score：
    - backwardation 相对自身历史越强，信号越偏多。
    """

    active_price = pd.to_numeric(base["settlement"], errors="coerce").fillna(pd.to_numeric(base["close"], errors="coerce"))
    if "spot_close" in base.columns:
        benchmark = pd.to_numeric(base["spot_close"], errors="coerce")
        raw_basis = benchmark / active_price.replace(0.0, np.nan) - 1.0
    elif "benchmark_close" in base.columns:
        benchmark = pd.to_numeric(base["benchmark_close"], errors="coerce")
        raw_basis = benchmark / active_price.replace(0.0, np.nan) - 1.0
    else:
        raw_basis = _curve_spread(base)
    raw_basis = raw_basis.replace([np.inf, -np.inf], np.nan)
    z_windows = windows or [60]
    parts = [_rolling_zscore_by_instrument(raw_basis, base["instrument"], window) for window in z_windows]
    return _average_signal_parts(parts, base.index)


def calculate_reversal_signal(base: pd.DataFrame, windows: list[int]) -> pd.Series:
    """短期反转信号：最近窗口跌得越多，下一期越偏多。"""

    returns = pd.to_numeric(base["continuous_return"], errors="coerce")
    parts = [-_rolling_sum_by_instrument(returns, base["instrument"], window) for window in windows]
    return _average_signal_parts(parts, base.index)


def calculate_volume_oi_signal(base: pd.DataFrame, windows: list[int]) -> pd.Series:
    """成交量/持仓确认信号：价格方向乘以持仓或成交活跃度变化。"""

    returns = pd.to_numeric(base["continuous_return"], errors="coerce")
    oi_change = _safe_log(base["open_interest"]).groupby(base["instrument"], sort=False).diff()
    volume_change = _safe_log(base["volume"]).groupby(base["instrument"], sort=False).diff()

    parts = []
    for window in windows:
        price_direction = np.sign(_rolling_sum_by_instrument(returns, base["instrument"], window))
        oi_z = _rolling_zscore_by_instrument(oi_change, base["instrument"], max(60, window * 6))
        volume_z = _rolling_zscore_by_instrument(volume_change, base["instrument"], max(60, window * 6))
        activity_z = oi_z.combine_first(volume_z)
        parts.append(price_direction * activity_z)
    return _average_signal_parts(parts, base.index)


def calculate_liquidity_stress_signal(base: pd.DataFrame, windows: list[int]) -> pd.Series:
    """流动性压力：正数表示压力更高，不代表更偏多。"""

    stress_windows = windows or [20, 60]
    volume_log = _safe_log(base["volume"])
    amount_log = _safe_log(base["amount"]) if "amount" in base.columns else pd.Series(np.nan, index=base.index)

    parts = []
    for window in stress_windows:
        volume_stress = -_rolling_zscore_by_instrument(volume_log, base["instrument"], max(20, window))
        amount_stress = -_rolling_zscore_by_instrument(amount_log, base["instrument"], max(20, window))
        parts.append(volume_stress.combine_first(amount_stress))

    stress = _average_signal_parts(parts, base.index)
    roll_penalty = base["roll_flag"].fillna(False).astype(bool).astype(float) * 0.5

    close = pd.to_numeric(base["close"], errors="coerce")
    upper = pd.to_numeric(base["upper_limit"], errors="coerce")
    lower = pd.to_numeric(base["lower_limit"], errors="coerce")
    band = (upper - lower).replace(0.0, np.nan)
    upper_distance = (upper - close) / band
    lower_distance = (close - lower) / band
    near_limit = (upper_distance.between(0.0, 0.03) | lower_distance.between(0.0, 0.03)).astype(float)

    missing_price = close.isna().astype(float)
    return (stress + roll_penalty + near_limit + missing_price).replace([np.inf, -np.inf], np.nan).astype("float64")


def _as_int(value: object, default: int) -> int:
    try:
        if _is_missing(value):
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_int_list(value: object, default: list[int]) -> list[int]:
    if isinstance(value, list):
        out = [_as_int(item, 0) for item in value]
        return [item for item in out if item > 0] or default
    return default


def _candidate_parameters(candidate: dict[str, Any]) -> dict[str, Any]:
    excluded = {"sleeve", "signal_name", "kind", "enabled", "use_as_alpha", "expected_direction"}
    return {key: value for key, value in candidate.items() if key not in excluded}


def _candidate_specs(signal_config: dict[str, Any]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for sleeve, spec in signal_config.get("signal_sleeves", {}).items():
        sleeve_enabled = bool(spec.get("enabled", False))
        sleeve_use_as_alpha = bool(spec.get("use_as_alpha", True))
        configured = spec.get("candidates", [])
        if not configured:
            configured = [
                {
                    "signal_name": f"{sleeve}_legacy",
                    "kind": "legacy",
                    "windows": spec.get("windows", []),
                }
            ]
        for candidate in configured:
            row = dict(candidate)
            row["sleeve"] = sleeve
            row["signal_name"] = str(row.get("signal_name") or f"{sleeve}_{row.get('kind', 'candidate')}")
            row["kind"] = str(row.get("kind", "legacy"))
            row["enabled"] = sleeve_enabled and bool(row.get("enabled", True))
            row["use_as_alpha"] = bool(row.get("use_as_alpha", sleeve_use_as_alpha))
            row["expected_direction"] = str(
                row.get(
                    "expected_direction",
                    spec.get(
                        "expected_direction",
                        "higher_means_more_long" if row["use_as_alpha"] else "higher_means_more_stress",
                    ),
                )
            )
            candidates.append(row)
    return candidates


def _calculate_trend_candidate(base: pd.DataFrame, candidate: dict[str, Any]) -> pd.Series:
    kind = candidate["kind"]
    window = _as_int(candidate.get("window"), 60)
    if kind == "legacy":
        return calculate_trend_signal(base, _as_int_list(candidate.get("windows"), [20, 60, 120]))
    if kind == "momentum":
        return _momentum(base, window)
    if kind == "momentum_combo":
        windows = _as_int_list(candidate.get("windows"), [20, 60, 120])
        return _average_signal_parts([_momentum(base, item) for item in windows], base.index)
    if kind == "ma_cross":
        fast = _as_int(candidate.get("fast_window"), 20)
        slow = _as_int(candidate.get("slow_window"), 120)
        price = _price_series(base)
        fast_ma = _rolling_mean_by_instrument(price, base["instrument"], fast)
        slow_ma = _rolling_mean_by_instrument(price, base["instrument"], slow)
        return (fast_ma / slow_ma.replace(0.0, np.nan) - 1.0).replace([np.inf, -np.inf], np.nan)
    if kind == "breakout":
        price = _price_series(base)
        low = _rolling_min_by_instrument(price, base["instrument"], window)
        high = _rolling_max_by_instrument(price, base["instrument"], window)
        return ((price - low) / (high - low).replace(0.0, np.nan) * 2.0 - 1.0).replace([np.inf, -np.inf], np.nan)
    if kind == "trend_slope":
        return _rolling_slope_by_instrument(_price_series(base), base["instrument"], window)
    if kind == "vol_adjusted_momentum":
        returns = _return_series(base)
        vol = _rolling_std_by_instrument(returns, base["instrument"], window)
        return (_momentum(base, window) / (vol * np.sqrt(window)).replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)
    return _empty_aligned_signal(base)


def _calculate_carry_candidate(base: pd.DataFrame, candidate: dict[str, Any]) -> pd.Series:
    kind = candidate["kind"]
    window = _as_int(candidate.get("window"), 60)
    spread = _curve_spread(base)
    carry = _annualized_carry(base)
    if kind == "legacy":
        return calculate_carry_signal(base, _as_int_list(candidate.get("windows"), [20, 60]))
    if kind == "carry_spread":
        return spread
    if kind == "annualized_carry":
        return carry
    if kind == "carry_zscore":
        return _rolling_zscore_by_instrument(carry, base["instrument"], window)
    if kind == "carry_change":
        return carry.groupby(base["instrument"], sort=False).diff(window)
    if kind == "carry_momentum":
        carry_change = carry.groupby(base["instrument"], sort=False).diff()
        return _rolling_mean_by_instrument(carry_change, base["instrument"], window)
    if kind == "backwardation_dummy":
        return pd.Series(np.sign(spread), index=base.index, dtype="float64")
    if kind == "contango_pressure":
        return spread.clip(upper=0.0)
    return _empty_aligned_signal(base)


def _calculate_basis_candidate(base: pd.DataFrame, candidate: dict[str, Any]) -> pd.Series:
    kind = candidate["kind"]
    window = _as_int(candidate.get("window"), 60)
    raw = _basis_raw(base)
    if kind == "legacy":
        return calculate_basis_signal(base, _as_int_list(candidate.get("windows"), [20, 60]))
    if kind == "basis_proxy_spread":
        return raw
    if kind == "basis_proxy_zscore":
        return _rolling_zscore_by_instrument(raw, base["instrument"], window)
    if kind == "basis_proxy_change":
        return raw.groupby(base["instrument"], sort=False).diff(window)
    if kind == "basis_proxy_momentum":
        return _rolling_mean_by_instrument(raw.groupby(base["instrument"], sort=False).diff(), base["instrument"], window)
    return _empty_aligned_signal(base)


def _calculate_reversal_candidate(base: pd.DataFrame, candidate: dict[str, Any]) -> pd.Series:
    kind = candidate["kind"]
    window = _as_int(candidate.get("window"), 5)
    returns = _return_series(base)
    if kind == "legacy":
        return calculate_reversal_signal(base, _as_int_list(candidate.get("windows"), [5, 10]))
    if kind == "reversal":
        return -_rolling_sum_by_instrument(returns, base["instrument"], window)
    if kind in {"overextension_zscore", "bollinger_reversal"}:
        return -_price_zscore(base, window)
    if kind == "large_move_reversal":
        recent = _rolling_sum_by_instrument(returns, base["instrument"], window)
        recent_z = _rolling_zscore_by_instrument(recent, base["instrument"], max(60, window * 12))
        return -recent_z
    if kind == "rsi_reversal":
        return _rsi_reversal(base, window)
    return _empty_aligned_signal(base)


def _calculate_volume_oi_candidate(base: pd.DataFrame, candidate: dict[str, Any]) -> pd.Series:
    kind = candidate["kind"]
    window = _as_int(candidate.get("window"), 20)
    returns = _return_series(base)
    direction = np.sign(_rolling_sum_by_instrument(returns, base["instrument"], window))
    volume_log = _safe_log(_numeric_column(base, "volume"))
    oi_log = _safe_log(_numeric_column(base, "open_interest"))
    volume_change = volume_log.groupby(base["instrument"], sort=False).diff()
    oi_change = oi_log.groupby(base["instrument"], sort=False).diff()
    if kind == "legacy":
        return calculate_volume_oi_signal(base, _as_int_list(candidate.get("windows"), [5, 20]))
    if kind == "oi_change_directional":
        oi_window_change = oi_log.groupby(base["instrument"], sort=False).diff(window)
        return direction * oi_window_change
    if kind == "volume_zscore_directional":
        return direction * _rolling_zscore_by_instrument(volume_log, base["instrument"], window)
    if kind == "oi_zscore_directional":
        return direction * _rolling_zscore_by_instrument(oi_log, base["instrument"], window)
    if kind == "price_oi_confirmation":
        oi_z = _rolling_zscore_by_instrument(oi_change, base["instrument"], max(60, window * 6))
        return direction * oi_z
    if kind == "price_volume_confirmation":
        volume_z = _rolling_zscore_by_instrument(volume_change, base["instrument"], max(60, window * 6))
        return direction * volume_z
    if kind == "participation_ratio_directional":
        participation = volume_log - oi_log
        return direction * _rolling_zscore_by_instrument(participation, base["instrument"], window)
    if kind == "volume_oi_divergence":
        volume_z = _rolling_zscore_by_instrument(volume_log, base["instrument"], window)
        oi_z = _rolling_zscore_by_instrument(oi_log, base["instrument"], window)
        return direction * (volume_z - oi_z)
    return _empty_aligned_signal(base)


def _near_limit_stress(base: pd.DataFrame) -> pd.Series:
    close = _numeric_column(base, "close")
    upper = _numeric_column(base, "upper_limit")
    lower = _numeric_column(base, "lower_limit")
    band = (upper - lower).replace(0.0, np.nan)
    upper_distance = (upper - close) / band
    lower_distance = (close - lower) / band
    return (upper_distance.between(0.0, 0.03) | lower_distance.between(0.0, 0.03)).astype(float)


def _realized_vol(base: pd.DataFrame, window: int) -> pd.Series:
    return _rolling_std_by_instrument(_return_series(base), base["instrument"], window) * np.sqrt(252.0)


def _trend_efficiency(base: pd.DataFrame, window: int) -> pd.Series:
    path = _momentum(base, window).abs()
    churn = _rolling_sum_by_instrument(_return_series(base).abs(), base["instrument"], window)
    return (path / churn.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)


def _drawdown_pressure(base: pd.DataFrame, window: int) -> pd.Series:
    price = _price_series(base)
    rolling_high = _rolling_max_by_instrument(price, base["instrument"], window)
    drawdown = (price / rolling_high.replace(0.0, np.nan) - 1.0).replace([np.inf, -np.inf], np.nan)
    return -drawdown.clip(upper=0.0)


def _high_low_range_vol(base: pd.DataFrame, window: int) -> pd.Series:
    high = _numeric_column(base, "high")
    low = _numeric_column(base, "low")
    range_ratio = (high / low.replace(0.0, np.nan) - 1.0).replace([np.inf, -np.inf], np.nan)
    return _rolling_mean_by_instrument(range_ratio, base["instrument"], window) * np.sqrt(252.0)


def _calculate_liquidity_candidate(base: pd.DataFrame, candidate: dict[str, Any]) -> pd.Series:
    kind = candidate["kind"]
    window = _as_int(candidate.get("window"), 20)
    volume_log = _safe_log(_numeric_column(base, "volume"))
    value_log = _safe_log(_trade_value(base))
    oi_log = _safe_log(_numeric_column(base, "open_interest"))
    if kind == "legacy":
        return calculate_liquidity_stress_signal(base, _as_int_list(candidate.get("windows"), [20, 60]))
    if kind == "volume_stress":
        return -_rolling_zscore_by_instrument(volume_log, base["instrument"], window)
    if kind == "amount_stress":
        return -_rolling_zscore_by_instrument(value_log, base["instrument"], window)
    if kind == "open_interest_stress":
        return -_rolling_zscore_by_instrument(oi_log, base["instrument"], window)
    if kind == "roll_day_stress":
        roll = base["roll_flag"] if "roll_flag" in base.columns else pd.Series(False, index=base.index)
        return roll.fillna(False).astype(bool).astype(float)
    if kind == "near_limit_stress":
        return _near_limit_stress(base)
    if kind == "missing_price_stress":
        return _numeric_column(base, "close").isna().astype(float)
    if kind == "turnover_collapse":
        volume_change = volume_log.groupby(base["instrument"], sort=False).diff()
        return -_rolling_zscore_by_instrument(volume_change, base["instrument"], window)
    if kind == "active_next_liquidity_gap":
        active_liquidity = np.log1p(_numeric_column(base, "volume")) + np.log1p(_numeric_column(base, "open_interest"))
        next_liquidity = np.log1p(_numeric_column(base, "curve_next_volume")) + np.log1p(
            _numeric_column(base, "curve_next_open_interest")
        )
        return (active_liquidity - next_liquidity).replace([np.inf, -np.inf], np.nan)
    return _empty_aligned_signal(base)


def _calculate_instrument_state_candidate(base: pd.DataFrame, candidate: dict[str, Any]) -> pd.Series:
    kind = candidate["kind"]
    window = _as_int(candidate.get("window"), 20)
    if kind == "realized_vol":
        return _realized_vol(base, window)
    if kind == "realized_vol_ratio":
        fast = _as_int(candidate.get("fast_window"), 20)
        slow = _as_int(candidate.get("slow_window"), 60)
        return (_realized_vol(base, fast) / _realized_vol(base, slow).replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)
    if kind == "vol_of_vol":
        vol = _realized_vol(base, 20)
        return _rolling_std_by_instrument(vol, base["instrument"], window)
    if kind == "trend_efficiency":
        return _trend_efficiency(base, window)
    if kind == "choppiness":
        return (1.0 - _trend_efficiency(base, window)).replace([np.inf, -np.inf], np.nan)
    if kind == "drawdown_pressure":
        return _drawdown_pressure(base, window)
    if kind == "high_low_range_vol":
        return _high_low_range_vol(base, window)
    if kind == "margin_rate":
        return _numeric_column(base, "margin_rate")
    if kind == "volume_percentile":
        return _rolling_percentile_by_instrument(_numeric_column(base, "volume"), base["instrument"], window)
    if kind == "open_interest_percentile":
        return _rolling_percentile_by_instrument(_numeric_column(base, "open_interest"), base["instrument"], window)
    if kind == "near_limit_flag":
        return _near_limit_stress(base)
    return _empty_aligned_signal(base)


def calculate_candidate_signal(base: pd.DataFrame, candidate: dict[str, Any]) -> pd.Series:
    sleeve = candidate["sleeve"]
    if sleeve == "trend":
        raw = _calculate_trend_candidate(base, candidate)
    elif sleeve == "carry":
        raw = _calculate_carry_candidate(base, candidate)
    elif sleeve == "basis":
        raw = _calculate_basis_candidate(base, candidate)
    elif sleeve == "reversal":
        raw = _calculate_reversal_candidate(base, candidate)
    elif sleeve == "volume_oi":
        raw = _calculate_volume_oi_candidate(base, candidate)
    elif sleeve == "liquidity_stress":
        raw = _calculate_liquidity_candidate(base, candidate)
    elif sleeve == "instrument_state":
        raw = _calculate_instrument_state_candidate(base, candidate)
    else:
        raw = _empty_aligned_signal(base)
    return pd.to_numeric(raw, errors="coerce").reindex(base.index).astype("float64")


SLEEVE_CALCULATORS = {
    "trend": calculate_trend_signal,
    "carry": calculate_carry_signal,
    "basis": calculate_basis_signal,
    "reversal": calculate_reversal_signal,
    "volume_oi": calculate_volume_oi_signal,
    "liquidity_stress": calculate_liquidity_stress_signal,
}


def _winsorize_by_date(series: pd.Series, dates: pd.Series, quantiles: tuple[float, float]) -> pd.Series:
    frame = pd.DataFrame({"trade_date": dates, "value": series})
    lower_q, upper_q = quantiles

    def _clip(group: pd.Series) -> pd.Series:
        non_null = group.dropna()
        if non_null.empty:
            return group
        lower = non_null.quantile(lower_q)
        upper = non_null.quantile(upper_q)
        return group.clip(lower, upper)

    return frame.groupby("trade_date", group_keys=False)["value"].apply(_clip).reindex(series.index)


def _cross_sectional_median_mad(series: pd.Series, dates: pd.Series) -> pd.Series:
    frame = pd.DataFrame({"trade_date": dates, "value": series})

    def _standardize(group: pd.Series) -> pd.Series:
        median = group.median(skipna=True)
        mad = (group - median).abs().median(skipna=True)
        if pd.isna(mad) or mad == 0:
            return group * np.nan
        return (group - median) / (1.4826 * mad)

    return frame.groupby("trade_date", group_keys=False)["value"].apply(_standardize).reindex(series.index)


def _rolling_time_series_zscore(base: pd.DataFrame, series: pd.Series, window: int = 252) -> pd.Series:
    frame = base.loc[:, ["instrument", "trade_date"]].copy()
    frame["value"] = series
    out = []
    for _, group in frame.groupby("instrument", sort=False):
        values = group["value"]
        mean = values.rolling(window, min_periods=max(20, window // 5)).mean()
        std = values.rolling(window, min_periods=max(20, window // 5)).std(ddof=0)
        out.append((values - mean) / std.replace(0, np.nan))
    return pd.concat(out).sort_index().reindex(series.index)


def standardize_signal(base: pd.DataFrame, raw_signal: pd.Series, signal_config: dict[str, Any]) -> pd.Series:
    standardization = signal_config.get("standardization", {})
    quantiles = tuple(standardization.get("winsor_quantiles", [0.01, 0.99]))
    clipped = _winsorize_by_date(raw_signal, base["trade_date"], quantiles) if len(quantiles) == 2 else raw_signal

    method = standardization.get("cross_sectional_method", "median_mad")
    if method == "median_mad":
        standardized = _cross_sectional_median_mad(clipped, base["trade_date"])
    else:
        standardized = _rolling_time_series_zscore(base, clipped)
    return standardized.replace([np.inf, -np.inf], np.nan)


def risk_adjust_signal(base: pd.DataFrame, standardized_signal: pd.Series) -> pd.Series:
    returns = pd.to_numeric(base.get("continuous_return"), errors="coerce")
    vol = returns.groupby(base["instrument"]).transform(lambda s: s.rolling(60, min_periods=20).std(ddof=0))
    median_vol = vol.groupby(base["trade_date"]).transform("median")
    adjustment = (median_vol / vol.replace(0, np.nan)).clip(lower=0.25, upper=4.0)
    return (standardized_signal * adjustment).replace([np.inf, -np.inf], np.nan)


def _build_one_candidate(
    base: pd.DataFrame,
    candidate: dict[str, Any],
    signal_config: dict[str, Any],
) -> pd.DataFrame:
    raw = calculate_candidate_signal(base, candidate)
    if bool(candidate.get("use_as_alpha", True)):
        standardized = standardize_signal(base, raw, signal_config)
        risk_adjusted = risk_adjust_signal(base, standardized)
    else:
        standardized = raw.copy()
        risk_adjusted = raw.copy()

    out = pd.DataFrame(
        {
            "trade_date": base["trade_date"].dt.date.astype(str),
            "instrument": base["instrument"],
            "sector": base["sector"],
            "sleeve": candidate["sleeve"],
            "signal_name": candidate["signal_name"],
            "raw_signal": raw,
            "standardized_signal": standardized,
            "risk_adjusted_signal": risk_adjusted,
            "expected_direction": candidate["expected_direction"],
            "feature_asof_date": base["trade_date"].dt.date.astype(str),
        }
    )
    return out.reindex(columns=SIGNAL_COLUMNS)


def build_signal_sleeves(signal_config: dict[str, Any], *, project_root: Path | None = None) -> pd.DataFrame:
    project_root = project_root or Path(__file__).resolve().parents[3]
    base = _prepare_base_panel(project_root)
    if base.empty:
        return empty_frame(SIGNAL_COLUMNS)

    parts = []
    for candidate in _candidate_specs(signal_config):
        if not candidate.get("enabled", False):
            continue
        parts.append(_build_one_candidate(base, candidate, signal_config))
    if not parts:
        return empty_frame(SIGNAL_COLUMNS)
    return pd.concat(parts, ignore_index=True).reindex(columns=SIGNAL_COLUMNS)


def build_signal_metadata(signal_config: dict[str, Any]) -> pd.DataFrame:
    def _intended_usage(candidate: dict[str, Any]) -> str:
        sleeve = str(candidate["sleeve"])
        if sleeve == "instrument_state":
            return "regime_feature"
        if sleeve == "liquidity_stress":
            return "risk_overlay"
        if bool(candidate.get("use_as_alpha", True)):
            return "alpha"
        return "regime_feature"

    def _valid_scopes(candidate: dict[str, Any]) -> str:
        sleeve = str(candidate["sleeve"])
        if sleeve == "instrument_state":
            return "instrument,sector,global"
        if sleeve == "liquidity_stress":
            return "instrument,sector,global"
        return "instrument,sector,global"

    def _source_columns(candidate: dict[str, Any]) -> list[str]:
        sleeve = str(candidate["sleeve"])
        kind = str(candidate["kind"])
        if sleeve == "trend" or kind in {"realized_vol", "realized_vol_ratio", "vol_of_vol", "trend_efficiency", "choppiness", "drawdown_pressure"}:
            return ["continuous_close", "continuous_return"]
        if sleeve in {"carry", "basis"}:
            return [
                "settlement",
                "close",
                "curve_next_settlement",
                "curve_next_close",
                "curve_month_gap",
            ]
        if sleeve == "volume_oi":
            return ["continuous_return", "volume", "open_interest"]
        if sleeve == "liquidity_stress":
            return ["volume", "amount", "open_interest", "roll_flag", "upper_limit", "lower_limit", "close"]
        if kind == "high_low_range_vol":
            return ["high", "low"]
        if kind == "margin_rate":
            return ["margin_rate"]
        if kind == "volume_percentile":
            return ["volume"]
        if kind == "open_interest_percentile":
            return ["open_interest"]
        if kind == "near_limit_flag":
            return ["upper_limit", "lower_limit", "close"]
        return ["continuous_close", "continuous_return"]

    def _aggregation_hint(candidate: dict[str, Any]) -> str:
        sleeve = str(candidate["sleeve"])
        name = str(candidate["signal_name"])
        if sleeve == "trend" or "trend" in name or "momentum" in name:
            return "breadth_positive,median,dispersion"
        if sleeve in {"carry", "basis"}:
            return "median,breadth_positive,dispersion"
        if sleeve in {"liquidity_stress", "instrument_state"}:
            return "median,p90,breadth_high"
        return "median,dispersion"

    def _proxy_description(candidate: dict[str, Any]) -> str:
        sleeve = str(candidate["sleeve"])
        if sleeve == "basis":
            return "Proxy only: uses active-vs-deferred futures curve because spot/index benchmark is not connected yet."
        if sleeve == "carry":
            return "Term-structure proxy: uses active-vs-deferred futures curve and delivery-month gap."
        return ""

    rows = []
    for candidate in _candidate_specs(signal_config):
        sleeve = str(candidate["sleeve"])
        is_curve_proxy = sleeve in {"carry", "basis"}
        rows.append(
            {
                "sleeve": candidate["sleeve"],
                "signal_name": candidate["signal_name"],
                "enabled": bool(candidate.get("enabled", False)),
                "use_as_alpha": bool(candidate.get("use_as_alpha", True)),
                "intended_usage": _intended_usage(candidate),
                "valid_scopes": _valid_scopes(candidate),
                "kind": candidate["kind"],
                "parameters": json.dumps(_candidate_parameters(candidate), ensure_ascii=False, sort_keys=True),
                "expected_direction": candidate["expected_direction"],
                "source_stage": "stage1_market_panel_and_raw_contract_quotes" if is_curve_proxy else "stage1_market_panel",
                "source_columns": ",".join(_source_columns(candidate)),
                "asof_policy": "trade_date_t_close_visible_for_t_plus_1_execution",
                "aggregation_method_hint": _aggregation_hint(candidate),
                "is_proxy": is_curve_proxy,
                "proxy_description": _proxy_description(candidate),
                "requires_spot_data_for_true_basis": sleeve == "basis",
                "data_quality_dependency": "curve_next_contract_available" if is_curve_proxy else "stage1_active_contract_panel_available",
                "implementation_status": "implemented_first_pass",
            }
        )
    return pd.DataFrame(rows, columns=SIGNAL_METADATA_COLUMNS)


def build_signal_quality_report(signal_panel: pd.DataFrame, signal_config: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for candidate in _candidate_specs(signal_config):
        if signal_panel.empty:
            frame = pd.DataFrame()
        else:
            frame = signal_panel[
                signal_panel["sleeve"].eq(candidate["sleeve"])
                & signal_panel["signal_name"].eq(candidate["signal_name"])
            ]
        raw_non_null = int(frame["raw_signal"].notna().sum()) if not frame.empty else 0
        standardized_non_null = int(frame["standardized_signal"].notna().sum()) if not frame.empty else 0
        enabled = bool(candidate.get("enabled", False))
        rows.append(
            {
                "sleeve": candidate["sleeve"],
                "signal_name": candidate["signal_name"],
                "enabled": enabled,
                "use_as_alpha": bool(candidate.get("use_as_alpha", True)),
                "status": "ready" if raw_non_null > 0 else ("todo_pending" if enabled else "disabled"),
                "n_rows": len(frame),
                "n_raw_non_null": raw_non_null,
                "n_standardized_non_null": standardized_non_null,
                "n_instruments": frame["instrument"].nunique() if not frame.empty else 0,
                "first_date": frame["trade_date"].min() if not frame.empty else pd.NA,
                "last_date": frame["trade_date"].max() if not frame.empty else pd.NA,
                "notes": "当前数据不足以产生该 sleeve 信号，请检查 Stage1 raw snapshots 或外部 benchmark。"
                if enabled and raw_non_null == 0
                else "",
            }
        )
    return pd.DataFrame(rows, columns=SIGNAL_QUALITY_COLUMNS)


def build_stage2_dataset(configs: dict[str, dict[str, Any]], *, project_root: Path) -> Stage2Build:
    signal_config = configs["signal_allocation"]
    signal_panel = build_signal_sleeves(signal_config, project_root=project_root)
    metadata = build_signal_metadata(signal_config)
    quality = build_signal_quality_report(signal_panel, signal_config)
    notes = [
        "Stage2 builds a sleeve -> signal_name -> raw_signal candidate panel with t-asof data only.",
        "Basis currently uses a futures curve proxy until spot/index benchmarks are connected.",
        "Liquidity stress candidates are emitted for risk overlay and confidence haircuts, not direct alpha.",
    ]
    return Stage2Build(
        tables={
            "signal_sleeves": signal_panel,
            "signal_metadata": metadata,
            "signal_quality_report": quality,
        },
        notes=notes,
    )
