"""Stage1 daily futures panels built from AkShare exchange daily data."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import importlib
import os
from pathlib import Path
import re
import signal
from typing import Any

import pandas as pd

from cta_regime.artifacts import empty_frame
from cta_regime.schemas import RESEARCH_PANEL_COLUMNS, TRADABLE_PANEL_COLUMNS


DAILY_SOURCE_AUDIT_COLUMNS = [
    "source_name",
    "market",
    "start_date",
    "end_date",
    "status",
    "rows",
    "raw_path",
    "error",
]

DATA_QUALITY_COLUMNS = [
    "instrument",
    "sector",
    "exchange",
    "raw_rows",
    "selected_rows",
    "trade_dates",
    "unique_active_contracts",
    "roll_count",
    "missing_active_price_rows",
    "first_day_uses_same_day_selection",
    "contract_master_status",
    "notes",
]


class _AkShareRequestTimeout(TimeoutError):
    pass


@dataclass(frozen=True)
class Stage1Build:
    tables: dict[str, pd.DataFrame]
    raw_files: dict[str, Path]
    notes: list[str]


def _today_iso() -> str:
    return date.today().isoformat()


def _compact_date(value: str) -> str:
    return value.replace("-", "")


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def _is_missing(value: object) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except TypeError:
        return False


def _to_float_series(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(pd.NA, index=frame.index, dtype="object")
    return pd.to_numeric(frame[column], errors="coerce")


def _contract_product(contract: object) -> str | object:
    if _is_missing(contract):
        return pd.NA
    match = re.match(r"([A-Za-z]+)", str(contract).strip())
    return match.group(1).upper() if match else pd.NA


def _write_raw(frame: pd.DataFrame, raw_dir: Path, source_name: str) -> Path:
    path = raw_dir / f"{_safe_name(source_name)}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def _chunk_date_ranges(start_date: str, end_date: str, chunk_years: int) -> list[tuple[str, str]]:
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    if chunk_years <= 0 or start >= end:
        return [(start.date().isoformat(), end.date().isoformat())]
    chunks: list[tuple[str, str]] = []
    cursor = start
    while cursor <= end:
        chunk_end = min(cursor + pd.DateOffset(years=chunk_years) - pd.DateOffset(days=1), end)
        chunks.append((cursor.date().isoformat(), chunk_end.date().isoformat()))
        cursor = chunk_end + pd.DateOffset(days=1)
    return chunks


def _month_chunk_date_ranges(start_date: str, end_date: str, chunk_months: int) -> list[tuple[str, str]]:
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    if chunk_months <= 0 or start >= end:
        return [(start.date().isoformat(), end.date().isoformat())]
    chunks: list[tuple[str, str]] = []
    cursor = start
    while cursor <= end:
        chunk_end = min(cursor + pd.DateOffset(months=chunk_months) - pd.DateOffset(days=1), end)
        chunks.append((cursor.date().isoformat(), chunk_end.date().isoformat()))
        cursor = chunk_end + pd.DateOffset(days=1)
    return chunks


def _call_with_timeout(func: object, timeout_seconds: int, **kwargs: object) -> pd.DataFrame:
    def _handler(signum: int, frame: object) -> None:
        raise _AkShareRequestTimeout(f"AkShare request exceeded {timeout_seconds} seconds")

    if timeout_seconds <= 0:
        result = func(**kwargs)
        return result if isinstance(result, pd.DataFrame) else pd.DataFrame(result)

    previous = signal.signal(signal.SIGALRM, _handler)
    signal.alarm(timeout_seconds)
    try:
        result = func(**kwargs)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
    return result if isinstance(result, pd.DataFrame) else pd.DataFrame(result)


def _load_stage0_table(project_root: Path, name: str) -> pd.DataFrame:
    path = project_root / "outputs" / "stage0_contract_master" / f"{name}.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def _fetch_daily_sources(
    data_source_config: dict[str, Any],
    *,
    raw_dir: Path,
    start_date: str,
    end_date: str,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, dict[str, Path], list[str]]:
    stage1 = data_source_config.get("stage1", {})
    primary = stage1.get("primary", {})
    frames: dict[str, pd.DataFrame] = {}
    raw_files: dict[str, Path] = {}
    audit_rows: list[dict[str, object]] = []
    notes: list[str] = []

    if not primary.get("enabled", True):
        notes.append("AkShare Stage1 source disabled by configs/data_sources.yml.")
        return frames, pd.DataFrame(audit_rows, columns=DAILY_SOURCE_AUDIT_COLUMNS), raw_files, notes

    markets = list(primary.get("markets", []))
    source_name = f"akshare.{primary.get('function', 'get_futures_daily')}"
    if importlib.util.find_spec("akshare") is None:
        notes.append("AkShare is not installed; Stage1 wrote empty panels and source audit rows.")
        for market in markets:
            audit_rows.append(
                {
                    "source_name": source_name,
                    "market": market,
                    "start_date": start_date,
                    "end_date": end_date,
                    "status": "missing_dependency",
                    "rows": 0,
                    "raw_path": "",
                    "error": "ModuleNotFoundError: akshare",
                }
            )
        return frames, pd.DataFrame(audit_rows, columns=DAILY_SOURCE_AUDIT_COLUMNS), raw_files, notes

    ak = importlib.import_module("akshare")
    func = getattr(ak, str(primary.get("function", "get_futures_daily")))
    write_raw = bool(primary.get("write_raw_snapshots", True))
    reuse_raw = bool(primary.get("reuse_raw_snapshots", True))
    chunk_years = int(primary.get("chunk_years", 1))
    retry_months = int(primary.get("retry_failed_with_chunk_months", 0))
    timeout_seconds = int(primary.get("request_timeout_seconds", 60))
    chunks = _chunk_date_ranges(start_date, end_date, chunk_years)

    def _fetch_chunk(market: str, chunk_start: str, chunk_end: str) -> tuple[pd.DataFrame | None, dict[str, object]]:
        chunk_key = f"{source_name}.{market}.{_compact_date(chunk_start)}_{_compact_date(chunk_end)}"
        raw_path = raw_dir / f"{_safe_name(chunk_key)}.csv"
        if reuse_raw and raw_path.exists() and raw_path.stat().st_size > 0:
            try:
                frame = pd.read_csv(raw_path)
                raw_files[chunk_key] = raw_path
                return frame, {
                    "source_name": source_name,
                    "market": market,
                    "start_date": chunk_start,
                    "end_date": chunk_end,
                    "status": "cache_hit" if not frame.empty else "cache_empty",
                    "rows": len(frame),
                    "raw_path": str(raw_path),
                    "error": "",
                }
            except Exception:
                pass
        try:
            frame = _call_with_timeout(
                func,
                timeout_seconds,
                start_date=_compact_date(chunk_start),
                end_date=_compact_date(chunk_end),
                market=market,
            )
            raw_path = _write_raw(frame, raw_dir, chunk_key) if write_raw else Path("")
            if write_raw:
                raw_files[chunk_key] = raw_path
            return frame, {
                "source_name": source_name,
                "market": market,
                "start_date": chunk_start,
                "end_date": chunk_end,
                "status": "ok" if not frame.empty else "empty",
                "rows": len(frame),
                "raw_path": str(raw_path) if write_raw else "",
                "error": "",
            }
        except Exception as exc:
            return None, {
                "source_name": source_name,
                "market": market,
                "start_date": chunk_start,
                "end_date": chunk_end,
                "status": "timeout" if isinstance(exc, _AkShareRequestTimeout) else "error",
                "rows": 0,
                "raw_path": "",
                "error": f"{type(exc).__name__}: {exc}",
            }

    for market in markets:
        market_parts: list[pd.DataFrame] = []
        for chunk_start, chunk_end in chunks:
            frame, audit_row = _fetch_chunk(market, chunk_start, chunk_end)
            audit_rows.append(audit_row)
            if frame is not None and not frame.empty:
                market_parts.append(frame)
            if frame is None and retry_months > 0:
                for retry_start, retry_end in _month_chunk_date_ranges(chunk_start, chunk_end, retry_months):
                    retry_frame, retry_audit = _fetch_chunk(market, retry_start, retry_end)
                    audit_rows.append(retry_audit)
                    if retry_frame is not None and not retry_frame.empty:
                        market_parts.append(retry_frame)
        frames[f"{source_name}.{market}"] = (
            pd.concat(market_parts, ignore_index=True).drop_duplicates() if market_parts else pd.DataFrame()
        )
    audit = pd.DataFrame(audit_rows, columns=DAILY_SOURCE_AUDIT_COLUMNS)
    if (audit["status"] == "error").any():
        notes.append("Some AkShare daily market calls failed; see daily_source_audit.csv.")
    return frames, audit, raw_files, notes


def _normalize_daily_frames(
    source_frames: dict[str, pd.DataFrame],
    product_master: pd.DataFrame,
) -> pd.DataFrame:
    if product_master.empty:
        return pd.DataFrame()
    products = product_master.loc[:, ["product_code", "sector", "exchange", "multiplier", "minimum_margin_rate"]].copy()
    products["product_code"] = products["product_code"].astype(str).str.upper()
    allowed = set(products["product_code"])
    parts: list[pd.DataFrame] = []
    for key, raw in source_frames.items():
        if raw.empty:
            continue
        market = key.rsplit(".", 1)[-1]
        frame = raw.copy()
        if "index" in frame.columns:
            frame = frame.drop(columns=["index"])
        if "symbol" not in frame.columns or "date" not in frame.columns:
            continue
        out = pd.DataFrame(index=frame.index)
        out["trade_date"] = pd.to_datetime(frame["date"].astype(str), format="%Y%m%d", errors="coerce")
        bad_dates = out["trade_date"].isna()
        if bad_dates.any():
            out.loc[bad_dates, "trade_date"] = pd.to_datetime(frame.loc[bad_dates, "date"], errors="coerce")
        out["trade_date"] = out["trade_date"].dt.date.astype("string")
        out["contract"] = frame["symbol"].astype(str).str.upper().str.strip()
        if "variety" in frame.columns:
            out["instrument"] = frame["variety"].astype(str).str.upper().str.strip()
        else:
            out["instrument"] = out["contract"].map(_contract_product)
        out["exchange"] = market
        for column in ["open", "high", "low", "close", "volume", "open_interest"]:
            out[column] = _to_float_series(frame, column)
        out["amount"] = _to_float_series(frame, "turnover")
        out["settlement"] = _to_float_series(frame, "settle")
        out["prev_settlement"] = _to_float_series(frame, "pre_settle")
        out = out[out["instrument"].isin(allowed)]
        if out.empty:
            continue
        out = out.merge(
            products.rename(columns={"product_code": "instrument"}),
            on=["instrument", "exchange"],
            how="inner",
        )
        parts.append(out)
    if not parts:
        return pd.DataFrame()
    daily = pd.concat(parts, ignore_index=True)
    return daily.dropna(subset=["trade_date", "instrument", "contract"]).sort_values(
        ["trade_date", "instrument", "contract"]
    )


def _latest_product_rates(rule_history: pd.DataFrame, value_columns: list[str], fallback_column: str) -> pd.DataFrame:
    if rule_history.empty:
        return pd.DataFrame(columns=["instrument", fallback_column])
    frame = rule_history.copy()
    frame["effective_date"] = pd.to_datetime(frame.get("effective_date"), errors="coerce")
    frame = frame.sort_values(["product_code", "contract", "effective_date"], na_position="first")
    rows = []
    for product, group in frame.groupby("product_code", sort=False):
        product_rows = group[group["contract"].isna()] if "contract" in group.columns else group
        if product_rows.empty:
            product_rows = group
        value = pd.NA
        for column in value_columns:
            if column in product_rows.columns:
                series = pd.to_numeric(product_rows[column], errors="coerce").dropna()
                if not series.empty:
                    value = float(series.iloc[-1])
                    break
        rows.append({"instrument": str(product).upper(), fallback_column: value})
    return pd.DataFrame(rows)


def _enrich_limits_and_margin(
    daily: pd.DataFrame,
    product_master: pd.DataFrame,
    margin_history: pd.DataFrame,
    risk_history: pd.DataFrame,
) -> pd.DataFrame:
    if daily.empty:
        return daily
    out = daily.copy()
    margin_rates = _latest_product_rates(margin_history, ["long_margin_rate", "short_margin_rate"], "margin_rate")
    limit_rates = _latest_product_rates(risk_history, ["price_limit_rate"], "price_limit_rate")
    out = out.merge(margin_rates, on="instrument", how="left")
    out = out.merge(limit_rates, on="instrument", how="left")
    if "minimum_margin_rate" in out.columns:
        out["margin_rate"] = pd.to_numeric(out["margin_rate"], errors="coerce").fillna(
            pd.to_numeric(out["minimum_margin_rate"], errors="coerce")
        )
    out["upper_limit"] = out["prev_settlement"] * (1.0 + pd.to_numeric(out["price_limit_rate"], errors="coerce"))
    out["lower_limit"] = out["prev_settlement"] * (1.0 - pd.to_numeric(out["price_limit_rate"], errors="coerce"))
    return out


def _eligible_candidates(
    candidates: pd.DataFrame,
    *,
    trade_date: pd.Timestamp,
    fallback_days_before_last_trade: int,
) -> pd.DataFrame:
    if candidates.empty or "last_trade_date" not in candidates.columns:
        return candidates
    out = candidates.copy()
    last_trade = pd.to_datetime(out["last_trade_date"], errors="coerce")
    cutoff = trade_date + pd.tseries.offsets.BDay(fallback_days_before_last_trade)
    eligible = last_trade.isna() | (last_trade > cutoff)
    return out.loc[eligible]


def _build_selection_table(
    daily: pd.DataFrame,
    contract_master: pd.DataFrame,
    *,
    fallback_days_before_last_trade: int,
) -> pd.DataFrame:
    if daily.empty:
        return pd.DataFrame(columns=["trade_date", "instrument", "active_contract", "next_contract", "selection_source_date"])
    contract_meta = contract_master.loc[:, ["product_code", "contract", "last_trade_date", "source_status"]].copy()
    contract_meta = contract_meta.rename(columns={"product_code": "instrument"})
    contract_meta["instrument"] = contract_meta["instrument"].astype(str).str.upper()
    contract_meta["contract"] = contract_meta["contract"].astype(str).str.upper()
    candidates = daily.merge(contract_meta, on=["instrument", "contract"], how="left")
    candidates["score_oi"] = pd.to_numeric(candidates["open_interest"], errors="coerce").fillna(-1.0)
    candidates["score_volume"] = pd.to_numeric(candidates["volume"], errors="coerce").fillna(-1.0)
    candidates = candidates.sort_values(
        ["trade_date", "instrument", "score_oi", "score_volume", "contract"],
        ascending=[True, True, False, False, True],
    )
    by_day: dict[tuple[str, str], pd.DataFrame] = {
        (str(trade_date), str(instrument)): group
        for (trade_date, instrument), group in candidates.groupby(["trade_date", "instrument"], sort=False)
    }
    dates_by_instrument = {
        instrument: sorted(group["trade_date"].astype(str).unique())
        for instrument, group in candidates.groupby("instrument", sort=False)
    }
    rows: list[dict[str, object]] = []
    for instrument, dates in dates_by_instrument.items():
        for pos, trade_date_text in enumerate(dates):
            source_date_text = dates[pos - 1] if pos > 0 else trade_date_text
            source_candidates = by_day.get((source_date_text, instrument), pd.DataFrame())
            eligible = _eligible_candidates(
                source_candidates,
                trade_date=pd.Timestamp(trade_date_text),
                fallback_days_before_last_trade=fallback_days_before_last_trade,
            )
            if eligible.empty:
                eligible = source_candidates
            unique_contracts = eligible.drop_duplicates("contract", keep="first")["contract"].tolist()
            rows.append(
                {
                    "trade_date": trade_date_text,
                    "instrument": instrument,
                    "active_contract": unique_contracts[0] if unique_contracts else pd.NA,
                    "next_contract": unique_contracts[1] if len(unique_contracts) > 1 else pd.NA,
                    "selection_source_date": source_date_text,
                }
            )
    return pd.DataFrame(rows)


def _build_tradable_panel(selection: pd.DataFrame, daily: pd.DataFrame, product_master: pd.DataFrame) -> pd.DataFrame:
    if selection.empty or daily.empty:
        return empty_frame(TRADABLE_PANEL_COLUMNS)
    active_prices = daily.rename(columns={"contract": "active_contract"})
    merge_columns = [
        "trade_date",
        "instrument",
        "active_contract",
        "sector",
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
    ]
    panel = selection.merge(active_prices.loc[:, merge_columns], on=["trade_date", "instrument", "active_contract"], how="left")
    if "sector" not in panel.columns or panel["sector"].isna().any():
        sector_map = product_master.set_index("product_code")["sector"].to_dict()
        panel["sector"] = panel["instrument"].map(sector_map)
    panel = panel.sort_values(["instrument", "trade_date"])
    panel["roll_flag"] = (
        panel.groupby("instrument", sort=False)["active_contract"].transform(lambda series: series.ne(series.shift(1))).fillna(False)
    )
    first_idx = panel.groupby("instrument", sort=False).head(1).index
    panel.loc[first_idx, "roll_flag"] = False
    return panel.reindex(columns=TRADABLE_PANEL_COLUMNS)


def _build_research_panel(tradable_panel: pd.DataFrame) -> pd.DataFrame:
    if tradable_panel.empty:
        return empty_frame(RESEARCH_PANEL_COLUMNS)
    rows: list[dict[str, object]] = []
    for instrument, group in tradable_panel.sort_values(["instrument", "trade_date"]).groupby("instrument", sort=False):
        cumulative_adjustment = 0.0
        previous_contract = None
        previous_continuous = pd.NA
        sector = group["sector"].dropna().iloc[0] if group["sector"].notna().any() else pd.NA
        for _, row in group.iterrows():
            raw_price = row["settlement"] if not _is_missing(row.get("settlement")) else row.get("close")
            if _is_missing(raw_price):
                continuous_close = pd.NA
                continuous_return = pd.NA
            else:
                raw_price = float(raw_price)
                if previous_contract is not None and row["active_contract"] != previous_contract and not _is_missing(previous_continuous):
                    cumulative_adjustment = float(previous_continuous) - raw_price
                continuous_close = raw_price + cumulative_adjustment
                continuous_return = (
                    continuous_close / float(previous_continuous) - 1.0
                    if not _is_missing(previous_continuous) and float(previous_continuous) != 0.0
                    else pd.NA
                )
            rows.append(
                {
                    "trade_date": row["trade_date"],
                    "instrument": instrument,
                    "sector": sector,
                    "continuous_close": continuous_close,
                    "continuous_return": continuous_return,
                    "roll_adjustment": cumulative_adjustment,
                    "source_contract": row["active_contract"],
                }
            )
            if not _is_missing(continuous_close):
                previous_continuous = continuous_close
            previous_contract = row["active_contract"]
    return pd.DataFrame(rows, columns=RESEARCH_PANEL_COLUMNS)


def _build_roll_calendar(tradable_panel: pd.DataFrame) -> pd.DataFrame:
    if tradable_panel.empty:
        return pd.DataFrame(columns=["trade_date", "instrument", "active_contract", "next_contract", "roll_flag"])
    return tradable_panel.loc[:, ["trade_date", "instrument", "active_contract", "next_contract", "roll_flag"]]


def _build_quality_report(
    daily: pd.DataFrame,
    tradable_panel: pd.DataFrame,
    contract_master: pd.DataFrame,
    product_master: pd.DataFrame,
    selection: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    product_rows = product_master.loc[:, ["product_code", "sector", "exchange"]].drop_duplicates()
    master_status = (
        contract_master.groupby("product_code")["source_status"]
        .apply(lambda series: ",".join(sorted(set(series.dropna().astype(str)))))
        .to_dict()
        if not contract_master.empty
        else {}
    )
    for row in product_rows.to_dict("records"):
        instrument = str(row["product_code"]).upper()
        raw = daily[daily["instrument"].eq(instrument)] if not daily.empty else pd.DataFrame()
        panel = tradable_panel[tradable_panel["instrument"].eq(instrument)] if not tradable_panel.empty else pd.DataFrame()
        select = selection[selection["instrument"].eq(instrument)] if not selection.empty else pd.DataFrame()
        first_day_same_day = 0
        if not select.empty and "selection_source_date" in select.columns:
            first_day_same_day = int((select["trade_date"] == select["selection_source_date"]).sum())
        missing_price_rows = int(panel["close"].isna().sum()) if not panel.empty and "close" in panel.columns else 0
        notes = []
        if raw.empty:
            notes.append("missing_raw_daily_data")
        if missing_price_rows:
            notes.append("selected_active_contract_has_missing_price")
        if "generated_pending_dce_contract_info" in master_status.get(instrument, ""):
            notes.append("contract_master_generated_pending_official_validation")
        rows.append(
            {
                "instrument": instrument,
                "sector": row["sector"],
                "exchange": row["exchange"],
                "raw_rows": len(raw),
                "selected_rows": len(panel),
                "trade_dates": raw["trade_date"].nunique() if not raw.empty else 0,
                "unique_active_contracts": panel["active_contract"].nunique() if not panel.empty else 0,
                "roll_count": int(panel["roll_flag"].sum()) if not panel.empty and "roll_flag" in panel.columns else 0,
                "missing_active_price_rows": missing_price_rows,
                "first_day_uses_same_day_selection": first_day_same_day,
                "contract_master_status": master_status.get(instrument, ""),
                "notes": ";".join(notes),
            }
        )
    return pd.DataFrame(rows, columns=DATA_QUALITY_COLUMNS)


def build_stage1_dataset(configs: dict[str, dict[str, Any]], *, project_root: Path) -> Stage1Build:
    stage1_cfg = configs.get("data_sources", {}).get("stage1", {})
    start_date = str(os.environ.get("CTA_STAGE1_START_DATE") or stage1_cfg.get("start_date") or "2016-01-01")
    end_date = str(os.environ.get("CTA_STAGE1_END_DATE") or stage1_cfg.get("end_date") or _today_iso())
    raw_root = project_root / configs.get("project", {}).get("paths", {}).get("raw_data_dir", "data_raw")
    raw_dir = raw_root / str(stage1_cfg.get("raw_subdir", "stage1")) / f"{_compact_date(start_date)}_{_compact_date(end_date)}"

    product_master = _load_stage0_table(project_root, "product_master")
    contract_master = _load_stage0_table(project_root, "contract_master")
    margin_history = _load_stage0_table(project_root, "margin_rule_history")
    risk_history = _load_stage0_table(project_root, "risk_rule_history")

    source_frames, source_audit, raw_files, notes = _fetch_daily_sources(
        configs.get("data_sources", {}), raw_dir=raw_dir, start_date=start_date, end_date=end_date
    )
    daily = _normalize_daily_frames(source_frames, product_master)
    daily = _enrich_limits_and_margin(daily, product_master, margin_history, risk_history)
    fallback_days = int(configs.get("roll_rules", {}).get("roll_policy", {}).get("fallback_days_before_last_trade", 5))
    selection = _build_selection_table(daily, contract_master, fallback_days_before_last_trade=fallback_days)
    tradable_panel = _build_tradable_panel(selection, daily, product_master)
    research_panel = _build_research_panel(tradable_panel)
    roll_calendar = _build_roll_calendar(tradable_panel)
    quality_report = _build_quality_report(daily, tradable_panel, contract_master, product_master, selection)

    if tradable_panel.empty:
        notes.append("Stage1 tradable panel is empty; check AkShare availability and Stage0 product universe.")
    if not source_audit.empty and (source_audit["market"] == "DCE").any():
        dce_status = source_audit.loc[source_audit["market"] == "DCE", "status"].iloc[0]
        if dce_status != "ok":
            notes.append("DCE daily data is missing from AkShare get_futures_daily in this run; DCE instruments are flagged in data_quality_report.csv.")

    tables = {
        "tradable_contract_panel": tradable_panel,
        "research_continuous_panel": research_panel,
        "roll_execution_calendar": roll_calendar,
        "data_quality_report": quality_report,
        "daily_source_audit": source_audit,
    }
    return Stage1Build(tables=tables, raw_files=raw_files, notes=notes)
