"""Stage0 futures metadata, rule, calendar, and roll-audit builders."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import importlib
from pathlib import Path
import re
from typing import Any

import pandas as pd

from cta_regime.artifacts import empty_frame
from cta_regime.schemas import (
    CONCRETE_CONTRACT_MASTER_COLUMNS,
    CONTRACT_MASTER_COLUMNS,
    DATA_SOURCE_REGISTRY_COLUMNS,
    FEE_RULE_HISTORY_COLUMNS,
    MARGIN_RULE_HISTORY_COLUMNS,
    PRODUCT_MASTER_COLUMNS,
    RAW_SOURCE_AUDIT_COLUMNS,
    RESEARCH_PANEL_COLUMNS,
    RISK_RULE_HISTORY_COLUMNS,
    ROLL_AUDIT_COLUMNS,
    TRADABLE_PANEL_COLUMNS,
    TRADING_CALENDAR_COLUMNS,
    TRADING_SESSION_COLUMNS,
    UNIVERSE_FREEZE_COLUMNS,
)


EXCHANGES = ("CFFEX", "SHFE", "INE", "DCE", "CZCE")

EXCHANGE_NAME_TO_CODE = {
    "中国金融期货交易所": "CFFEX",
    "中金所": "CFFEX",
    "CFFEX": "CFFEX",
    "上海期货交易所": "SHFE",
    "上期所": "SHFE",
    "SHFE": "SHFE",
    "上海国际能源交易中心": "INE",
    "上海国际能源中心": "INE",
    "能源中心": "INE",
    "INE": "INE",
    "大连商品交易所": "DCE",
    "大商所": "DCE",
    "DCE": "DCE",
    "郑州商品交易所": "CZCE",
    "郑商所": "CZCE",
    "CZCE": "CZCE",
}

OFFICIAL_URL_BY_EXCHANGE = {
    "CFFEX": "https://www.cffex.com.cn/en_new/Products/index.html",
    "SHFE": "https://www.shfe.com.cn/eng/Market/Futures/",
    "INE": "https://www.ine.com.cn/eng/market/futures/",
    "DCE": "http://www.dce.com.cn/DCE/Products/index.html",
    "CZCE": "https://english.czce.com.cn/en/Products/Futures/index.htm",
}


SESSION_PROFILES = {
    "CFFEX_INDEX": {
        "auction_session": "09:25-09:30",
        "day_session": "09:30-11:30;13:00-15:00",
        "night_session": "",
        "night_session_belongs_to": "",
    },
    "CFFEX_TREASURY": {
        "auction_session": "09:25-09:30",
        "day_session": "09:30-11:30;13:00-15:15",
        "night_session": "",
        "night_session_belongs_to": "",
    },
    "COMMODITY_2300": {
        "auction_session": "08:55-09:00;20:55-21:00",
        "day_session": "09:00-10:15;10:30-11:30;13:30-15:00",
        "night_session": "21:00-23:00",
        "night_session_belongs_to": "next_trade_date",
    },
    "COMMODITY_0100": {
        "auction_session": "08:55-09:00;20:55-21:00",
        "day_session": "09:00-10:15;10:30-11:30;13:30-15:00",
        "night_session": "21:00-01:00",
        "night_session_belongs_to": "next_trade_date",
    },
    "COMMODITY_0230": {
        "auction_session": "08:55-09:00;20:55-21:00",
        "day_session": "09:00-10:15;10:30-11:30;13:30-15:00",
        "night_session": "21:00-02:30",
        "night_session_belongs_to": "next_trade_date",
    },
}


def _spec(
    code: str,
    name: str,
    sector: str,
    exchange: str,
    listed_date: str | None,
    trading_unit: float,
    unit: str,
    multiplier: float,
    tick_size: float,
    quote_unit: str,
    delivery_months: str,
    last_trading_day_rule: str,
    delivery_method: str,
    default_price_limit_rate: float | None,
    minimum_margin_rate: float | None,
    session_profile: str,
    official_url: str | None = None,
) -> dict[str, object]:
    session = SESSION_PROFILES[session_profile]
    return {
        "product_code": code,
        "product_name": name,
        "sector": sector,
        "exchange": exchange,
        "listed_date": listed_date,
        "trading_unit": trading_unit,
        "unit": unit,
        "multiplier": multiplier,
        "tick_size": tick_size,
        "tick_value": multiplier * tick_size if multiplier is not None and tick_size is not None else pd.NA,
        "quote_unit": quote_unit,
        "delivery_months": delivery_months,
        "last_trading_day_rule": last_trading_day_rule,
        "last_delivery_day_rule": "",
        "delivery_method": delivery_method,
        "default_price_limit_rate": default_price_limit_rate,
        "minimum_margin_rate": minimum_margin_rate,
        "auction_session": session["auction_session"],
        "day_session": session["day_session"],
        "night_session": session["night_session"],
        "official_reference_url": official_url or OFFICIAL_URL_BY_EXCHANGE[exchange],
        "source_priority": "official_static_seed_then_akshare",
        "source_status": "official_static_seed",
    }


PRODUCT_STATIC_SPECS = {
    row["product_code"]: row
    for row in [
        _spec("IF", "CSI 300 stock index futures", "financial_index", "CFFEX", "2010-04-16", 300, "index point", 300, 0.2, "CNY/index point", "current, next, next two quarters", "third Friday of contract month", "cash", 0.10, 0.08, "CFFEX_INDEX"),
        _spec("IH", "SSE 50 stock index futures", "financial_index", "CFFEX", "2015-04-16", 300, "index point", 300, 0.2, "CNY/index point", "current, next, next two quarters", "third Friday of contract month", "cash", 0.10, 0.08, "CFFEX_INDEX"),
        _spec("IC", "CSI 500 stock index futures", "financial_index", "CFFEX", "2015-04-16", 200, "index point", 200, 0.2, "CNY/index point", "current, next, next two quarters", "third Friday of contract month", "cash", 0.10, 0.08, "CFFEX_INDEX"),
        _spec("IM", "CSI 1000 stock index futures", "financial_index", "CFFEX", "2022-07-22", 200, "index point", 200, 0.2, "CNY/index point", "current, next, next two quarters", "third Friday of contract month", "cash", 0.10, 0.08, "CFFEX_INDEX"),
        _spec("TS", "2-year China government bond futures", "treasury", "CFFEX", "2018-08-17", 2_000_000, "CNY face value", 20_000, 0.002, "CNY 100 net price", "quarterly cycle", "second Friday of contract month", "physical", 0.005, 0.005, "CFFEX_TREASURY"),
        _spec("TF", "5-year China government bond futures", "treasury", "CFFEX", "2013-09-06", 1_000_000, "CNY face value", 10_000, 0.005, "CNY 100 net price", "quarterly cycle", "second Friday of contract month", "physical", 0.012, 0.012, "CFFEX_TREASURY"),
        _spec("T", "10-year China government bond futures", "treasury", "CFFEX", "2015-03-20", 1_000_000, "CNY face value", 10_000, 0.005, "CNY 100 net price", "quarterly cycle", "second Friday of contract month", "physical", 0.020, 0.020, "CFFEX_TREASURY"),
        _spec("TL", "30-year China government bond futures", "treasury", "CFFEX", "2023-04-21", 1_000_000, "CNY face value", 10_000, 0.010, "CNY 100 net price", "quarterly cycle", "second Friday of contract month", "physical", 0.035, 0.035, "CFFEX_TREASURY"),
        _spec("RB", "steel rebar futures", "black", "SHFE", "2009-03-27", 10, "ton", 10, 1, "CNY/ton", "1-12", "15th day of contract month", "physical", 0.05, 0.07, "COMMODITY_2300"),
        _spec("HC", "hot rolled coil futures", "black", "SHFE", "2014-03-21", 10, "ton", 10, 1, "CNY/ton", "1-12", "15th day of contract month", "physical", 0.05, 0.07, "COMMODITY_2300"),
        _spec("I", "iron ore futures", "black", "DCE", "2013-10-18", 100, "ton", 100, 0.5, "CNY/ton", "1-12", "10th trading day of contract month", "physical", 0.04, 0.05, "COMMODITY_2300"),
        _spec("JM", "coking coal futures", "black", "DCE", "2013-03-22", 60, "ton", 60, 0.5, "CNY/ton", "1-12", "10th trading day of contract month", "physical", 0.04, 0.05, "COMMODITY_2300"),
        _spec("J", "coke futures", "black", "DCE", "2011-04-15", 100, "ton", 100, 0.5, "CNY/ton", "1-12", "10th trading day of contract month", "physical", 0.04, 0.05, "COMMODITY_2300"),
        _spec("CU", "copper futures", "metals", "SHFE", "1993-03-15", 5, "ton", 5, 10, "CNY/ton", "1-12", "15th day of contract month", "physical", 0.05, 0.07, "COMMODITY_0100"),
        _spec("AL", "aluminum futures", "metals", "SHFE", "1993-03-15", 5, "ton", 5, 5, "CNY/ton", "1-12", "15th day of contract month", "physical", 0.05, 0.07, "COMMODITY_0100"),
        _spec("ZN", "zinc futures", "metals", "SHFE", "2007-03-26", 5, "ton", 5, 5, "CNY/ton", "1-12", "15th day of contract month", "physical", 0.05, 0.07, "COMMODITY_0100"),
        _spec("AU", "gold futures", "metals", "SHFE", "2008-01-09", 1000, "gram", 1000, 0.02, "CNY/gram", "1-12", "15th day of contract month", "physical", 0.06, 0.08, "COMMODITY_0230"),
        _spec("AG", "silver futures", "metals", "SHFE", "2012-05-10", 15, "kg", 15, 1, "CNY/kg", "1-12", "15th day of contract month", "physical", 0.06, 0.08, "COMMODITY_0230"),
        _spec("SC", "crude oil futures", "energy_chem", "INE", "2018-03-26", 1000, "barrel", 1000, 0.1, "CNY/barrel", "1-12", "last trading day before delivery month per INE rule", "physical", 0.05, 0.07, "COMMODITY_0230"),
        _spec("FU", "fuel oil futures", "energy_chem", "SHFE", "2004-08-25", 10, "ton", 10, 1, "CNY/ton", "1-12", "last trading day before delivery month per SHFE rule", "physical", 0.05, 0.08, "COMMODITY_2300"),
        _spec("BU", "bitumen futures", "energy_chem", "SHFE", "2013-10-09", 10, "ton", 10, 1, "CNY/ton", "1-12", "last trading day before delivery month per SHFE rule", "physical", 0.05, 0.08, "COMMODITY_2300"),
        _spec("TA", "PTA futures", "energy_chem", "CZCE", "2006-12-18", 5, "ton", 5, 2, "CNY/ton", "1-12", "10th trading day of contract month", "physical", 0.04, 0.05, "COMMODITY_2300"),
        _spec("MA", "methanol futures", "energy_chem", "CZCE", "2011-10-28", 10, "ton", 10, 1, "CNY/ton", "1-12", "10th trading day of contract month", "physical", 0.04, 0.05, "COMMODITY_2300"),
        _spec("M", "soybean meal futures", "agriculture", "DCE", "2000-07-17", 10, "ton", 10, 1, "CNY/ton", "1,3,5,7,8,9,11,12", "10th trading day of contract month", "physical", 0.04, 0.05, "COMMODITY_2300"),
        _spec("Y", "soybean oil futures", "agriculture", "DCE", "2006-01-09", 10, "ton", 10, 2, "CNY/ton", "1,3,5,7,8,9,11,12", "10th trading day of contract month", "physical", 0.04, 0.05, "COMMODITY_2300"),
        _spec("P", "palm olein futures", "agriculture", "DCE", "2007-10-29", 10, "ton", 10, 2, "CNY/ton", "1-12", "10th trading day of contract month", "physical", 0.04, 0.05, "COMMODITY_2300"),
        _spec("C", "corn futures", "agriculture", "DCE", "2004-09-22", 10, "ton", 10, 1, "CNY/ton", "1,3,5,7,9,11", "10th trading day of contract month", "physical", 0.04, 0.05, "COMMODITY_2300"),
        _spec("SR", "white sugar futures", "agriculture", "CZCE", "2006-01-06", 10, "ton", 10, 1, "CNY/ton", "1,3,5,7,9,11", "10th trading day of contract month", "physical", 0.04, 0.05, "COMMODITY_2300"),
        _spec("CF", "cotton futures", "agriculture", "CZCE", "2004-06-01", 5, "ton", 5, 5, "CNY/ton", "1,3,5,7,9,11", "10th trading day of contract month", "physical", 0.04, 0.05, "COMMODITY_2300"),
    ]
}


@dataclass(frozen=True)
class Stage0Build:
    tables: dict[str, pd.DataFrame]
    raw_files: dict[str, Path]
    notes: list[str]


def empty_tradable_panel() -> pd.DataFrame:
    return empty_frame(TRADABLE_PANEL_COLUMNS)


def empty_research_panel() -> pd.DataFrame:
    return empty_frame(RESEARCH_PANEL_COLUMNS)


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


def _pick(row: pd.Series, names: tuple[str, ...] | list[str], default: object = pd.NA) -> object:
    for name in names:
        if name in row.index and not _is_missing(row[name]):
            return row[name]
    return default


def _to_text(value: object) -> str | object:
    if _is_missing(value):
        return pd.NA
    return str(value).strip()


def _to_date_text(value: object) -> str | object:
    if _is_missing(value):
        return pd.NA
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return pd.NA
    return parsed.date().isoformat()


def _to_float(value: object) -> float | object:
    if _is_missing(value):
        return pd.NA
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).replace(",", "").strip()
    if not text or text in {"-", "--", "nan", "None"}:
        return pd.NA
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    return float(match.group(0)) if match else pd.NA


def _to_rate(value: object) -> float | object:
    raw = _to_float(value)
    if _is_missing(raw):
        return pd.NA
    text = str(value)
    number = float(raw)
    if "%" in text or number > 1.0:
        return number / 100.0
    return number


def _normalize_exchange(value: object) -> str | object:
    if _is_missing(value):
        return pd.NA
    text = str(value).strip()
    return EXCHANGE_NAME_TO_CODE.get(text, text.upper())


def _product_from_contract(contract: object) -> str | object:
    if _is_missing(contract):
        return pd.NA
    match = re.match(r"([A-Za-z]+)", str(contract).strip())
    return match.group(1).upper() if match else pd.NA


def _delivery_month_from_contract(contract: object) -> str | object:
    if _is_missing(contract):
        return pd.NA
    match = re.search(r"(\d{3,4})$", str(contract).strip())
    if not match:
        return pd.NA
    code = match.group(1)
    if len(code) == 4:
        return f"20{code[:2]}-{code[2:]}"
    return code


def _allowed_delivery_months(delivery_months: object) -> set[int]:
    text = "" if _is_missing(delivery_months) else str(delivery_months)
    if "1-12" in text:
        return set(range(1, 13))
    months: set[int] = set()
    for token in re.findall(r"\d+", text):
        value = int(token)
        if 1 <= value <= 12:
            months.add(value)
    return months or set(range(1, 13))


def _source_calendar_dates(
    source_frames: dict[str, pd.DataFrame],
    *,
    start: str,
    end: str,
) -> list[pd.Timestamp]:
    for key, frame in source_frames.items():
        if "tool_trade_date_hist_sina" not in key or frame.empty:
            continue
        date_column = "trade_date" if "trade_date" in frame.columns else frame.columns[0]
        dates = pd.to_datetime(frame[date_column], errors="coerce").dropna().sort_values()
        filtered = [pd.Timestamp(item) for item in dates if start <= pd.Timestamp(item).date().isoformat() <= end]
        if filtered:
            date_set = {item.normalize() for item in filtered}
            if filtered[0].date().isoformat() > start:
                date_set.update(pd.bdate_range(start, filtered[0].date().isoformat()))
            if filtered[-1].date().isoformat() < end:
                date_set.update(pd.bdate_range((filtered[-1] + pd.tseries.offsets.BDay(1)).date().isoformat(), end))
            return sorted(pd.Timestamp(item) for item in date_set)
    return [pd.Timestamp(item) for item in pd.bdate_range(start, end)]


def _nth_trading_day_of_month(dates: list[pd.Timestamp], *, year: int, month: int, nth: int) -> str | object:
    month_dates = [item for item in dates if item.year == year and item.month == month]
    if len(month_dates) < nth:
        return pd.NA
    return month_dates[nth - 1].date().isoformat()


def _generate_dce_contract_rows(
    product_row: dict[str, object],
    *,
    source_frames: dict[str, pd.DataFrame],
    as_of_date: str,
    horizon_months: int = 18,
) -> list[dict[str, object]]:
    allowed_months = _allowed_delivery_months(product_row.get("delivery_months"))
    as_of = pd.Timestamp(as_of_date)
    calendar_end = (as_of + pd.DateOffset(months=horizon_months + 2)).date().isoformat()
    calendar_dates = _source_calendar_dates(source_frames, start=as_of.replace(day=1).date().isoformat(), end=calendar_end)
    rows: list[dict[str, object]] = []
    for offset in range(horizon_months + 1):
        month_start = as_of.replace(day=1) + pd.DateOffset(months=offset)
        month = int(month_start.month)
        if month not in allowed_months:
            continue
        year = int(month_start.year)
        last_trade_date = _nth_trading_day_of_month(calendar_dates, year=year, month=month, nth=10)
        if not _is_missing(last_trade_date) and str(last_trade_date) < as_of_date:
            continue
        contract = f"{str(product_row['product_code']).upper()}{str(year)[-2:]}{month:02d}"
        rows.append(
            {
                "product_code": product_row["product_code"],
                "sector": product_row["sector"],
                "exchange": product_row["exchange"],
                "contract": contract,
                "contract_symbol": pd.NA,
                "delivery_month": f"{year}-{month:02d}",
                "listed_date": pd.NA,
                "last_trade_date": last_trade_date,
                "start_delivery_date": pd.NA,
                "last_delivery_date": pd.NA,
                "multiplier": product_row["multiplier"],
                "tick_size": product_row["tick_size"],
                "tick_value": product_row["tick_value"],
                "trading_hours": product_row["day_session"],
                "fee_rule_id": pd.NA,
                "margin_rule_id": pd.NA,
                "risk_rule_id": pd.NA,
                "raw_source": "official_static_rule_calendar_generated",
                "as_of_date": as_of_date,
                "source_status": "generated_pending_dce_contract_info",
            }
        )
    return rows


def _universe_products(universe_config: dict[str, Any]) -> list[dict[str, object]]:
    exchange_overrides = universe_config.get("instrument_exchange", {})
    rows: list[dict[str, object]] = []
    for sector, spec in universe_config.get("sectors", {}).items():
        for code in spec.get("instruments", []):
            product_code = str(code).upper()
            static = PRODUCT_STATIC_SPECS.get(product_code, {})
            exchange = exchange_overrides.get(product_code, static.get("exchange", spec.get("exchange")))
            rows.append({"product_code": product_code, "sector": sector, "exchange": exchange})
    return rows


def _write_raw(frame: pd.DataFrame, raw_dir: Path, source_name: str) -> Path:
    path = raw_dir / f"{_safe_name(source_name)}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def _call_akshare(ak: object, function_name: str, kwargs: dict[str, object]) -> pd.DataFrame:
    func = getattr(ak, function_name)
    try:
        result = func(**kwargs)
    except TypeError:
        if "date" in kwargs and len(kwargs) == 1:
            result = func()
        elif "market" in kwargs:
            result = func(**{k: v for k, v in kwargs.items() if k != "market"})
        else:
            result = func()
    if not isinstance(result, pd.DataFrame):
        return pd.DataFrame(result)
    return result


def _fetch_akshare_sources(
    data_source_config: dict[str, Any],
    *,
    raw_dir: Path,
    as_of_date: str,
) -> tuple[dict[str, pd.DataFrame], list[dict[str, object]], dict[str, Path], list[str]]:
    frames: dict[str, pd.DataFrame] = {}
    audit: list[dict[str, object]] = []
    raw_files: dict[str, Path] = {}
    notes: list[str] = []
    primary = data_source_config.get("stage0", {}).get("primary", {})
    if not primary.get("enabled", True):
        notes.append("AkShare source disabled by configs/data_sources.yml.")
        return frames, audit, raw_files, notes

    date_arg = _compact_date(as_of_date)
    calls: list[tuple[str, str, str, dict[str, object]]] = []
    unsupported_rows: list[dict[str, object]] = []
    for exchange, function_name in primary.get("contract_info", {}).items():
        calls.append((f"akshare.{function_name}", exchange, function_name, {"date": date_arg}))
    if primary.get("settlement_parameters", {}).get("enabled", True):
        function_name = str(primary["settlement_parameters"].get("function", "futures_settle"))
        for exchange in primary["settlement_parameters"].get("markets", []):
            calls.append((f"akshare.{function_name}", exchange, function_name, {"date": date_arg, "market": exchange}))
        for exchange in primary["settlement_parameters"].get("unsupported_markets", []):
            unsupported_rows.append(
                {
                    "source_name": f"akshare.{function_name}",
                    "exchange": exchange,
                    "as_of_date": as_of_date,
                    "status": "unsupported_by_akshare",
                    "rows": 0,
                    "raw_path": "",
                    "error": "AkShare futures_settle documentation does not support this market.",
                }
            )
    if primary.get("rule_snapshot", {}).get("enabled", True):
        function_name = str(primary["rule_snapshot"].get("function", "futures_rule"))
        calls.append((f"akshare.{function_name}", "ALL", function_name, {"date": date_arg}))
    if primary.get("commission_snapshot", {}).get("enabled", True):
        function_name = str(primary["commission_snapshot"].get("function", "futures_comm_js"))
        calls.append((f"akshare.{function_name}", "ALL", function_name, {"date": date_arg}))
    if primary.get("trading_calendar", {}).get("enabled", True):
        function_name = str(primary["trading_calendar"].get("function", "tool_trade_date_hist_sina"))
        calls.append((f"akshare.{function_name}", "ALL", function_name, {}))

    if importlib.util.find_spec("akshare") is None:
        notes.append("AkShare is not installed; Stage0 wrote official static seed and missing-data audit rows.")
        for source_name, exchange, _, _ in calls:
            audit.append(
                {
                    "source_name": source_name,
                    "exchange": exchange,
                    "as_of_date": as_of_date,
                    "status": "missing_dependency",
                    "rows": 0,
                    "raw_path": "",
                    "error": "ModuleNotFoundError: akshare",
                }
            )
        audit.extend(unsupported_rows)
        return frames, audit, raw_files, notes

    ak = importlib.import_module("akshare")
    write_raw = bool(primary.get("write_raw_snapshots", True))
    audit.extend(unsupported_rows)

    for source_name, exchange, function_name, kwargs in calls:
        key = f"{source_name}.{exchange}"
        try:
            frame = _call_akshare(ak, function_name, kwargs)
            frames[key] = frame
            raw_path = _write_raw(frame, raw_dir, key) if write_raw else Path("")
            if write_raw:
                raw_files[key] = raw_path
            audit.append(
                {
                    "source_name": source_name,
                    "exchange": exchange,
                    "as_of_date": as_of_date,
                    "status": "ok" if not frame.empty else "empty",
                    "rows": len(frame),
                    "raw_path": str(raw_path) if write_raw else "",
                    "error": "",
                }
            )
        except Exception as exc:  # external interfaces are intentionally soft-fail in Stage0
            audit.append(
                {
                    "source_name": source_name,
                    "exchange": exchange,
                    "as_of_date": as_of_date,
                    "status": "error",
                    "rows": 0,
                    "raw_path": "",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    return frames, audit, raw_files, notes


def build_product_master(universe_config: dict[str, Any], source_frames: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    available_exchanges: set[str] = set()
    for key, frame in (source_frames or {}).items():
        if "futures_contract_info" in key and not frame.empty:
            available_exchanges.add(key.rsplit(".", 1)[-1])

    for product in _universe_products(universe_config):
        code = str(product["product_code"]).upper()
        row = dict(PRODUCT_STATIC_SPECS.get(code, {}))
        if not row:
            row = {
                "product_code": code,
                "product_name": "",
                "sector": product["sector"],
                "exchange": product["exchange"],
                "official_reference_url": OFFICIAL_URL_BY_EXCHANGE.get(str(product["exchange"]), ""),
                "source_priority": "manual_review_required",
                "source_status": "missing_static_spec",
            }
        row["sector"] = product["sector"]
        row["exchange"] = product["exchange"]
        if row["exchange"] in available_exchanges:
            row["source_status"] = "official_static_seed_akshare_contract_info_seen"
        rows.append(row)
    return pd.DataFrame(rows).reindex(columns=PRODUCT_MASTER_COLUMNS)


def build_universe_freeze(universe_config: dict[str, Any], product_master: pd.DataFrame) -> pd.DataFrame:
    selection = universe_config.get("selection_rules", {})
    rows = []
    for row in product_master.to_dict("records"):
        rows.append(
            {
                "product_code": row["product_code"],
                "sector": row["sector"],
                "exchange": row["exchange"],
                "included": True,
                "selection_reason": "first_pass_liquid_china_futures_universe_pre_backtest",
                "min_listed_years_required": selection.get("min_listed_years"),
                "require_margin_and_fee_metadata": selection.get("require_margin_and_fee_metadata"),
                "do_not_select_by_backtest_performance": selection.get("do_not_select_by_backtest_performance"),
                "source_status": row.get("source_status", "unknown"),
            }
        )
    return pd.DataFrame(rows, columns=UNIVERSE_FREEZE_COLUMNS)


def _normalize_contract_frame(
    frame: pd.DataFrame,
    *,
    source_name: str,
    exchange: str,
    product_master: pd.DataFrame,
    as_of_date: str,
) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=CONCRETE_CONTRACT_MASTER_COLUMNS)
    static_by_code = PRODUCT_STATIC_SPECS
    universe_codes = set(product_master["product_code"].astype(str))
    product_meta = product_master.set_index("product_code").to_dict("index")
    rows: list[dict[str, object]] = []
    for _, source_row in frame.iterrows():
        contract = _pick(
            source_row,
            (
                "合约代码",
                "合约",
                "品种合约",
                "contract",
                "symbol",
                "instrument",
                "instrument_id",
            ),
        )
        product_code = _pick(source_row, ("产品代码", "品种代码", "品种", "underlying_symbol", "variety"), pd.NA)
        if _is_missing(product_code):
            product_code = _product_from_contract(contract)
        product_code = str(product_code).upper() if not _is_missing(product_code) else pd.NA
        if _is_missing(product_code) or product_code not in universe_codes:
            continue
        expected_exchange = str(product_meta[str(product_code)]["exchange"])
        if exchange != expected_exchange:
            continue
        static = static_by_code.get(str(product_code), {})
        multiplier = _to_float(
            _pick(
                source_row,
                ("合约乘数", "交易单位", "contract_multiplier", "multiplier"),
                static.get("multiplier", pd.NA),
            )
        )
        tick_size = _to_float(
            _pick(
                source_row,
                ("最小变动价位", "最小变动单位", "tick_size", "tick"),
                static.get("tick_size", pd.NA),
            )
        )
        rows.append(
            {
                "product_code": product_code,
                "sector": static.get("sector"),
                "exchange": exchange,
                "contract": str(contract).upper() if not _is_missing(contract) else pd.NA,
                "contract_symbol": _pick(source_row, ("合约名称", "symbol", "品种名称", "产品名称"), pd.NA),
                "delivery_month": _pick(source_row, ("交割月份", "合约月份", "delivery_month"), _delivery_month_from_contract(contract)),
                "listed_date": _to_date_text(_pick(source_row, ("上市日", "开始交易日", "第一交易日", "listed_date", "list_date"))),
                "last_trade_date": _to_date_text(
                    _pick(
                        source_row,
                        (
                            "最后交易日",
                            "最后交易日待国家公布2025年节假日安排后进行调整",
                            "到期日",
                            "last_trade_date",
                            "maturity_date",
                        ),
                    )
                ),
                "start_delivery_date": _to_date_text(_pick(source_row, ("开始交割日", "start_delivery_date"))),
                "last_delivery_date": _to_date_text(_pick(source_row, ("最后交割日", "end_delivery_date", "last_delivery_date"))),
                "multiplier": multiplier,
                "tick_size": tick_size,
                "tick_value": multiplier * tick_size if not _is_missing(multiplier) and not _is_missing(tick_size) else pd.NA,
                "trading_hours": _pick(source_row, ("交易时间", "交易时间节假日除外", "trading_hours"), static.get("day_session", pd.NA)),
                "fee_rule_id": pd.NA,
                "margin_rule_id": pd.NA,
                "risk_rule_id": pd.NA,
                "raw_source": source_name,
                "as_of_date": as_of_date,
                "source_status": "akshare_contract_info",
            }
        )
    return pd.DataFrame(rows).reindex(columns=CONCRETE_CONTRACT_MASTER_COLUMNS)


def build_concrete_contract_master(
    product_master: pd.DataFrame,
    source_frames: dict[str, pd.DataFrame],
    *,
    as_of_date: str,
) -> pd.DataFrame:
    parts = []
    for key, frame in source_frames.items():
        if "futures_contract_info" not in key:
            continue
        exchange = key.rsplit(".", 1)[-1]
        parts.append(
            _normalize_contract_frame(
                frame,
                source_name=key,
                exchange=exchange,
                product_master=product_master,
                as_of_date=as_of_date,
            )
        )
    contract_master = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=CONCRETE_CONTRACT_MASTER_COLUMNS)
    seen_products = set(contract_master["product_code"].dropna().astype(str)) if not contract_master.empty else set()
    placeholder_rows = []
    for row in product_master.to_dict("records"):
        code = str(row["product_code"])
        if code in seen_products:
            continue
        if row["exchange"] == "DCE":
            placeholder_rows.extend(_generate_dce_contract_rows(row, source_frames=source_frames, as_of_date=as_of_date))
        else:
            placeholder_rows.append(
                {
                    "product_code": code,
                    "sector": row["sector"],
                    "exchange": row["exchange"],
                    "contract": pd.NA,
                    "contract_symbol": pd.NA,
                    "delivery_month": pd.NA,
                    "listed_date": row["listed_date"],
                    "last_trade_date": pd.NA,
                    "start_delivery_date": pd.NA,
                    "last_delivery_date": pd.NA,
                    "multiplier": row["multiplier"],
                    "tick_size": row["tick_size"],
                    "tick_value": row["tick_value"],
                    "trading_hours": row["day_session"],
                    "fee_rule_id": pd.NA,
                    "margin_rule_id": pd.NA,
                    "risk_rule_id": pd.NA,
                    "raw_source": "official_static_seed",
                    "as_of_date": as_of_date,
                    "source_status": "missing_contract_info",
                }
            )
    if placeholder_rows:
        placeholder_frame = pd.DataFrame(placeholder_rows)
        if contract_master.empty:
            contract_master = placeholder_frame
        else:
            contract_master = pd.concat([contract_master, placeholder_frame], ignore_index=True)
    return contract_master.reindex(columns=CONCRETE_CONTRACT_MASTER_COLUMNS).sort_values(
        ["exchange", "product_code", "contract"], na_position="last"
    )


def build_clean_contract_master(contract_master: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "instrument": contract_master.get("product_code", pd.Series(dtype=object)),
            "sector": contract_master.get("sector", pd.Series(dtype=object)),
            "exchange": contract_master.get("exchange", pd.Series(dtype=object)),
            "contract": contract_master.get("contract", pd.Series(dtype=object)),
            "multiplier": contract_master.get("multiplier", pd.Series(dtype=object)),
            "tick_size": contract_master.get("tick_size", pd.Series(dtype=object)),
            "tick_value": contract_master.get("tick_value", pd.Series(dtype=object)),
            "listed_date": contract_master.get("listed_date", pd.Series(dtype=object)),
            "last_trade_date": contract_master.get("last_trade_date", pd.Series(dtype=object)),
            "delivery_month": contract_master.get("delivery_month", pd.Series(dtype=object)),
            "trading_hours": contract_master.get("trading_hours", pd.Series(dtype=object)),
            "fee_rule_id": contract_master.get("fee_rule_id", pd.Series(dtype=object)),
            "margin_rule_id": contract_master.get("margin_rule_id", pd.Series(dtype=object)),
            "status": contract_master.get("source_status", pd.Series(dtype=object)),
        }
    )
    return out.reindex(columns=CONTRACT_MASTER_COLUMNS)


def build_contract_master(universe_config: dict[str, Any]) -> pd.DataFrame:
    product_master = build_product_master(universe_config)
    return build_clean_contract_master(
        build_concrete_contract_master(product_master, {}, as_of_date=_today_iso())
    )


def _build_rows_from_futures_rule(
    frame: pd.DataFrame,
    product_codes: set[str],
    *,
    as_of_date: str,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    margin_rows: list[dict[str, object]] = []
    risk_rows: list[dict[str, object]] = []
    if frame.empty:
        return margin_rows, risk_rows
    for _, row in frame.iterrows():
        product_code = _pick(row, ("代码", "品种代码", "product_code"), pd.NA)
        product_code = str(product_code).upper() if not _is_missing(product_code) else pd.NA
        if _is_missing(product_code) or product_code not in product_codes:
            continue
        exchange = _normalize_exchange(_pick(row, ("交易所", "exchange"), PRODUCT_STATIC_SPECS[product_code]["exchange"]))
        rule_id = f"akshare.futures_rule:{as_of_date}:{exchange}:{product_code}"
        margin_rate = _to_rate(_pick(row, ("交易保证金比例", "保证金比例", "margin_rate"), pd.NA))
        price_limit_rate = _to_rate(_pick(row, ("涨跌停板幅度", "涨跌停幅度", "price_limit_rate"), pd.NA))
        margin_rows.append(
            {
                "rule_id": rule_id,
                "as_of_date": as_of_date,
                "effective_date": as_of_date,
                "exchange": exchange,
                "product_code": product_code,
                "contract": pd.NA,
                "long_margin_rate": margin_rate,
                "short_margin_rate": margin_rate,
                "spec_long_margin_rate": pd.NA,
                "spec_short_margin_rate": pd.NA,
                "hedge_long_margin_rate": pd.NA,
                "hedge_short_margin_rate": pd.NA,
                "margin_per_lot": pd.NA,
                "raw_long_margin": _pick(row, ("交易保证金比例", "保证金比例"), pd.NA),
                "raw_short_margin": _pick(row, ("交易保证金比例", "保证金比例"), pd.NA),
                "raw_source": "akshare.futures_rule",
                "source_status": "snapshot_not_full_history",
            }
        )
        risk_rows.append(
            {
                "rule_id": rule_id,
                "as_of_date": as_of_date,
                "effective_date": as_of_date,
                "exchange": exchange,
                "product_code": product_code,
                "contract": pd.NA,
                "price_limit_rate": price_limit_rate,
                "upper_limit_price": pd.NA,
                "lower_limit_price": pd.NA,
                "position_limit": pd.NA,
                "trade_limit": pd.NA,
                "max_order_size": _to_float(_pick(row, ("限价单每笔最大下单手数", "最大下单手数"), pd.NA)),
                "single_market_flag": pd.NA,
                "single_market_days": pd.NA,
                "special_adjustment": _pick(row, ("特殊合约参数调整", "调整备注"), pd.NA),
                "raw_source": "akshare.futures_rule",
                "source_status": "snapshot_not_full_history",
            }
        )
    return margin_rows, risk_rows


def _build_rows_from_futures_settle(
    source_frames: dict[str, pd.DataFrame],
    product_codes: set[str],
    *,
    as_of_date: str,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    fee_rows: list[dict[str, object]] = []
    margin_rows: list[dict[str, object]] = []
    risk_rows: list[dict[str, object]] = []
    for key, frame in source_frames.items():
        if "akshare.futures_settle" not in key or frame.empty:
            continue
        exchange = key.rsplit(".", 1)[-1]
        for _, row in frame.iterrows():
            contract = _pick(row, ("合约代码", "contract", "symbol", "instrument"), pd.NA)
            product_code = _pick(row, ("品种", "variety", "产品代码"), _product_from_contract(contract))
            product_code = str(product_code).upper() if not _is_missing(product_code) else pd.NA
            if _is_missing(product_code) or product_code not in product_codes:
                continue
            effective_date = _to_date_text(_pick(row, ("交易日期", "date", "datetime"), as_of_date))
            rule_id = f"akshare.futures_settle:{effective_date}:{exchange}:{contract if not _is_missing(contract) else product_code}"
            fee_rows.append(
                {
                    "rule_id": rule_id,
                    "as_of_date": as_of_date,
                    "effective_date": effective_date,
                    "exchange": exchange,
                    "product_code": product_code,
                    "contract": contract,
                    "commission_type": "mixed_or_unknown",
                    "open_fee_rate": _to_rate(_pick(row, ("交易手续费率", "trade_fee_ratio", "open_fee_rate"), pd.NA)),
                    "open_fee_per_lot": _to_float(_pick(row, ("交易手续费", "trade_fee", "open_fee"), pd.NA)),
                    "close_fee_rate": pd.NA,
                    "close_fee_per_lot": pd.NA,
                    "close_today_fee_rate": _to_rate(_pick(row, ("平今仓手续费率", "close_today_fee_ratio"), pd.NA)),
                    "close_today_fee_per_lot": _to_float(_pick(row, ("平今仓手续费", "close_today_fee"), pd.NA)),
                    "delivery_fee_rate": _to_rate(_pick(row, ("交割手续费率", "delivery_fee_ratio"), pd.NA)),
                    "delivery_fee_per_lot": _to_float(_pick(row, ("交割手续费", "delivery_fee"), pd.NA)),
                    "raw_open_fee": _pick(row, ("交易手续费率", "交易手续费"), pd.NA),
                    "raw_close_fee": pd.NA,
                    "raw_close_today_fee": _pick(row, ("平今仓手续费率", "平今仓手续费"), pd.NA),
                    "raw_source": "akshare.futures_settle",
                    "source_status": "snapshot_not_full_history",
                }
            )
            margin_rows.append(
                {
                    "rule_id": rule_id,
                    "as_of_date": as_of_date,
                    "effective_date": effective_date,
                    "exchange": exchange,
                    "product_code": product_code,
                    "contract": contract,
                    "long_margin_rate": _to_rate(_pick(row, ("买交易保证金率", "long_margin_ratio"), pd.NA)),
                    "short_margin_rate": _to_rate(_pick(row, ("卖交易保证金率", "short_margin_ratio"), pd.NA)),
                    "spec_long_margin_rate": _to_rate(_pick(row, ("投机买交易保证金率", "spec_long_margin_ratio"), pd.NA)),
                    "spec_short_margin_rate": _to_rate(_pick(row, ("投机卖交易保证金率", "spec_short_margin_ratio"), pd.NA)),
                    "hedge_long_margin_rate": _to_rate(_pick(row, ("套保买交易保证金率", "hedge_long_margin_ratio"), pd.NA)),
                    "hedge_short_margin_rate": _to_rate(_pick(row, ("套保卖交易保证金率", "hedge_short_margin_ratio"), pd.NA)),
                    "margin_per_lot": pd.NA,
                    "raw_long_margin": _pick(row, ("买交易保证金率", "long_margin_ratio"), pd.NA),
                    "raw_short_margin": _pick(row, ("卖交易保证金率", "short_margin_ratio"), pd.NA),
                    "raw_source": "akshare.futures_settle",
                    "source_status": "snapshot_not_full_history",
                }
            )
            risk_rows.append(
                {
                    "rule_id": rule_id,
                    "as_of_date": as_of_date,
                    "effective_date": effective_date,
                    "exchange": exchange,
                    "product_code": product_code,
                    "contract": contract,
                    "price_limit_rate": _to_rate(_pick(row, ("涨跌停板幅度", "limit_ratio"), pd.NA)),
                    "upper_limit_price": pd.NA,
                    "lower_limit_price": pd.NA,
                    "position_limit": _to_float(_pick(row, ("持仓限额", "position_limit"), pd.NA)),
                    "trade_limit": _to_float(_pick(row, ("交易限额", "trade_limit"), pd.NA)),
                    "max_order_size": pd.NA,
                    "single_market_flag": pd.NA,
                    "single_market_days": pd.NA,
                    "special_adjustment": pd.NA,
                    "raw_source": "akshare.futures_settle",
                    "source_status": "snapshot_not_full_history",
                }
            )
    return fee_rows, margin_rows, risk_rows


def _build_rows_from_futures_comm_js(
    frame: pd.DataFrame,
    product_codes: set[str],
    *,
    as_of_date: str,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    fee_rows: list[dict[str, object]] = []
    margin_rows: list[dict[str, object]] = []
    risk_rows: list[dict[str, object]] = []
    if frame.empty:
        return fee_rows, margin_rows, risk_rows
    for _, row in frame.iterrows():
        contract = _pick(row, ("合约代码", "合约", "contract"), pd.NA)
        product_code = _product_from_contract(contract)
        if _is_missing(product_code):
            product_code = _pick(row, ("合约品种", "品种代码", "产品代码"), pd.NA)
        product_code = str(product_code).upper() if not _is_missing(product_code) else pd.NA
        if _is_missing(product_code) or product_code not in product_codes:
            continue
        exchange = _normalize_exchange(_pick(row, ("交易所", "exchange"), PRODUCT_STATIC_SPECS[product_code]["exchange"]))
        effective_date = _to_date_text(_pick(row, ("日期", "date", "datetime"), as_of_date))
        rule_id = f"akshare.futures_comm_js:{effective_date}:{exchange}:{contract if not _is_missing(contract) else product_code}"
        fee_rows.append(
            {
                "rule_id": rule_id,
                "as_of_date": as_of_date,
                "effective_date": effective_date,
                "exchange": exchange,
                "product_code": product_code,
                "contract": contract,
                "commission_type": _pick(row, ("手续费收取方式", "commission_type"), "unknown"),
                "open_fee_rate": pd.NA,
                "open_fee_per_lot": _to_float(_pick(row, ("开仓", "开仓手续费"), pd.NA)),
                "close_fee_rate": pd.NA,
                "close_fee_per_lot": _to_float(_pick(row, ("平昨", "平仓"), pd.NA)),
                "close_today_fee_rate": pd.NA,
                "close_today_fee_per_lot": _to_float(_pick(row, ("平今", "平今仓手续费"), pd.NA)),
                "delivery_fee_rate": pd.NA,
                "delivery_fee_per_lot": pd.NA,
                "raw_open_fee": _pick(row, ("开仓", "开仓手续费"), pd.NA),
                "raw_close_fee": _pick(row, ("平昨", "平仓"), pd.NA),
                "raw_close_today_fee": _pick(row, ("平今", "平今仓手续费"), pd.NA),
                "raw_source": "akshare.futures_comm_js",
                "source_status": "snapshot_not_full_history",
            }
        )
        margin_rows.append(
            {
                "rule_id": rule_id,
                "as_of_date": as_of_date,
                "effective_date": effective_date,
                "exchange": exchange,
                "product_code": product_code,
                "contract": contract,
                "long_margin_rate": _to_rate(_pick(row, ("保证金/买开", "买开保证金"), pd.NA)),
                "short_margin_rate": _to_rate(_pick(row, ("保证金/卖开", "卖开保证金"), pd.NA)),
                "spec_long_margin_rate": pd.NA,
                "spec_short_margin_rate": pd.NA,
                "hedge_long_margin_rate": pd.NA,
                "hedge_short_margin_rate": pd.NA,
                "margin_per_lot": _to_float(_pick(row, ("保证金/每手", "每手保证金"), pd.NA)),
                "raw_long_margin": _pick(row, ("保证金/买开", "买开保证金"), pd.NA),
                "raw_short_margin": _pick(row, ("保证金/卖开", "卖开保证金"), pd.NA),
                "raw_source": "akshare.futures_comm_js",
                "source_status": "snapshot_not_full_history",
            }
        )
        risk_rows.append(
            {
                "rule_id": rule_id,
                "as_of_date": as_of_date,
                "effective_date": effective_date,
                "exchange": exchange,
                "product_code": product_code,
                "contract": contract,
                "price_limit_rate": pd.NA,
                "upper_limit_price": _to_float(_pick(row, ("涨停板", "涨停价"), pd.NA)),
                "lower_limit_price": _to_float(_pick(row, ("跌停板", "跌停价"), pd.NA)),
                "position_limit": pd.NA,
                "trade_limit": pd.NA,
                "max_order_size": pd.NA,
                "single_market_flag": pd.NA,
                "single_market_days": pd.NA,
                "special_adjustment": pd.NA,
                "raw_source": "akshare.futures_comm_js",
                "source_status": "snapshot_not_full_history",
            }
        )
    return fee_rows, margin_rows, risk_rows


def build_rule_tables(
    product_master: pd.DataFrame,
    source_frames: dict[str, pd.DataFrame],
    *,
    as_of_date: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    product_codes = set(product_master["product_code"].astype(str))
    fee_rows, margin_rows, risk_rows = _build_rows_from_futures_settle(
        source_frames, product_codes, as_of_date=as_of_date
    )
    for key, frame in source_frames.items():
        if "akshare.futures_rule" in key:
            mr, rr = _build_rows_from_futures_rule(frame, product_codes, as_of_date=as_of_date)
            margin_rows.extend(mr)
            risk_rows.extend(rr)
        if "akshare.futures_comm_js" in key:
            fr, mr, rr = _build_rows_from_futures_comm_js(frame, product_codes, as_of_date=as_of_date)
            fee_rows.extend(fr)
            margin_rows.extend(mr)
            risk_rows.extend(rr)

    seen_fee = {str(row["product_code"]) for row in fee_rows}
    seen_margin = {str(row["product_code"]) for row in margin_rows}
    seen_risk = {str(row["product_code"]) for row in risk_rows}
    for row in product_master.to_dict("records"):
        code = str(row["product_code"])
        exchange = row["exchange"]
        if code not in seen_fee:
            fee_rows.append(
                {
                    "rule_id": f"missing_fee_history:{exchange}:{code}",
                    "as_of_date": as_of_date,
                    "effective_date": pd.NA,
                    "exchange": exchange,
                    "product_code": code,
                    "contract": pd.NA,
                    "commission_type": pd.NA,
                    "open_fee_rate": pd.NA,
                    "open_fee_per_lot": pd.NA,
                    "close_fee_rate": pd.NA,
                    "close_fee_per_lot": pd.NA,
                    "close_today_fee_rate": pd.NA,
                    "close_today_fee_per_lot": pd.NA,
                    "delivery_fee_rate": pd.NA,
                    "delivery_fee_per_lot": pd.NA,
                    "raw_open_fee": pd.NA,
                    "raw_close_fee": pd.NA,
                    "raw_close_today_fee": pd.NA,
                    "raw_source": "akshare_or_official_notice_required",
                    "source_status": "missing_external_data",
                }
            )
        if code not in seen_margin:
            margin_rows.append(
                {
                    "rule_id": f"official_static_margin_seed:{exchange}:{code}",
                    "as_of_date": as_of_date,
                    "effective_date": row["listed_date"],
                    "exchange": exchange,
                    "product_code": code,
                    "contract": pd.NA,
                    "long_margin_rate": row["minimum_margin_rate"],
                    "short_margin_rate": row["minimum_margin_rate"],
                    "spec_long_margin_rate": pd.NA,
                    "spec_short_margin_rate": pd.NA,
                    "hedge_long_margin_rate": pd.NA,
                    "hedge_short_margin_rate": pd.NA,
                    "margin_per_lot": pd.NA,
                    "raw_long_margin": row["minimum_margin_rate"],
                    "raw_short_margin": row["minimum_margin_rate"],
                    "raw_source": "official_static_seed",
                    "source_status": "minimum_rule_seed_not_full_history",
                }
            )
        if code not in seen_risk:
            risk_rows.append(
                {
                    "rule_id": f"official_static_risk_seed:{exchange}:{code}",
                    "as_of_date": as_of_date,
                    "effective_date": row["listed_date"],
                    "exchange": exchange,
                    "product_code": code,
                    "contract": pd.NA,
                    "price_limit_rate": row["default_price_limit_rate"],
                    "upper_limit_price": pd.NA,
                    "lower_limit_price": pd.NA,
                    "position_limit": pd.NA,
                    "trade_limit": pd.NA,
                    "max_order_size": pd.NA,
                    "single_market_flag": pd.NA,
                    "single_market_days": pd.NA,
                    "special_adjustment": pd.NA,
                    "raw_source": "official_static_seed",
                    "source_status": "default_rule_seed_not_full_history",
                }
            )

    return (
        pd.DataFrame(fee_rows).reindex(columns=FEE_RULE_HISTORY_COLUMNS),
        pd.DataFrame(margin_rows).reindex(columns=MARGIN_RULE_HISTORY_COLUMNS),
        pd.DataFrame(risk_rows).reindex(columns=RISK_RULE_HISTORY_COLUMNS),
    )


def build_trading_calendar(
    source_frames: dict[str, pd.DataFrame],
    data_source_config: dict[str, Any],
    *,
    as_of_date: str,
) -> pd.DataFrame:
    stage0_cfg = data_source_config.get("stage0", {})
    start = stage0_cfg.get("lookback_calendar_start", "2000-01-01")
    end = stage0_cfg.get("lookback_calendar_end", "2030-12-31")
    calendar_frame = pd.DataFrame()
    for key, frame in source_frames.items():
        if "tool_trade_date_hist_sina" in key:
            calendar_frame = frame
            break

    if not calendar_frame.empty:
        date_column = "trade_date" if "trade_date" in calendar_frame.columns else calendar_frame.columns[0]
        dates = pd.to_datetime(calendar_frame[date_column], errors="coerce").dropna().dt.date
        dates = [item.isoformat() for item in dates if start <= item.isoformat() <= end]
        source_status = "akshare_calendar_stock_trading_days"
        source = "akshare.tool_trade_date_hist_sina"
    else:
        dates = [item.date().isoformat() for item in pd.bdate_range(start, end)]
        source_status = "fallback_weekday_calendar_not_exchange_verified"
        source = "pandas_bdate_range"

    rows = []
    for exchange in EXCHANGES:
        for trade_date in dates:
            rows.append(
                {
                    "trade_date": trade_date,
                    "exchange": exchange,
                    "is_trading_day": True,
                    "calendar_source": source,
                    "source_status": source_status,
                }
            )
    return pd.DataFrame(rows, columns=TRADING_CALENDAR_COLUMNS)


def build_trading_sessions(product_master: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in product_master.to_dict("records"):
        session_profile = next(
            (
                profile
                for profile, spec in SESSION_PROFILES.items()
                if spec["auction_session"] == row["auction_session"]
                and spec["day_session"] == row["day_session"]
                and spec["night_session"] == row["night_session"]
            ),
            "",
        )
        session = SESSION_PROFILES.get(session_profile, {})
        rows.append(
            {
                "product_code": row["product_code"],
                "exchange": row["exchange"],
                "auction_session": row["auction_session"],
                "day_session": row["day_session"],
                "night_session": row["night_session"],
                "night_session_belongs_to": session.get("night_session_belongs_to", ""),
                "session_source": "official_static_seed",
                "source_status": "ready_for_stage1_session_alignment",
            }
        )
    return pd.DataFrame(rows, columns=TRADING_SESSION_COLUMNS)


def build_data_source_registry(data_source_config: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    primary = data_source_config.get("stage0", {}).get("primary", {})
    for exchange, function_name in primary.get("contract_info", {}).items():
        rows.append(
            {
                "source_name": f"akshare.{function_name}",
                "provider": "AkShare",
                "source_type": "api",
                "exchange": exchange,
                "coverage": "listed contract metadata snapshot",
                "access_method": "python_function",
                "url_or_function": function_name,
                "stage0_target": "contract_master",
                "priority": 1,
                "free_to_use": True,
                "limitations": "community API; schema may change; history support differs by exchange",
            }
        )
    rows.extend(
        [
            {
                "source_name": "akshare.futures_settle",
                "provider": "AkShare",
                "source_type": "api",
                "exchange": "CFFEX/SHFE/INE/CZCE",
                "coverage": "daily settlement parameters",
                "access_method": "python_function",
                "url_or_function": "futures_settle",
                "stage0_target": "fee_rule_history, margin_rule_history, risk_rule_history",
                "priority": 1,
                "free_to_use": True,
                "limitations": "DCE unsupported in current AkShare documentation",
            },
            {
                "source_name": "akshare.futures_rule",
                "provider": "AkShare",
                "source_type": "api",
                "exchange": "ALL",
                "coverage": "recent exchange-rule snapshot",
                "access_method": "python_function",
                "url_or_function": "futures_rule",
                "stage0_target": "product_master, margin_rule_history, risk_rule_history",
                "priority": 1,
                "free_to_use": True,
                "limitations": "snapshot source; not a full historical rule archive",
            },
            {
                "source_name": "akshare.futures_comm_js",
                "provider": "AkShare",
                "source_type": "api",
                "exchange": "ALL",
                "coverage": "commission and margin snapshot",
                "access_method": "python_function",
                "url_or_function": "futures_comm_js",
                "stage0_target": "fee_rule_history, margin_rule_history, risk_rule_history",
                "priority": 2,
                "free_to_use": True,
                "limitations": "third-party snapshot; validate against exchange notices before production",
            },
            {
                "source_name": "akshare.tool_trade_date_hist_sina",
                "provider": "AkShare/Sina",
                "source_type": "api",
                "exchange": "ALL",
                "coverage": "China trading-day calendar",
                "access_method": "python_function",
                "url_or_function": "tool_trade_date_hist_sina",
                "stage0_target": "trading_calendar",
                "priority": 1,
                "free_to_use": True,
                "limitations": "stock calendar proxy; futures night sessions still require exchange session mapping",
            },
        ]
    )
    for exchange, url in OFFICIAL_URL_BY_EXCHANGE.items():
        rows.append(
            {
                "source_name": f"{exchange}.official_product_specs",
                "provider": exchange,
                "source_type": "official_website",
                "exchange": exchange,
                "coverage": "product specs, trading hours, margin and risk rule authority",
                "access_method": "website_reference",
                "url_or_function": url,
                "stage0_target": "product_master, trading_sessions, rule_history_validation",
                "priority": 0,
                "free_to_use": True,
                "limitations": "official authority; page parsing is deferred to exchange-specific parsers",
            }
        )
    return pd.DataFrame(rows, columns=DATA_SOURCE_REGISTRY_COLUMNS)


def build_roll_audit(contract_master: pd.DataFrame, roll_config: dict[str, Any] | None = None) -> pd.DataFrame:
    roll_policy = (roll_config or {}).get("roll_policy", {})
    roll_window = int(roll_policy.get("roll_window_days_before_expiry", 7))
    fallback_days = int(roll_policy.get("fallback_days_before_last_trade", 5))
    rows: list[dict[str, object]] = []
    for row in contract_master.to_dict("records"):
        last_trade = pd.to_datetime(row.get("last_trade_date"), errors="coerce")
        if pd.isna(last_trade):
            roll_window_start = pd.NA
            latest_safe_roll_date = pd.NA
            status = "missing_last_trade_date"
            notes = "Contract-level expiry metadata required before Stage1 roll calendar."
        elif _is_missing(row.get("contract")):
            roll_window_start = pd.NA
            latest_safe_roll_date = pd.NA
            status = "missing_contract_code"
            notes = "Concrete contract code required before roll eligibility can be assessed."
        else:
            roll_window_start = (last_trade - pd.tseries.offsets.BDay(roll_window)).date().isoformat()
            latest_safe_roll_date = (last_trade - pd.tseries.offsets.BDay(fallback_days)).date().isoformat()
            status = "metadata_ready_volume_oi_pending"
            notes = "Stage1 must confirm next-contract volume and open-interest conditions using t-1 data."
        rows.append(
            {
                "product_code": row.get("product_code"),
                "exchange": row.get("exchange"),
                "contract": row.get("contract"),
                "delivery_month": row.get("delivery_month"),
                "listed_date": row.get("listed_date"),
                "last_trade_date": row.get("last_trade_date"),
                "roll_window_start": roll_window_start,
                "latest_safe_roll_date": latest_safe_roll_date,
                "roll_rule_status": status,
                "volume_oi_audit_status": "pending_stage1_daily_volume_oi",
                "uses_future_information": False,
                "notes": notes,
            }
        )
    return pd.DataFrame(rows, columns=ROLL_AUDIT_COLUMNS)


def build_stage0_dataset(configs: dict[str, dict[str, Any]], *, project_root: Path) -> Stage0Build:
    as_of_date = configs.get("data_sources", {}).get("stage0", {}).get("as_of_date") or _today_iso()
    raw_subdir = configs.get("data_sources", {}).get("stage0", {}).get("raw_subdir", "stage0")
    raw_root = project_root / configs.get("project", {}).get("paths", {}).get("raw_data_dir", "data_raw")
    raw_dir = raw_root / str(raw_subdir) / _compact_date(str(as_of_date))
    source_frames, audit_rows, raw_files, notes = _fetch_akshare_sources(
        configs.get("data_sources", {}), raw_dir=raw_dir, as_of_date=str(as_of_date)
    )
    product_master = build_product_master(configs["universe"], source_frames)
    contract_master = build_concrete_contract_master(product_master, source_frames, as_of_date=str(as_of_date))
    fee_history, margin_history, risk_history = build_rule_tables(
        product_master, source_frames, as_of_date=str(as_of_date)
    )
    tables = {
        "product_master": product_master,
        "contract_master": contract_master,
        "clean_contract_master": build_clean_contract_master(contract_master),
        "universe_freeze": build_universe_freeze(configs["universe"], product_master),
        "fee_rule_history": fee_history,
        "margin_rule_history": margin_history,
        "risk_rule_history": risk_history,
        "trading_calendar": build_trading_calendar(source_frames, configs.get("data_sources", {}), as_of_date=str(as_of_date)),
        "trading_sessions": build_trading_sessions(product_master),
        "roll_rule_audit": build_roll_audit(contract_master, configs.get("roll_rules", {})),
        "data_source_registry": build_data_source_registry(configs.get("data_sources", {})),
        "raw_source_audit": pd.DataFrame(audit_rows, columns=RAW_SOURCE_AUDIT_COLUMNS),
    }
    if any(row.get("status") == "missing_dependency" for row in audit_rows):
        notes.append("Install akshare to populate live Stage0 snapshots; static official seeds were written for continuity.")
    if any(row.get("status") == "error" for row in audit_rows):
        notes.append("Some AkShare calls failed; see raw_source_audit.csv for exact interface errors.")
    if "DCE" in set(product_master["exchange"]):
        notes.append("DCE futures_settle is unsupported by AkShare; DCE fee/margin/risk rows need futures_rule, futures_comm_js, official notices, or Tushare fallback.")
    return Stage0Build(tables=tables, raw_files=raw_files, notes=notes)
