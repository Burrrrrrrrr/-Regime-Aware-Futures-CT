"""Shared artifact schemas for the CTA pipeline."""

from __future__ import annotations


CONTRACT_MASTER_COLUMNS = [
    "instrument",
    "sector",
    "exchange",
    "contract",
    "multiplier",
    "tick_size",
    "tick_value",
    "listed_date",
    "last_trade_date",
    "delivery_month",
    "trading_hours",
    "fee_rule_id",
    "margin_rule_id",
    "status",
]

PRODUCT_MASTER_COLUMNS = [
    "product_code",
    "product_name",
    "sector",
    "exchange",
    "listed_date",
    "trading_unit",
    "unit",
    "multiplier",
    "tick_size",
    "tick_value",
    "quote_unit",
    "delivery_months",
    "last_trading_day_rule",
    "last_delivery_day_rule",
    "delivery_method",
    "default_price_limit_rate",
    "minimum_margin_rate",
    "auction_session",
    "day_session",
    "night_session",
    "official_reference_url",
    "source_priority",
    "source_status",
]

CONCRETE_CONTRACT_MASTER_COLUMNS = [
    "product_code",
    "sector",
    "exchange",
    "contract",
    "contract_symbol",
    "delivery_month",
    "listed_date",
    "last_trade_date",
    "start_delivery_date",
    "last_delivery_date",
    "multiplier",
    "tick_size",
    "tick_value",
    "trading_hours",
    "fee_rule_id",
    "margin_rule_id",
    "risk_rule_id",
    "raw_source",
    "as_of_date",
    "source_status",
]

UNIVERSE_FREEZE_COLUMNS = [
    "product_code",
    "sector",
    "exchange",
    "included",
    "selection_reason",
    "min_listed_years_required",
    "require_margin_and_fee_metadata",
    "do_not_select_by_backtest_performance",
    "source_status",
]

FEE_RULE_HISTORY_COLUMNS = [
    "rule_id",
    "as_of_date",
    "effective_date",
    "exchange",
    "product_code",
    "contract",
    "commission_type",
    "open_fee_rate",
    "open_fee_per_lot",
    "close_fee_rate",
    "close_fee_per_lot",
    "close_today_fee_rate",
    "close_today_fee_per_lot",
    "delivery_fee_rate",
    "delivery_fee_per_lot",
    "raw_open_fee",
    "raw_close_fee",
    "raw_close_today_fee",
    "raw_source",
    "source_status",
]

MARGIN_RULE_HISTORY_COLUMNS = [
    "rule_id",
    "as_of_date",
    "effective_date",
    "exchange",
    "product_code",
    "contract",
    "long_margin_rate",
    "short_margin_rate",
    "spec_long_margin_rate",
    "spec_short_margin_rate",
    "hedge_long_margin_rate",
    "hedge_short_margin_rate",
    "margin_per_lot",
    "raw_long_margin",
    "raw_short_margin",
    "raw_source",
    "source_status",
]

RISK_RULE_HISTORY_COLUMNS = [
    "rule_id",
    "as_of_date",
    "effective_date",
    "exchange",
    "product_code",
    "contract",
    "price_limit_rate",
    "upper_limit_price",
    "lower_limit_price",
    "position_limit",
    "trade_limit",
    "max_order_size",
    "single_market_flag",
    "single_market_days",
    "special_adjustment",
    "raw_source",
    "source_status",
]

TRADING_CALENDAR_COLUMNS = [
    "trade_date",
    "exchange",
    "is_trading_day",
    "calendar_source",
    "source_status",
]

TRADING_SESSION_COLUMNS = [
    "product_code",
    "exchange",
    "auction_session",
    "day_session",
    "night_session",
    "night_session_belongs_to",
    "session_source",
    "source_status",
]

DATA_SOURCE_REGISTRY_COLUMNS = [
    "source_name",
    "provider",
    "source_type",
    "exchange",
    "coverage",
    "access_method",
    "url_or_function",
    "stage0_target",
    "priority",
    "free_to_use",
    "limitations",
]

RAW_SOURCE_AUDIT_COLUMNS = [
    "source_name",
    "exchange",
    "as_of_date",
    "status",
    "rows",
    "raw_path",
    "error",
]

ROLL_AUDIT_COLUMNS = [
    "product_code",
    "exchange",
    "contract",
    "delivery_month",
    "listed_date",
    "last_trade_date",
    "roll_window_start",
    "latest_safe_roll_date",
    "roll_rule_status",
    "volume_oi_audit_status",
    "uses_future_information",
    "notes",
]

TRADABLE_PANEL_COLUMNS = [
    "trade_date",
    "instrument",
    "sector",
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

RESEARCH_PANEL_COLUMNS = [
    "trade_date",
    "instrument",
    "sector",
    "continuous_close",
    "continuous_return",
    "roll_adjustment",
    "source_contract",
]

SIGNAL_COLUMNS = [
    "trade_date",
    "instrument",
    "sector",
    "sleeve",
    "signal_name",
    "raw_signal",
    "standardized_signal",
    "risk_adjusted_signal",
    "expected_direction",
    "feature_asof_date",
]

REGIME_FEATURE_COLUMNS = [
    "trade_date",
    "scope",
    "sector",
    "instrument",
    "feature_name",
    "feature_value",
    "feature_group",
    "source_stage",
    "source_signal_name",
    "asof_date",
]

REGIME_PROBABILITY_COLUMNS = [
    "trade_date",
    "head",
    "state",
    "probability",
    "is_filtered",
    "model_id",
]

SIGNAL_ATTRIBUTION_COLUMNS = [
    "sleeve",
    "state",
    "horizon",
    "n_obs",
    "conditional_ic",
    "conditional_pnl",
    "hit_rate",
    "turnover",
    "t_stat",
    "bootstrap_ci_low",
    "bootstrap_ci_high",
]

ALPHA_SIGNAL_COLUMNS = [
    "trade_date",
    "instrument",
    "sector",
    "mu_hat",
    "alpha_confidence",
    "dominant_regime",
    "p_stress",
]

RISK_MODEL_COLUMNS = [
    "trade_date",
    "left_instrument",
    "right_instrument",
    "covariance",
    "correlation",
    "risk_model_id",
]

OPTIMIZER_STATUS_COLUMNS = [
    "trade_date",
    "experiment",
    "status",
    "objective_value",
    "target_vol",
    "realized_vol_estimate",
    "margin_usage",
    "turnover",
    "notes",
]

TARGET_WEIGHT_COLUMNS = [
    "trade_date",
    "experiment",
    "instrument",
    "contract",
    "target_weight",
    "target_contracts",
    "notional",
    "margin_usage",
]

DAILY_RETURN_COLUMNS = [
    "trade_date",
    "experiment",
    "gross_pnl",
    "net_pnl",
    "cost",
    "nav",
    "drawdown",
    "margin_usage",
    "turnover",
]
