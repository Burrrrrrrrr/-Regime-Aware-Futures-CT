"""Rolling covariance and margin/cost risk input contracts."""

from __future__ import annotations

import pandas as pd

from cta_regime.artifacts import empty_frame
from cta_regime.schemas import RISK_MODEL_COLUMNS


def build_covariance_panel() -> pd.DataFrame:
    return empty_frame(RISK_MODEL_COLUMNS)


def build_margin_panel() -> pd.DataFrame:
    return pd.DataFrame(columns=["trade_date", "instrument", "contract", "margin_rate", "margin_source", "haircut"])


def build_cost_panel() -> pd.DataFrame:
    return pd.DataFrame(columns=["trade_date", "instrument", "contract", "fee", "spread_ticks", "slippage_ticks", "impact_coeff"])
