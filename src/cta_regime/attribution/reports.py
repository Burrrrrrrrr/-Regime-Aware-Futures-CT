"""Attribution and report-table scaffolds."""

from __future__ import annotations

import pandas as pd

from cta_regime.artifacts import empty_frame
from cta_regime.schemas import SIGNAL_ATTRIBUTION_COLUMNS


def build_signal_attribution_table() -> pd.DataFrame:
    return empty_frame(SIGNAL_ATTRIBUTION_COLUMNS)


def build_experiment_comparison_table() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "experiment",
            "annual_return",
            "sharpe",
            "calmar",
            "max_drawdown",
            "expected_shortfall",
            "turnover",
            "cost_to_gross_pnl",
            "max_margin_usage",
            "success_flag",
        ]
    )


def build_risk_attribution_table() -> pd.DataFrame:
    return pd.DataFrame(columns=["trade_date", "experiment", "risk_bucket", "risk_contribution", "notes"])
