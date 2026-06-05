"""Backtest artifact contracts for E0-E4 experiments."""

from __future__ import annotations

from typing import Any

import pandas as pd

from cta_regime.artifacts import empty_frame
from cta_regime.schemas import DAILY_RETURN_COLUMNS


def configured_experiments(backtest_config: dict[str, Any]) -> list[str]:
    return list(backtest_config.get("experiments", {}).keys())


def build_empty_daily_returns() -> pd.DataFrame:
    return empty_frame(DAILY_RETURN_COLUMNS)


def build_trade_ledger() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "trade_date",
            "experiment",
            "instrument",
            "contract",
            "side",
            "contracts",
            "price",
            "fee",
            "slippage",
            "roll_trade",
        ]
    )
