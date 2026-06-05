"""Stage A dynamic signal allocation scaffolds."""

from __future__ import annotations

from typing import Any

import pandas as pd

from cta_regime.artifacts import empty_frame
from cta_regime.schemas import ALPHA_SIGNAL_COLUMNS


def build_signal_weight_map(signal_config: dict[str, Any], regime_config: dict[str, Any]) -> pd.DataFrame:
    rows = []
    states = regime_config.get("environment_head", {}).get("labels", [])
    sleeves = signal_config.get("signal_sleeves", {})
    for state in states:
        for sleeve, spec in sleeves.items():
            if not spec.get("enabled", False):
                continue
            rows.append(
                {
                    "state": state,
                    "sleeve": sleeve,
                    "weight": pd.NA,
                    "method": signal_config.get("allocation_methods", {}).get("first_pass", "rule_mapping"),
                    "frozen_before_test": True,
                }
            )
    return pd.DataFrame(rows)


def build_alpha_signal_panel() -> pd.DataFrame:
    return empty_frame(ALPHA_SIGNAL_COLUMNS)


def build_alpha_confidence_panel() -> pd.DataFrame:
    return pd.DataFrame(columns=["trade_date", "alpha_confidence", "p_stress", "confidence_reason"])
