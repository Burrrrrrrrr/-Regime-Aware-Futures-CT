"""Statistical test result contracts."""

from __future__ import annotations

import pandas as pd


def build_statistical_test_table() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "test_name",
            "comparison",
            "metric",
            "estimate",
            "p_value",
            "ci_low",
            "ci_high",
            "method",
            "notes",
        ]
    )


def build_robustness_table() -> pd.DataFrame:
    return pd.DataFrame(columns=["robustness_dimension", "variant", "metric", "value", "pass_flag", "notes"])
