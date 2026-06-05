from __future__ import annotations

import numpy as np
import pandas as pd

from cta_regime.features.regime_features import (
    build_regime_feature_metadata,
    build_regime_feature_panel_from_frames,
    build_regime_feature_quality_report,
)


def _synthetic_stage1_frames(n_rows: int = 90) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.date_range("2024-01-01", periods=n_rows, freq="B")
    instruments = ["AU", "RB", "IF"]
    sectors = {"AU": "metals", "RB": "black", "IF": "financial_index"}
    research_rows = []
    tradable_rows = []
    for offset, instrument in enumerate(instruments):
        price = pd.Series(np.linspace(100.0 + offset * 10.0, 120.0 + offset * 12.0, n_rows))
        returns = price.pct_change()
        for idx, trade_date in enumerate(dates):
            research_rows.append(
                {
                    "trade_date": trade_date,
                    "instrument": instrument,
                    "sector": sectors[instrument],
                    "continuous_close": price.iloc[idx],
                    "continuous_return": returns.iloc[idx],
                    "roll_adjustment": 0.0,
                    "source_contract": f"{instrument}2406",
                }
            )
            tradable_rows.append(
                {
                    "trade_date": trade_date,
                    "instrument": instrument,
                    "sector": sectors[instrument],
                    "active_contract": f"{instrument}2406",
                    "next_contract": f"{instrument}2407",
                    "open": price.iloc[idx],
                    "high": price.iloc[idx] * 1.01,
                    "low": price.iloc[idx] * 0.99,
                    "close": price.iloc[idx],
                    "settlement": price.iloc[idx],
                    "volume": 1000.0 + idx * 5.0,
                    "amount": (1000.0 + idx * 5.0) * price.iloc[idx],
                    "open_interest": 5000.0 + idx * 10.0,
                    "upper_limit": price.iloc[idx] * 1.1,
                    "lower_limit": price.iloc[idx] * 0.9,
                    "multiplier": 10.0,
                    "margin_rate": 0.1,
                    "roll_flag": False,
                }
            )
    return pd.DataFrame(research_rows), pd.DataFrame(tradable_rows)


def _synthetic_stage2_signal_panel(research: pd.DataFrame) -> pd.DataFrame:
    rows = []
    signal_names = [
        "annualized_carry_active_next",
        "carry_active_next",
        "contango_pressure",
        "basis_proxy_zscore_60",
        "reversal_5",
        "large_move_reversal_5",
        "volume_stress_20",
        "amount_stress_20",
        "open_interest_stress_20",
        "turnover_collapse_20",
        "active_next_liquidity_gap",
        "roll_day_stress",
        "near_limit_stress",
        "missing_price_stress",
    ]
    for idx, row in research.reset_index(drop=True).iterrows():
        for signal_name in signal_names:
            rows.append(
                {
                    "trade_date": row["trade_date"],
                    "instrument": row["instrument"],
                    "sector": row["sector"],
                    "sleeve": "carry" if "carry" in signal_name else "liquidity_stress",
                    "signal_name": signal_name,
                    "raw_signal": float((idx % 11) - 5) / 10.0,
                    "standardized_signal": float((idx % 11) - 5) / 10.0,
                    "risk_adjusted_signal": float((idx % 11) - 5) / 10.0,
                    "expected_direction": "higher_means_more_long",
                    "feature_asof_date": row["trade_date"],
                }
            )
    return pd.DataFrame(rows)


def test_regime_feature_panel_metadata_and_quality() -> None:
    research, tradable = _synthetic_stage1_frames()
    signals = _synthetic_stage2_signal_panel(research)

    panel = build_regime_feature_panel_from_frames(research, tradable, signals)
    metadata = build_regime_feature_metadata(panel)
    quality = build_regime_feature_quality_report(panel)

    assert not panel.empty
    assert {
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
    }.issubset(panel.columns)
    assert {"global", "sector", "instrument"}.issubset(set(panel["scope"]))
    assert "universe.trend_breadth_20" in set(panel["feature_name"])
    assert "universe.carry_median" in set(panel["feature_name"])
    assert "stress.volume_stress_20" in set(panel["feature_name"])
    assert "instrument.annualized_carry_active_next" in set(panel["feature_name"])
    assert metadata[["scope", "feature_name"]].drop_duplicates().shape[0] == metadata.shape[0]
    assert set(quality["status"]).issubset({"ready", "sparse", "empty"})
