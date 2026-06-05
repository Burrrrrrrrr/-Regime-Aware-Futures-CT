from __future__ import annotations

import numpy as np
import pandas as pd

from cta_regime.features.signal_sleeves import (
    build_signal_metadata,
    calculate_basis_signal,
    calculate_carry_signal,
    calculate_candidate_signal,
    calculate_liquidity_stress_signal,
    calculate_reversal_signal,
    calculate_trend_signal,
    calculate_volume_oi_signal,
)


def _synthetic_base(n_rows: int = 80) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=n_rows, freq="B")
    price = pd.Series(np.linspace(100.0, 130.0, n_rows))
    curve_spread = pd.Series(np.linspace(0.001, 0.02, n_rows))
    deferred = price / (1.0 + curve_spread)
    volume = pd.Series(1000.0 + np.arange(n_rows) * 10.0 + np.sin(np.arange(n_rows) / 3.0) * 25.0)
    open_interest = pd.Series(5000.0 + np.arange(n_rows) ** 2)
    returns = price.pct_change()

    return pd.DataFrame(
        {
            "trade_date": dates,
            "instrument": "AU",
            "continuous_close": price,
            "continuous_return": returns,
            "settlement": price,
            "close": price,
            "curve_next_settlement": deferred,
            "curve_next_close": deferred,
            "curve_month_gap": 1.0,
            "volume": volume,
            "amount": volume * price,
            "open_interest": open_interest,
            "upper_limit": price * 1.1,
            "lower_limit": price * 0.9,
            "roll_flag": False,
        }
    )


def test_first_pass_signal_calculators_produce_aligned_series() -> None:
    base = _synthetic_base()

    trend = calculate_trend_signal(base, [20])
    carry = calculate_carry_signal(base, [])
    basis = calculate_basis_signal(base, [20])
    reversal = calculate_reversal_signal(base, [5])
    volume_oi = calculate_volume_oi_signal(base, [5])
    liquidity_stress = calculate_liquidity_stress_signal(base, [20])

    for signal in [trend, carry, basis, reversal, volume_oi, liquidity_stress]:
        assert signal.index.equals(base.index)
        assert signal.notna().sum() > 0

    assert trend.dropna().iloc[-1] > 0
    assert carry.dropna().iloc[-1] > 0
    assert basis.dropna().iloc[-1] > 0
    assert reversal.dropna().iloc[-1] < 0


def test_candidate_signal_dispatcher_and_metadata_include_signal_name() -> None:
    base = _synthetic_base()
    candidate = {
        "sleeve": "trend",
        "signal_name": "momentum_20",
        "kind": "momentum",
        "window": 20,
        "enabled": True,
        "use_as_alpha": True,
        "expected_direction": "higher_means_more_long",
    }

    signal = calculate_candidate_signal(base, candidate)

    assert signal.index.equals(base.index)
    assert signal.dropna().iloc[-1] > 0

    metadata = build_signal_metadata(
        {
            "signal_sleeves": {
                "trend": {
                    "enabled": True,
                    "candidates": [
                        {
                            "signal_name": "momentum_20",
                            "kind": "momentum",
                            "window": 20,
                        }
                    ],
                }
            }
        }
    )

    assert metadata.loc[0, "sleeve"] == "trend"
    assert metadata.loc[0, "signal_name"] == "momentum_20"
    assert metadata.loc[0, "kind"] == "momentum"
    assert metadata.loc[0, "intended_usage"] == "alpha"
    assert metadata.loc[0, "valid_scopes"] == "instrument,sector,global"
    assert bool(metadata.loc[0, "is_proxy"]) is False
