from __future__ import annotations

import numpy as np
import pandas as pd

from cta_regime.regime.interpretation import build_label_audit
from cta_regime.regime.models import (
    ENTITY_ENVIRONMENT_COMPARISON_COLUMNS,
    ENTITY_ENVIRONMENT_STABILITY_COLUMNS,
    _build_environment_v1_v2_comparison,
    _choose_t_model_candidate,
    _environment_stabilization_spec,
    _environment_stability_report_row,
    _select_entity_features,
    _stabilized_state_path,
    _target_environment_duration,
)


def _candidate(run_id: str, *, k: int, bic: float, avg: float, median: float, self_prob: float) -> tuple[str, object, dict[str, object]]:
    return (
        run_id,
        object(),
        {
            "run_id": run_id,
            "k": k,
            "bic": bic,
            "min_state_share": 0.18,
            "max_state_share": 0.46,
            "avg_duration_days": avg,
            "median_duration_days": median,
            "min_self_transition_prob": self_prob,
            "selected": False,
        },
    )


def test_stability_selector_rejects_unstable_bic_winner() -> None:
    stable_model = _candidate("stable_k3", k=3, bic=120.0, avg=14.0, median=5.0, self_prob=0.86)
    unstable_bic_winner = _candidate("unstable_k4", k=4, bic=80.0, avg=2.0, median=1.0, self_prob=0.52)

    selected, rows = _choose_t_model_candidate(
        [unstable_bic_winner, stable_model],
        min_share=0.05,
        max_share=0.80,
        target_min_avg_duration_days=12.0,
        min_median_duration_days=4.0,
        min_self_transition_prob=0.80,
        feature_role_fast_share=0.50,
    )

    assert selected is stable_model[1]
    selected_row = [row for row in rows if row["selected"]][0]
    assert selected_row["run_id"] == "stable_k3"
    assert selected_row["stability_status"] == "pass"


def test_stability_selector_marks_fallback_when_all_candidates_fail() -> None:
    failed_k4 = _candidate("failed_k4", k=4, bic=80.0, avg=2.0, median=1.0, self_prob=0.52)
    less_bad_k2 = _candidate("less_bad_k2", k=2, bic=120.0, avg=8.0, median=3.0, self_prob=0.76)

    selected, rows = _choose_t_model_candidate(
        [failed_k4, less_bad_k2],
        min_share=0.05,
        max_share=0.80,
        target_min_avg_duration_days=12.0,
        min_median_duration_days=4.0,
        min_self_transition_prob=0.80,
    )

    assert selected is less_bad_k2[1]
    selected_row = [row for row in rows if row["selected"]][0]
    assert selected_row["run_id"] == "less_bad_k2"
    assert selected_row["stability_status"] == "fallback_failed"


def test_environment_feature_selection_excludes_fast_microstructure_features() -> None:
    dates = pd.date_range("2024-01-01", periods=30, freq="B")
    matrix = pd.DataFrame(
        {
            "instrument.oi_zscore_20": np.linspace(-5.0, 5.0, len(dates)),
            "instrument.volume_oi_divergence_20": np.linspace(5.0, -5.0, len(dates)),
            "instrument.bollinger_reversal_20": np.sin(np.arange(len(dates))),
            "instrument.momentum_60": np.linspace(-1.0, 1.0, len(dates)),
            "instrument.carry_zscore_120": np.linspace(1.0, 2.0, len(dates)),
        },
        index=dates,
    )
    groups = {
        "instrument.oi_zscore_20": "instrument_volume_oi",
        "instrument.volume_oi_divergence_20": "instrument_volume_oi",
        "instrument.bollinger_reversal_20": "instrument_reversal",
        "instrument.momentum_60": "instrument_trend",
        "instrument.carry_zscore_120": "instrument_carry",
    }
    cfg = {"stage4_hierarchical": {"instrument_environment_max_features": 5, "min_feature_coverage": 0.70}}

    selected, report = _select_entity_features(
        matrix,
        groups,
        cfg,
        scope="instrument",
        head="environment",
        sector="metals",
        instrument="AG",
    )

    assert "instrument.momentum_60" in selected
    assert "instrument.carry_zscore_120" in selected
    assert "instrument.oi_zscore_20" not in selected
    assert "instrument.volume_oi_divergence_20" not in selected
    assert "instrument.bollinger_reversal_20" not in selected
    fast_roles = report[report["feature_name"].isin(["instrument.oi_zscore_20", "instrument.volume_oi_divergence_20", "instrument.bollinger_reversal_20"])]
    assert set(fast_roles["feature_role"]) == {"tactical_excluded"}


def test_sector_environment_duration_uses_slower_scope_targets() -> None:
    cfg = {
        "stage4_hierarchical": {
            "environment_stabilization": {
                "sector_baseline_min_avg_duration_days": {"financial_index": 8, "metals": 12},
                "default_min_avg_duration_days": 12,
                "fast_feature_share_threshold": 0.40,
                "fast_feature_duration_add_days": 3,
                "min_target_duration_days": 8,
                "max_target_duration_days": 20,
                "switch_margin": 0.10,
            },
            "sector_environment_stabilization": {
                "sector_baseline_min_avg_duration_days": {"financial_index": 10, "metals": 15, "agriculture": 18},
                "default_min_avg_duration_days": 15,
                "fast_feature_share_threshold": 0.40,
                "fast_feature_duration_add_days": 3,
                "min_target_duration_days": 10,
                "max_target_duration_days": 25,
                "switch_margin": 0.12,
            },
        }
    }

    instrument_target = _target_environment_duration(
        cfg,
        scope="instrument",
        sector="metals",
        feature_role_fast_share=0.50,
    )
    sector_target = _target_environment_duration(
        cfg,
        scope="sector",
        sector="metals",
        feature_role_fast_share=0.50,
    )
    sector_spec = _environment_stabilization_spec(cfg, scope="sector")

    assert instrument_target == 15.0
    assert sector_target == 18.0
    assert sector_spec["switch_margin"] == 0.12


def test_hysteresis_min_dwell_removes_one_day_flips() -> None:
    prob = pd.DataFrame(
        [
            [0.90, 0.10],
            [0.05, 0.95],
            [0.88, 0.12],
            [0.04, 0.96],
            [0.03, 0.97],
            [0.02, 0.98],
            [0.91, 0.09],
        ],
        columns=["state_0", "state_1"],
    )

    state_ids, confidence = _stabilized_state_path(
        prob,
        switch_margin=0.10,
        current_state_min_probability=0.45,
        min_dwell_days=3,
    )

    raw_switches = int(np.sum(prob.to_numpy().argmax(axis=1)[1:] != prob.to_numpy().argmax(axis=1)[:-1]))
    stable_switches = int(np.sum(state_ids[1:] != state_ids[:-1]))
    assert raw_switches == 4
    assert stable_switches == 1
    assert state_ids.tolist()[:3] == [0, 0, 0]
    assert confidence.shape[0] == prob.shape[0]


def _timeline(states: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "trade_date": pd.date_range("2024-01-01", periods=len(states), freq="B"),
            "scope": "instrument",
            "sector": "metals",
            "instrument": "AG",
            "head": "environment",
            "engine": "t_hmm",
            "model_id": "m",
            "state": states,
            "economic_label": states,
            "probability": 0.8,
        }
    )


def test_environment_stability_report_contract_and_switch_stats() -> None:
    profile = pd.DataFrame(
        [
            {
                "head": "environment",
                "economic_label": "AG Env A",
                "share": 0.55,
                "avg_duration_days": 12.0,
                "median_duration_days": 6.0,
                "self_transition_prob": 0.91,
            },
            {
                "head": "environment",
                "economic_label": "AG Env B",
                "share": 0.45,
                "avg_duration_days": 11.0,
                "median_duration_days": 5.0,
                "self_transition_prob": 0.88,
            },
        ]
    )

    row = _environment_stability_report_row(
        profile,
        _timeline(["A", "B", "A", "B", "B", "B"]),
        _timeline(["A", "A", "A", "B", "B", "B"]),
        scope="instrument",
        sector="metals",
        instrument="AG",
        target_min_avg_duration_days=10.0,
        min_dwell_days=3,
        stability_status="pass",
        feature_role_fast_share=0.50,
    )

    assert list(row) == ENTITY_ENVIRONMENT_STABILITY_COLUMNS
    assert row["instrument"] == "AG"
    assert row["raw_switch_count"] == 3
    assert row["stabilized_switch_count"] == 1
    assert row["passes_stability_gate"] is True


def test_environment_v1_v2_comparison_contract() -> None:
    previous = _timeline(["A", "B", "A", "B", "A", "B"])
    current = _timeline(["A", "A", "A", "B", "B", "B"])
    stability = pd.DataFrame(
        [
            {
                "scope": "instrument",
                "sector": "metals",
                "instrument": "AG",
                "target_min_avg_duration_days": 12.0,
                "stability_status": "fallback_failed",
            }
        ]
    )

    comparison = _build_environment_v1_v2_comparison(previous, current, stability)

    assert list(comparison.columns) == ENTITY_ENVIRONMENT_COMPARISON_COLUMNS
    row = comparison.iloc[0]
    assert bool(row["previous_available"]) is True
    assert row["v1_switch_count"] == 5
    assert row["v2_switch_count"] == 1
    assert row["v2_avg_run_days"] > row["v1_avg_run_days"]
    assert row["stability_status"] == "fallback_failed"


def test_sector_v1_v2_comparison_matches_by_sector_without_instrument() -> None:
    previous = _timeline(["A", "B", "A", "B"])
    current = _timeline(["A", "A", "B", "B"])
    for frame in [previous, current]:
        frame["scope"] = "sector"
        frame["sector"] = "metals"
        frame["instrument"] = pd.NA
    stability = pd.DataFrame(
        [
            {
                "scope": "sector",
                "sector": "metals",
                "instrument": pd.NA,
                "target_min_avg_duration_days": 18.0,
                "stability_status": "pass",
            }
        ]
    )

    comparison = _build_environment_v1_v2_comparison(previous, current, stability)

    row = comparison.iloc[0]
    assert bool(row["previous_available"]) is True
    assert row["v1_switch_count"] == 3
    assert row["v2_switch_count"] == 1
    assert row["target_min_avg_duration_days"] == 18.0
    assert row["stability_status"] == "pass"


def test_interpretation_downgrades_unstable_profile_to_low_confidence() -> None:
    driver_profile = pd.DataFrame(
        [
            {
                "instrument": "AG",
                "sector": "metals",
                "head": "environment",
                "model": "environment_t_hmm",
                "state": "S0_TrendFriendly",
                "neutral_state": "AG Env A",
                "driver_side": "positive",
                "driver_rank": 1,
                "feature_name": "instrument.momentum_60",
                "feature_group": "instrument_trend",
                "mean_scaled_value": 1.4,
                "abs_mean_scaled_value": 1.4,
                "semantic_family": "Trend Following",
                "selected": True,
                "selected_rank": 1,
            }
        ]
    )
    dominant = pd.DataFrame(
        [
            {
                "trade_date": pd.Timestamp("2024-01-02"),
                "scope": "instrument",
                "sector": "metals",
                "instrument": "AG",
                "head": "environment",
                "model": "environment_t_hmm",
                "model_role": "primary",
                "engine": "t_hmm",
                "state": "S0_TrendFriendly",
                "probability": 0.9,
                "model_id": "m",
            }
        ]
    )
    state_profile = pd.DataFrame(
        [
            {
                "instrument": "AG",
                "sector": "metals",
                "head": "environment",
                "engine": "t_hmm",
                "existing_label": "S0_TrendFriendly",
                "state_profile_obs": 10,
                "state_profile_share": 1.0,
                "state_profile_mean_probability": 0.9,
                "state_profile_avg_duration_days": 2.0,
                "state_profile_self_transition_prob": 0.5,
                "target_min_avg_duration_days": 12.0,
                "stability_status": "fallback_failed",
                "passes_stability_gate": False,
            }
        ]
    )

    audit, _ = build_label_audit(driver_profile, dominant, state_profile)

    row = audit.iloc[0]
    assert row["suggested_label"] == "Trend Following"
    assert row["label_support_status"] == "supported"
    assert row["label_confidence"] == "low"
    assert "unstable_state_profile" in row["conflict_warnings"]
