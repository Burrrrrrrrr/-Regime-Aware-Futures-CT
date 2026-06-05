from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from cta_regime.regime.interpretation import (
    LABEL_AUDIT_COLUMNS,
    MODEL_DISAGREEMENT_COLUMNS,
    STATE_DRIVER_COLUMNS,
    build_label_audit,
    build_stage4c_regime_interpretation,
    build_state_driver_profile,
    dominant_states,
    semantic_family,
    suggest_state_label,
)


def _probability_rows(dates: pd.DatetimeIndex, *, model: str, engine: str, head: str = "environment") -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for date in dates:
        rows.extend(
            [
                {
                    "trade_date": date,
                    "scope": "instrument",
                    "sector": "chemicals",
                    "instrument": "TA",
                    "head": head,
                    "state": "S0_TrendFriendly",
                    "probability": 0.92,
                    "model_id": f"instrument_ta_{model}",
                    "model": model,
                    "model_role": "primary" if model == "environment_t_hmm" else "benchmark",
                    "engine": engine,
                },
                {
                    "trade_date": date,
                    "scope": "instrument",
                    "sector": "chemicals",
                    "instrument": "TA",
                    "head": head,
                    "state": "S2_CarryFriendly",
                    "probability": 0.08,
                    "model_id": f"instrument_ta_{model}",
                    "model": model,
                    "model_role": "primary" if model == "environment_t_hmm" else "benchmark",
                    "engine": engine,
                },
            ]
        )
    return rows


def _feature_values(dates: pd.DatetimeIndex) -> pd.DataFrame:
    features = {
        "instrument.carry_zscore_60": 1.8,
        "instrument.basis_proxy_zscore_60": 1.4,
        "instrument.vol_adjusted_momentum_60": 0.2,
        "instrument.bollinger_reversal_20": -0.1,
    }
    return pd.DataFrame(
        [
            {
                "trade_date": date,
                "scope": "instrument",
                "sector": "chemicals",
                "instrument": "TA",
                "head": "environment",
                "feature_name": feature,
                "value": value,
            }
            for date in dates
            for feature, value in features.items()
        ]
    )


def _feature_selection() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "instrument": "TA",
                "head": "environment",
                "feature_name": "instrument.carry_zscore_60",
                "feature_group": "instrument_carry",
                "selected": True,
                "rank": 1,
            },
            {
                "instrument": "TA",
                "head": "environment",
                "feature_name": "instrument.basis_proxy_zscore_60",
                "feature_group": "instrument_basis_proxy",
                "selected": True,
                "rank": 2,
            },
            {
                "instrument": "TA",
                "head": "environment",
                "feature_name": "instrument.vol_adjusted_momentum_60",
                "feature_group": "instrument_trend",
                "selected": False,
                "rank": pd.NA,
            },
            {
                "instrument": "TA",
                "head": "environment",
                "feature_name": "instrument.bollinger_reversal_20",
                "feature_group": "instrument_reversal",
                "selected": False,
                "rank": pd.NA,
            },
        ]
    )


def _state_profile() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "instrument": "TA",
                "sector": "chemicals",
                "head": "environment",
                "engine": engine,
                "existing_label": "S0_TrendFriendly",
                "state_profile_obs": 4,
                "state_profile_share": 1.0,
                "state_profile_mean_probability": 0.92,
            }
            for engine in ["t_hmm", "t_mixture"]
        ]
    )


def test_semantic_label_rules_are_signed_and_feature_driven() -> None:
    assert semantic_family("instrument.carry_zscore_60", 1.0) == "Carry/Basis Friendly"
    assert semantic_family("instrument.carry_zscore_60", -1.0) == "Carry Drag / Contango Pressure"
    assert semantic_family("instrument.contango_pressure", 1.0) == "Carry Drag / Contango Pressure"
    assert semantic_family("instrument.vol_adjusted_momentum_60", 1.0) == "Trend Following"
    assert semantic_family("instrument.bollinger_reversal_20", 1.0) == "Choppy / Mean-Reverting"
    assert semantic_family("instrument.volume_stress_20", 1.0) == "Stress / Liquidity Pressure"

    drivers = pd.DataFrame(
        [
            {"feature_name": "instrument.carry_zscore_60", "mean_scaled_value": 1.8},
            {"feature_name": "instrument.basis_proxy_zscore_60", "mean_scaled_value": 1.4},
            {"feature_name": "instrument.vol_adjusted_momentum_60", "mean_scaled_value": 0.2},
        ]
    )
    drivers["abs_mean_scaled_value"] = drivers["mean_scaled_value"].abs()
    drivers["semantic_family"] = [
        semantic_family(feature, value)
        for feature, value in zip(drivers["feature_name"], drivers["mean_scaled_value"], strict=False)
    ]

    label, share = suggest_state_label(drivers)

    assert label == "Carry/Basis Friendly"
    assert share > 0.85


def test_driver_profile_and_audit_do_not_treat_existing_labels_as_truth() -> None:
    dates = pd.date_range("2024-01-02", periods=4, freq="B")
    probabilities = pd.DataFrame(
        _probability_rows(dates, model="environment_t_hmm", engine="t_hmm")
        + _probability_rows(dates, model="environment_t_mixture", engine="t_mixture")
    )
    dominant = dominant_states(probabilities)

    driver_profile = build_state_driver_profile(dominant, _feature_values(dates), _feature_selection())
    label_audit, disagreement = build_label_audit(driver_profile, dominant, _state_profile())

    assert set(STATE_DRIVER_COLUMNS).issubset(driver_profile.columns)
    assert set(LABEL_AUDIT_COLUMNS).issubset(label_audit.columns)
    assert set(MODEL_DISAGREEMENT_COLUMNS).issubset(disagreement.columns)
    assert not driver_profile.empty
    assert not label_audit.empty
    assert not disagreement.empty

    row = label_audit[
        label_audit["model"].eq("environment_t_hmm") & label_audit["state"].eq("S0_TrendFriendly")
    ].iloc[0]
    assert row["neutral_state"] == "TA Env A"
    assert row["existing_label"] == "S0_TrendFriendly"
    assert row["suggested_label"] == "Carry/Basis Friendly"
    assert row["label_support_status"] == "contradicted"
    assert row["label_confidence"] == "low"
    assert "existing_label_contradicted_by_drivers" in row["conflict_warnings"]
    assert disagreement["semantic_group_match_rate"].iloc[0] == 1.0


def test_stage4c_interpretation_artifact_contract_and_plot(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    dates = pd.date_range("2024-01-02", periods=4, freq="B")
    stage4c_dir = tmp_path / "outputs" / "stage4c_instrument_regime"
    stage1_dir = tmp_path / "outputs" / "stage1_tradable_futures_panel"
    stage4c_dir.mkdir(parents=True)
    stage1_dir.mkdir(parents=True)

    primary = pd.DataFrame(_probability_rows(dates, model="environment_t_hmm", engine="t_hmm")).drop(
        columns=["model", "model_role", "engine"]
    )
    benchmark = pd.DataFrame(
        _probability_rows(dates, model="environment_t_mixture", engine="t_mixture", head="environment_benchmark")
    ).drop(columns=["model", "model_role", "engine"])
    primary.to_parquet(stage4c_dir / "instrument_environment_probabilities.parquet", index=False)
    benchmark.to_parquet(stage4c_dir / "instrument_environment_benchmark_probabilities.parquet", index=False)

    timeline = pd.DataFrame(
        [
            {
                "trade_date": date,
                "scope": "instrument",
                "sector": "chemicals",
                "instrument": "TA",
                "head": "environment",
                "engine": "t_hmm",
                "state_id": 0,
                "state": "S0_TrendFriendly",
                "probability": 0.92,
                "model_id": "instrument_ta_environment_t_hmm",
            }
            for date in dates
        ]
    )
    timeline.to_parquet(stage4c_dir / "instrument_environment_timeline.parquet", index=False)
    _feature_values(dates).to_parquet(stage4c_dir / "instrument_environment_feature_matrix_scaled.parquet", index=False)
    _feature_selection().to_csv(stage4c_dir / "instrument_feature_selection_report.csv", index=False)

    profile = pd.DataFrame(
        [
            {
                "scope": "instrument",
                "sector": "chemicals",
                "instrument": "TA",
                "head": "environment",
                "engine": engine,
                "state": 0,
                "economic_label": "S0_TrendFriendly",
                "n_obs": 4,
                "share": 1.0,
                "avg_duration_days": 4.0,
                "median_duration_days": 4.0,
                "self_transition_prob": 1.0,
                "mean_probability": 0.92,
                "profile_score": pd.NA,
                "model_id": f"instrument_ta_environment_{engine}",
            }
            for engine in ["t_hmm", "t_mixture"]
        ]
    )
    profile.to_csv(stage4c_dir / "instrument_state_profile.csv", index=False)
    (stage4c_dir / "instrument_selected_model_params.json").write_text(
        json.dumps({"environment_t_hmm": [{"instrument": "TA"}], "environment_t_mixture": [{"instrument": "TA"}]}),
        encoding="utf-8",
    )

    price = pd.DataFrame(
        [
            {
                "trade_date": date,
                "instrument": "TA",
                "sector": "chemicals",
                "continuous_close": 100.0 + idx,
            }
            for idx, date in enumerate(dates)
        ]
    )
    price.to_parquet(stage1_dir / "research_continuous_panel.parquet", index=False)

    build = build_stage4c_regime_interpretation(project_root=tmp_path)

    required = {
        "instrument_state_driver_profile",
        "instrument_state_label_audit",
        "instrument_model_disagreement",
        "instrument_regime_interpretation_summary",
        "output_file_registry",
    }
    assert required.issubset(build.artifacts)
    for name in required:
        path = build.artifacts[name]
        assert path.exists(), name
        assert path.stat().st_size > 0, name

    plot = stage4c_dir / "interpretation" / "plots" / "TA_regime_interpretation.png"
    assert plot.exists()
    assert plot.stat().st_size > 0
    assert build.tables["instrument_state_label_audit"]["label_support_status"].eq("contradicted").any()
