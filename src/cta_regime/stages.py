"""Executable stage scaffolds for the CTA pipeline."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd

from cta_regime.artifacts import manifest, write_frame
from cta_regime.attribution.reports import (
    build_experiment_comparison_table,
    build_risk_attribution_table,
    build_signal_attribution_table,
)
from cta_regime.backtest.engine import build_empty_daily_returns, build_trade_ledger
from cta_regime.config import StageContext, stage_context
from cta_regime.data.contracts import (
    build_stage0_dataset,
    empty_research_panel,
    empty_tradable_panel,
)
from cta_regime.data.futures_daily import build_stage1_dataset
from cta_regime.diagnostics.stat_tests import build_robustness_table, build_statistical_test_table
from cta_regime.features.regime_features import build_stage3_dataset
from cta_regime.features.signal_sleeves import build_stage2_dataset
from cta_regime.optimizer.risk_model import build_cost_panel, build_covariance_panel, build_margin_panel
from cta_regime.optimizer.solver import build_empty_optimizer_status, build_empty_target_weights
from cta_regime.regime.models import (
    build_stage4_instrument_dataset,
    build_stage4_sector_dataset,
    build_stage4_dataset,
    build_empty_environment_probabilities,
    build_empty_stress_probabilities,
    build_state_profile,
    build_transition_matrix,
)
from cta_regime.regime.interpretation import build_stage4c_regime_interpretation
from cta_regime.signals.allocation import (
    build_alpha_confidence_panel,
    build_alpha_signal_panel,
    build_signal_weight_map,
)


def _finish(ctx: StageContext, artifacts: dict[str, Path], notes: list[str] | None = None) -> dict[str, Path]:
    manifest_path = ctx.write_json(f"{ctx.stage_name}_manifest.json", manifest(ctx.stage_name, artifacts, notes))
    artifacts["manifest"] = manifest_path
    registry_path = ctx.write_registry(artifacts)
    artifacts["registry"] = registry_path
    return artifacts


def run_stage0_contract_master(ctx: StageContext | None = None) -> dict[str, Path]:
    ctx = ctx or stage_context("stage0_contract_master")
    stage0 = build_stage0_dataset(ctx.configs, project_root=ctx.project_root)
    artifacts = {
        "product_master": write_frame(stage0.tables["product_master"], ctx.path("product_master.csv")),
        "contract_master": write_frame(stage0.tables["contract_master"], ctx.path("contract_master.csv")),
        "clean_contract_master": write_frame(stage0.tables["clean_contract_master"], ctx.path("clean_contract_master.csv")),
        "universe_freeze": write_frame(stage0.tables["universe_freeze"], ctx.path("universe_freeze.csv")),
        "fee_rule_history": write_frame(stage0.tables["fee_rule_history"], ctx.path("fee_rule_history.csv")),
        "margin_rule_history": write_frame(stage0.tables["margin_rule_history"], ctx.path("margin_rule_history.csv")),
        "risk_rule_history": write_frame(stage0.tables["risk_rule_history"], ctx.path("risk_rule_history.csv")),
        "trading_calendar": write_frame(stage0.tables["trading_calendar"], ctx.path("trading_calendar.csv")),
        "trading_sessions": write_frame(stage0.tables["trading_sessions"], ctx.path("trading_sessions.csv")),
        "roll_audit": write_frame(stage0.tables["roll_rule_audit"], ctx.path("roll_rule_audit.csv")),
        "data_source_registry": write_frame(stage0.tables["data_source_registry"], ctx.path("data_source_registry.csv")),
        "raw_source_audit": write_frame(stage0.tables["raw_source_audit"], ctx.path("raw_source_audit.csv")),
        "universe_snapshot": ctx.write_json("universe_snapshot.json", ctx.configs["universe"]),
        "roll_rule_snapshot": ctx.write_json("roll_rule_snapshot.json", ctx.configs["roll_rules"]),
        "raw_source_files": ctx.write_json("raw_source_files.json", {name: str(path) for name, path in stage0.raw_files.items()}),
    }
    return _finish(ctx, artifacts, stage0.notes)


def run_stage1_tradable_futures_panel(ctx: StageContext | None = None) -> dict[str, Path]:
    ctx = ctx or stage_context("stage1_tradable_futures_panel")
    stage1 = build_stage1_dataset(ctx.configs, project_root=ctx.project_root)
    artifacts = {
        "tradable_contract_panel": write_frame(stage1.tables["tradable_contract_panel"], ctx.path("tradable_contract_panel.parquet")),
        "research_continuous_panel": write_frame(stage1.tables["research_continuous_panel"], ctx.path("research_continuous_panel.parquet")),
        "roll_execution_calendar": write_frame(stage1.tables["roll_execution_calendar"], ctx.path("roll_execution_calendar.csv")),
        "data_quality_report": write_frame(stage1.tables["data_quality_report"], ctx.path("data_quality_report.csv")),
        "daily_source_audit": write_frame(stage1.tables["daily_source_audit"], ctx.path("daily_source_audit.csv")),
        "raw_source_files": ctx.write_json("raw_source_files.json", {name: str(path) for name, path in stage1.raw_files.items()}),
    }
    return _finish(ctx, artifacts, stage1.notes)


def run_stage2_signal_sleeves(ctx: StageContext | None = None) -> dict[str, Path]:
    ctx = ctx or stage_context("stage2_signal_sleeves")
    stage2 = build_stage2_dataset(ctx.configs, project_root=ctx.project_root)
    artifacts = {
        "signal_sleeves": write_frame(stage2.tables["signal_sleeves"], ctx.path("signal_sleeves.parquet")),
        "signal_metadata": write_frame(stage2.tables["signal_metadata"], ctx.path("signal_metadata.csv")),
        "signal_quality_report": write_frame(stage2.tables["signal_quality_report"], ctx.path("signal_quality_report.csv")),
    }
    return _finish(ctx, artifacts, stage2.notes)


def run_stage3_regime_features(ctx: StageContext | None = None) -> dict[str, Path]:
    ctx = ctx or stage_context("stage3_regime_features")
    stage3 = build_stage3_dataset(ctx.configs, project_root=ctx.project_root)
    artifacts = {
        "regime_feature_panel": write_frame(stage3.tables["regime_feature_panel"], ctx.path("regime_feature_panel.parquet")),
        "regime_feature_metadata": write_frame(stage3.tables["regime_feature_metadata"], ctx.path("regime_feature_metadata.csv")),
        "regime_feature_quality_report": write_frame(
            stage3.tables["regime_feature_quality_report"],
            ctx.path("regime_feature_quality_report.csv"),
        ),
    }
    return _finish(ctx, artifacts, stage3.notes)


def run_stage4_regime_models(ctx: StageContext | None = None) -> dict[str, Path]:
    ctx = ctx or stage_context("stage4_regime_models")
    stage4 = build_stage4_dataset(ctx.configs, project_root=ctx.project_root)
    artifacts = {
        "regime_feature_matrix_raw": write_frame(stage4.tables["regime_feature_matrix_raw"], ctx.path("regime_feature_matrix_raw.parquet")),
        "environment_feature_matrix_scaled": write_frame(
            stage4.tables["environment_feature_matrix_scaled"],
            ctx.path("environment_feature_matrix_scaled.parquet"),
        ),
        "stress_feature_matrix_scaled": write_frame(stage4.tables["stress_feature_matrix_scaled"], ctx.path("stress_feature_matrix_scaled.parquet")),
        "environment_regime_probabilities": write_frame(
            stage4.tables["environment_regime_probabilities"],
            ctx.path("environment_regime_probabilities.parquet"),
        ),
        "environment_benchmark_probabilities": write_frame(
            stage4.tables["environment_benchmark_probabilities"],
            ctx.path("environment_benchmark_probabilities.parquet"),
        ),
        "stress_overlay_probabilities": write_frame(stage4.tables["stress_overlay_probabilities"], ctx.path("stress_overlay_probabilities.parquet")),
        "stress_t_hmm_benchmark_probabilities": write_frame(
            stage4.tables["stress_t_hmm_benchmark_probabilities"],
            ctx.path("stress_t_hmm_benchmark_probabilities.parquet"),
        ),
        "stress_t_mixture_benchmark_probabilities": write_frame(
            stage4.tables["stress_t_mixture_benchmark_probabilities"],
            ctx.path("stress_t_mixture_benchmark_probabilities.parquet"),
        ),
        "environment_regime_timeline": write_frame(stage4.tables["environment_regime_timeline"], ctx.path("environment_regime_timeline.parquet")),
        "stress_regime_timeline": write_frame(stage4.tables["stress_regime_timeline"], ctx.path("stress_regime_timeline.parquet")),
        "state_profile": write_frame(stage4.tables["state_profile"], ctx.path("state_profile.csv")),
        "transition_matrix": write_frame(stage4.tables["transition_matrix"], ctx.path("transition_matrix.csv")),
        "model_selection_report": write_frame(stage4.tables["model_selection_report"], ctx.path("model_selection_report.csv")),
        "garch_fit_summary": write_frame(stage4.tables["garch_fit_summary"], ctx.path("garch_fit_summary.csv")),
        "garch_conditional_volatility": write_frame(
            stage4.tables["garch_conditional_volatility"],
            ctx.path("garch_conditional_volatility.parquet"),
        ),
        "garch_residuals": write_frame(stage4.tables["garch_residuals"], ctx.path("garch_residuals.parquet")),
        "garch_standardized_residuals": write_frame(
            stage4.tables["garch_standardized_residuals"],
            ctx.path("garch_standardized_residuals.parquet"),
        ),
        "residualisation_diagnostics": write_frame(
            stage4.tables["residualisation_diagnostics"],
            ctx.path("residualisation_diagnostics.csv"),
        ),
        "residualisation_coefficients": write_frame(
            stage4.tables["residualisation_coefficients"],
            ctx.path("residualisation_coefficients.csv"),
        ),
        "scaling_quality_report": write_frame(stage4.tables["scaling_quality_report"], ctx.path("scaling_quality_report.csv")),
        "regime_model_audit": write_frame(stage4.tables["regime_model_audit"], ctx.path("regime_model_audit.csv")),
        "selected_model_params": ctx.write_json("selected_model_params.json", stage4.json_payloads.get("selected_model_params", {})),
        "regime_diagnostics": ctx.write_markdown("regime_diagnostics.md", stage4.markdown.get("regime_diagnostics", "")),
    }
    return _finish(ctx, artifacts, stage4.notes)


def run_stage4b_sector_regime(ctx: StageContext | None = None) -> dict[str, Path]:
    ctx = ctx or stage_context("stage4b_sector_regime")
    stage4 = build_stage4_sector_dataset(ctx.configs, project_root=ctx.project_root)
    artifacts = {
        "sector_environment_probabilities": write_frame(
            stage4.tables["environment_probabilities"],
            ctx.path("sector_environment_probabilities.parquet"),
        ),
        "sector_environment_benchmark_probabilities": write_frame(
            stage4.tables["environment_benchmark_probabilities"],
            ctx.path("sector_environment_benchmark_probabilities.parquet"),
        ),
        "sector_stress_probabilities": write_frame(
            stage4.tables["stress_probabilities"],
            ctx.path("sector_stress_probabilities.parquet"),
        ),
        "sector_stress_t_hmm_benchmark_probabilities": write_frame(
            stage4.tables["stress_t_hmm_benchmark_probabilities"],
            ctx.path("sector_stress_t_hmm_benchmark_probabilities.parquet"),
        ),
        "sector_stress_t_mixture_benchmark_probabilities": write_frame(
            stage4.tables["stress_t_mixture_benchmark_probabilities"],
            ctx.path("sector_stress_t_mixture_benchmark_probabilities.parquet"),
        ),
        "sector_environment_timeline": write_frame(
            stage4.tables["environment_timeline"],
            ctx.path("sector_environment_timeline.parquet"),
        ),
        "sector_environment_raw_timeline": write_frame(
            stage4.tables.get("environment_raw_timeline", pd.DataFrame()),
            ctx.path("sector_environment_raw_timeline.parquet"),
        ),
        "sector_environment_stability_report": write_frame(
            stage4.tables.get("environment_stability_report", pd.DataFrame()),
            ctx.path("sector_environment_stability_report.csv"),
        ),
        "sector_environment_feature_role_report": write_frame(
            stage4.tables.get("feature_role_report", pd.DataFrame()),
            ctx.path("sector_environment_feature_role_report.csv"),
        ),
        "sector_environment_v1_v2_comparison": write_frame(
            stage4.tables.get("environment_v1_v2_comparison", pd.DataFrame()),
            ctx.path("sector_environment_v1_v2_comparison.csv"),
        ),
        "sector_stress_timeline": write_frame(
            stage4.tables["stress_timeline"],
            ctx.path("sector_stress_timeline.parquet"),
        ),
        "sector_state_profile": write_frame(stage4.tables["state_profile"], ctx.path("sector_state_profile.csv")),
        "sector_model_selection_report": write_frame(
            stage4.tables["model_selection_report"],
            ctx.path("sector_model_selection_report.csv"),
        ),
        "sector_regime_model_audit": write_frame(
            stage4.tables["regime_model_audit"],
            ctx.path("sector_regime_model_audit.csv"),
        ),
        "sector_environment_feature_matrix_scaled": write_frame(
            stage4.tables["environment_feature_matrix_scaled"],
            ctx.path("sector_environment_feature_matrix_scaled.parquet"),
        ),
        "sector_stress_feature_matrix_scaled": write_frame(
            stage4.tables["stress_feature_matrix_scaled"],
            ctx.path("sector_stress_feature_matrix_scaled.parquet"),
        ),
        "sector_garch_fit_summary": write_frame(stage4.tables["garch_fit_summary"], ctx.path("sector_garch_fit_summary.csv")),
        "sector_garch_conditional_volatility": write_frame(
            stage4.tables["garch_conditional_volatility"],
            ctx.path("sector_garch_conditional_volatility.parquet"),
        ),
        "sector_garch_residuals": write_frame(stage4.tables["garch_residuals"], ctx.path("sector_garch_residuals.parquet")),
        "sector_garch_standardized_residuals": write_frame(
            stage4.tables["garch_standardized_residuals"],
            ctx.path("sector_garch_standardized_residuals.parquet"),
        ),
        "sector_residualisation_diagnostics": write_frame(
            stage4.tables["residualisation_diagnostics"],
            ctx.path("sector_residualisation_diagnostics.csv"),
        ),
        "sector_residualisation_coefficients": write_frame(
            stage4.tables["residualisation_coefficients"],
            ctx.path("sector_residualisation_coefficients.csv"),
        ),
        "sector_feature_selection_report": write_frame(
            stage4.tables["feature_selection_report"],
            ctx.path("sector_feature_selection_report.csv"),
        ),
        "sector_scaling_quality_report": write_frame(
            stage4.tables["scaling_quality_report"],
            ctx.path("sector_scaling_quality_report.csv"),
        ),
        "sector_selected_model_params": ctx.write_json(
            "sector_selected_model_params.json",
            stage4.json_payloads.get("selected_model_params", {}),
        ),
        "sector_regime_diagnostics": ctx.write_markdown(
            "sector_regime_diagnostics.md",
            stage4.markdown.get("entity_regime_diagnostics", ""),
        ),
    }
    return _finish(ctx, artifacts, stage4.notes)


def run_stage4c_instrument_regime(ctx: StageContext | None = None) -> dict[str, Path]:
    ctx = ctx or stage_context("stage4c_instrument_regime")
    stage4 = build_stage4_instrument_dataset(ctx.configs, project_root=ctx.project_root)
    artifacts = {
        "instrument_environment_probabilities": write_frame(
            stage4.tables["environment_probabilities"],
            ctx.path("instrument_environment_probabilities.parquet"),
        ),
        "instrument_environment_benchmark_probabilities": write_frame(
            stage4.tables["environment_benchmark_probabilities"],
            ctx.path("instrument_environment_benchmark_probabilities.parquet"),
        ),
        "instrument_stress_probabilities": write_frame(
            stage4.tables["stress_probabilities"],
            ctx.path("instrument_stress_probabilities.parquet"),
        ),
        "instrument_stress_t_hmm_benchmark_probabilities": write_frame(
            stage4.tables["stress_t_hmm_benchmark_probabilities"],
            ctx.path("instrument_stress_t_hmm_benchmark_probabilities.parquet"),
        ),
        "instrument_stress_t_mixture_benchmark_probabilities": write_frame(
            stage4.tables["stress_t_mixture_benchmark_probabilities"],
            ctx.path("instrument_stress_t_mixture_benchmark_probabilities.parquet"),
        ),
        "instrument_environment_timeline": write_frame(
            stage4.tables["environment_timeline"],
            ctx.path("instrument_environment_timeline.parquet"),
        ),
        "instrument_environment_raw_timeline": write_frame(
            stage4.tables.get("environment_raw_timeline", pd.DataFrame()),
            ctx.path("instrument_environment_raw_timeline.parquet"),
        ),
        "instrument_environment_stability_report": write_frame(
            stage4.tables.get("environment_stability_report", pd.DataFrame()),
            ctx.path("instrument_environment_stability_report.csv"),
        ),
        "instrument_environment_feature_role_report": write_frame(
            stage4.tables.get("feature_role_report", pd.DataFrame()),
            ctx.path("instrument_environment_feature_role_report.csv"),
        ),
        "instrument_environment_v1_v2_comparison": write_frame(
            stage4.tables.get("environment_v1_v2_comparison", pd.DataFrame()),
            ctx.path("instrument_environment_v1_v2_comparison.csv"),
        ),
        "instrument_stress_timeline": write_frame(
            stage4.tables["stress_timeline"],
            ctx.path("instrument_stress_timeline.parquet"),
        ),
        "instrument_state_profile": write_frame(stage4.tables["state_profile"], ctx.path("instrument_state_profile.csv")),
        "instrument_model_selection_report": write_frame(
            stage4.tables["model_selection_report"],
            ctx.path("instrument_model_selection_report.csv"),
        ),
        "instrument_regime_model_audit": write_frame(
            stage4.tables["regime_model_audit"],
            ctx.path("instrument_regime_model_audit.csv"),
        ),
        "instrument_environment_feature_matrix_scaled": write_frame(
            stage4.tables["environment_feature_matrix_scaled"],
            ctx.path("instrument_environment_feature_matrix_scaled.parquet"),
        ),
        "instrument_stress_feature_matrix_scaled": write_frame(
            stage4.tables["stress_feature_matrix_scaled"],
            ctx.path("instrument_stress_feature_matrix_scaled.parquet"),
        ),
        "instrument_garch_fit_summary": write_frame(stage4.tables["garch_fit_summary"], ctx.path("instrument_garch_fit_summary.csv")),
        "instrument_garch_conditional_volatility": write_frame(
            stage4.tables["garch_conditional_volatility"],
            ctx.path("instrument_garch_conditional_volatility.parquet"),
        ),
        "instrument_garch_residuals": write_frame(stage4.tables["garch_residuals"], ctx.path("instrument_garch_residuals.parquet")),
        "instrument_garch_standardized_residuals": write_frame(
            stage4.tables["garch_standardized_residuals"],
            ctx.path("instrument_garch_standardized_residuals.parquet"),
        ),
        "instrument_residualisation_diagnostics": write_frame(
            stage4.tables["residualisation_diagnostics"],
            ctx.path("instrument_residualisation_diagnostics.csv"),
        ),
        "instrument_residualisation_coefficients": write_frame(
            stage4.tables["residualisation_coefficients"],
            ctx.path("instrument_residualisation_coefficients.csv"),
        ),
        "instrument_feature_selection_report": write_frame(
            stage4.tables["feature_selection_report"],
            ctx.path("instrument_feature_selection_report.csv"),
        ),
        "instrument_scaling_quality_report": write_frame(
            stage4.tables["scaling_quality_report"],
            ctx.path("instrument_scaling_quality_report.csv"),
        ),
        "instrument_selected_model_params": ctx.write_json(
            "instrument_selected_model_params.json",
            stage4.json_payloads.get("selected_model_params", {}),
        ),
        "instrument_regime_diagnostics": ctx.write_markdown(
            "instrument_regime_diagnostics.md",
            stage4.markdown.get("entity_regime_diagnostics", ""),
        ),
    }
    return _finish(ctx, artifacts, stage4.notes)


def run_stage4c_regime_interpretation(ctx: StageContext | None = None) -> dict[str, Path]:
    ctx = ctx or stage_context("stage4c_regime_interpretation")
    build = build_stage4c_regime_interpretation(project_root=ctx.project_root)
    return build.artifacts


def run_stage5_signal_attribution(ctx: StageContext | None = None) -> dict[str, Path]:
    ctx = ctx or stage_context("stage5_signal_attribution")
    artifacts = {
        "conditional_signal_performance": write_frame(build_signal_attribution_table(), ctx.path("conditional_signal_performance.csv")),
        "signal_state_tests": write_frame(build_statistical_test_table(), ctx.path("signal_state_tests.csv")),
        "signal_decay": write_frame(
            build_signal_attribution_table().loc[:, ["sleeve", "state", "horizon", "conditional_ic"]],
            ctx.path("signal_decay.csv"),
        ),
    }
    return _finish(ctx, artifacts, ["This stage is the H1 gate: do not continue claiming Stage A value if conditional separation fails."])


def run_stage6_dynamic_signal_allocation(ctx: StageContext | None = None) -> dict[str, Path]:
    ctx = ctx or stage_context("stage6_dynamic_signal_allocation")
    artifacts = {
        "signal_weight_map": write_frame(
            build_signal_weight_map(ctx.configs["signal_allocation"], ctx.configs["regime_model"]),
            ctx.path("signal_weight_map.csv"),
        ),
        "dynamic_alpha_signal": write_frame(build_alpha_signal_panel(), ctx.path("dynamic_alpha_signal.parquet")),
        "alpha_confidence": write_frame(build_alpha_confidence_panel(), ctx.path("alpha_confidence.csv")),
    }
    return _finish(ctx, artifacts, ["Stage A outputs alpha confidence, not final portfolio risk budgets."])


def run_stage7_risk_model(ctx: StageContext | None = None) -> dict[str, Path]:
    ctx = ctx or stage_context("stage7_risk_model")
    artifacts = {
        "rolling_covariance_panel": write_frame(build_covariance_panel(), ctx.path("rolling_covariance_panel.parquet")),
        "stress_covariance_panel": write_frame(build_covariance_panel(), ctx.path("stress_covariance_panel.parquet")),
        "margin_panel": write_frame(build_margin_panel(), ctx.path("margin_panel.csv")),
        "cost_panel": write_frame(build_cost_panel(), ctx.path("cost_panel.csv")),
        "risk_model_diagnostics": write_frame(build_risk_attribution_table(), ctx.path("risk_model_diagnostics.csv")),
    }
    return _finish(ctx, artifacts, ["Risk inputs must use as-of data only and support stress covariance shrinkage."])


def run_stage8_optimizer_backtest(ctx: StageContext | None = None) -> dict[str, Path]:
    ctx = ctx or stage_context("stage8_optimizer_backtest")
    artifacts = {
        "target_weights": write_frame(build_empty_target_weights(), ctx.path("target_weights.parquet")),
        "optimizer_status": write_frame(build_empty_optimizer_status(), ctx.path("optimizer_status.csv")),
        "trade_ledger": write_frame(build_trade_ledger(), ctx.path("trade_ledger.csv")),
        "strategy_daily_returns": write_frame(build_empty_daily_returns(), ctx.path("strategy_daily_returns.csv")),
    }
    return _finish(ctx, artifacts, ["Stage B converts alpha into legal futures positions after margin, liquidity, and rounding checks."])


def run_stage9_ablation_robustness(ctx: StageContext | None = None) -> dict[str, Path]:
    ctx = ctx or stage_context("stage9_ablation_robustness")
    artifacts = {
        "experiment_comparison": write_frame(build_experiment_comparison_table(), ctx.path("experiment_comparison.csv")),
        "ablation_results": write_frame(build_robustness_table(), ctx.path("ablation_results.csv")),
        "robustness_results": write_frame(build_robustness_table(), ctx.path("robustness_results.csv")),
        "statistical_tests": write_frame(build_statistical_test_table(), ctx.path("statistical_tests.csv")),
    }
    return _finish(ctx, artifacts, ["Compare E0/E1/E2/E3/E4 before making any full-pipeline claim."])


def run_stage10_report(ctx: StageContext | None = None) -> dict[str, Path]:
    ctx = ctx or stage_context("stage10_report")
    outline = """# Final Report Outline

1. Research question and no-lookahead protocol
2. Contract universe, roll rules, and data quality
3. Regime model diagnostics
4. Conditional signal attribution
5. Stage A dynamic signal allocation
6. Stage B dynamic risk optimizer
7. E0-E4 experiment comparison
8. Robustness, cost pressure, and crisis subsamples
9. Failure diagnostics and production caveats
"""
    artifacts = {
        "final_report_outline": ctx.write_markdown("final_report_outline.md", outline),
        "delivery_manifest": write_frame(build_experiment_comparison_table(), ctx.path("delivery_manifest.csv")),
    }
    return _finish(ctx, artifacts, ["Report should include failed hypotheses and not only best NAV curves."])


STAGE_RUNNERS: dict[str, Callable[[StageContext | None], dict[str, Path]]] = {
    "stage0_contract_master": run_stage0_contract_master,
    "stage1_tradable_futures_panel": run_stage1_tradable_futures_panel,
    "stage2_signal_sleeves": run_stage2_signal_sleeves,
    "stage3_regime_features": run_stage3_regime_features,
    "stage4_regime_models": run_stage4_regime_models,
    "stage4b_sector_regime": run_stage4b_sector_regime,
    "stage4c_instrument_regime": run_stage4c_instrument_regime,
    "stage4c_regime_interpretation": run_stage4c_regime_interpretation,
    "stage5_signal_attribution": run_stage5_signal_attribution,
    "stage6_dynamic_signal_allocation": run_stage6_dynamic_signal_allocation,
    "stage7_risk_model": run_stage7_risk_model,
    "stage8_optimizer_backtest": run_stage8_optimizer_backtest,
    "stage9_ablation_robustness": run_stage9_ablation_robustness,
    "stage10_report": run_stage10_report,
}


def run_stage(stage_name: str) -> dict[str, Path]:
    try:
        runner = STAGE_RUNNERS[stage_name]
    except KeyError as exc:
        raise KeyError(f"Unknown stage: {stage_name}") from exc
    return runner(stage_context(stage_name))
