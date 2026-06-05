"""Stage4 regime models for the CTA pipeline.

This module implements a CTA daily upgrade of the regime_v5 workflow:

- preprocessing: GARCH shock extraction, residualisation, robust scaling
- environment head: Student-t HMM primary, Student-t mixture benchmark
- stress head: rolling Wasserstein distance primary, stress T-HMM / t-mixture benchmarks
- protocol: expanding OOS refits and filtered probabilities only
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import json
import math
import sys
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.stats import wasserstein_distance
from sklearn.cluster import KMeans

from cta_regime.artifacts import empty_frame
from cta_regime.schemas import REGIME_PROBABILITY_COLUMNS


def _stage4_log(message: str, cfg: dict[str, Any]) -> None:
    if bool(cfg.get("stage4", {}).get("verbose", True)):
        print(f"[Stage4] {message}", flush=True)


def _fast_logsumexp(values: np.ndarray, axis: int | None = None) -> np.ndarray | float:
    arr = np.asarray(values, dtype="float64")
    if axis is None:
        max_value = float(np.max(arr))
        return max_value + float(np.log(np.exp(arr - max_value).sum()))
    max_value = np.max(arr, axis=axis, keepdims=True)
    summed = np.exp(arr - max_value).sum(axis=axis, keepdims=True)
    return np.squeeze(max_value + np.log(summed), axis=axis)


STATE_PROFILE_COLUMNS = [
    "head",
    "engine",
    "state",
    "economic_label",
    "n_obs",
    "share",
    "avg_duration_days",
    "median_duration_days",
    "self_transition_prob",
    "mean_probability",
    "profile_score",
    "model_id",
    "target_min_avg_duration_days",
    "stability_status",
    "passes_stability_gate",
]

MODEL_SELECTION_COLUMNS = [
    "head",
    "engine",
    "run_id",
    "k",
    "df",
    "seed",
    "window",
    "loglik",
    "aic",
    "bic",
    "selection_score",
    "min_state_share",
    "max_state_share",
    "avg_confidence",
    "avg_duration_days",
    "median_duration_days",
    "min_self_transition_prob",
    "target_min_avg_duration_days",
    "stability_status",
    "stability_penalty",
    "feature_role_fast_share",
    "sticky",
    "selected",
    "notes",
]

REGIME_AUDIT_COLUMNS = [
    "trade_date",
    "head",
    "engine",
    "model_id",
    "fit_start",
    "fit_end",
    "prediction_start",
    "prediction_end",
    "is_oos",
    "is_filtered",
    "n_train",
    "n_features",
    "status",
    "notes",
]

ENTITY_PROBABILITY_COLUMNS = [
    "trade_date",
    "scope",
    "sector",
    "instrument",
    "head",
    "state",
    "probability",
    "is_filtered",
    "model_id",
]

ENTITY_TIMELINE_COLUMNS = [
    "trade_date",
    "scope",
    "sector",
    "instrument",
    "head",
    "engine",
    "state_id",
    "state",
    "probability",
    "model_id",
]

ENTITY_AUDIT_COLUMNS = [
    "trade_date",
    "scope",
    "sector",
    "instrument",
    *REGIME_AUDIT_COLUMNS[1:],
]

ENTITY_MODEL_SELECTION_COLUMNS = [
    "scope",
    "sector",
    "instrument",
    *MODEL_SELECTION_COLUMNS,
]

ENTITY_STATE_PROFILE_COLUMNS = [
    "scope",
    "sector",
    "instrument",
    *STATE_PROFILE_COLUMNS,
]

ENTITY_FEATURE_SELECTION_COLUMNS = [
    "scope",
    "sector",
    "instrument",
    "head",
    "feature_name",
    "feature_group",
    "coverage",
    "std",
    "feature_role",
    "exclusion_reason",
    "selected",
    "rank",
]

ENTITY_ENVIRONMENT_STABILITY_COLUMNS = [
    "scope",
    "sector",
    "instrument",
    "target_min_avg_duration_days",
    "min_dwell_days",
    "stability_status",
    "passes_stability_gate",
    "state_count",
    "min_state_share",
    "max_state_share",
    "min_avg_duration_days",
    "min_median_duration_days",
    "min_self_transition_prob",
    "raw_switch_count",
    "raw_avg_run_days",
    "stabilized_switch_count",
    "stabilized_avg_run_days",
    "feature_role_fast_share",
]

ENTITY_ENVIRONMENT_COMPARISON_COLUMNS = [
    "scope",
    "sector",
    "instrument",
    "previous_available",
    "v1_switch_count",
    "v1_avg_run_days",
    "v1_state_count",
    "v2_switch_count",
    "v2_avg_run_days",
    "v2_state_count",
    "target_min_avg_duration_days",
    "stability_status",
]

ENTITY_FEATURE_VALUE_COLUMNS = [
    "trade_date",
    "scope",
    "sector",
    "instrument",
    "head",
    "feature_name",
    "value",
]


@dataclass(frozen=True)
class Stage4Build:
    tables: dict[str, pd.DataFrame]
    json_payloads: dict[str, dict[str, Any]]
    markdown: dict[str, str]
    notes: list[str]


@dataclass
class StudentTMixtureResult:
    k: int
    df: float
    seed: int
    converged: bool
    n_iter: int
    loglik: float
    weights: np.ndarray
    means: np.ndarray
    variances: np.ndarray
    posterior: np.ndarray


@dataclass
class StudentTHMMResult:
    k: int
    df: float
    seed: int
    converged: bool
    n_iter: int
    loglik: float
    initial: np.ndarray
    transition: np.ndarray
    means: np.ndarray
    variances: np.ndarray
    posterior: np.ndarray
    filtered: np.ndarray


def _project_deps_path(project_root: Path) -> Path:
    return project_root / ".deps"


def _ensure_local_deps(project_root: Path) -> None:
    deps = _project_deps_path(project_root)
    if deps.exists() and str(deps) not in sys.path:
        sys.path.append(str(deps))


def _load_stage3_table(project_root: Path, name: str) -> pd.DataFrame:
    base = project_root / "outputs" / "stage3_regime_features" / name
    parquet_path = base.with_suffix(".parquet")
    csv_path = base.with_suffix(".csv")
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    if csv_path.exists():
        return pd.read_csv(csv_path)
    return pd.DataFrame()


def _feature_matrix(feature_panel: pd.DataFrame) -> pd.DataFrame:
    if feature_panel.empty:
        return pd.DataFrame()
    panel = feature_panel.copy()
    if "scope" in panel.columns:
        panel = panel[panel["scope"].astype(str).isin(["global", "sector", "universe", "stress"])]
    if "instrument" in panel.columns:
        panel = panel[panel["instrument"].isna()]
    panel["trade_date"] = pd.to_datetime(panel["trade_date"], errors="coerce")
    panel["feature_value"] = pd.to_numeric(panel["feature_value"], errors="coerce")
    matrix = panel.pivot_table(index="trade_date", columns="feature_name", values="feature_value", aggfunc="last")
    matrix = matrix.sort_index()
    matrix.index.name = "trade_date"
    return matrix


def _feature_groups(feature_panel: pd.DataFrame) -> dict[str, str]:
    if feature_panel.empty:
        return {}
    panel = feature_panel.copy()
    if "scope" in panel.columns:
        panel = panel[panel["scope"].astype(str).isin(["global", "sector", "universe", "stress"])]
    if "instrument" in panel.columns:
        panel = panel[panel["instrument"].isna()]
    return (
        panel.loc[:, ["feature_name", "feature_group"]]
        .drop_duplicates("feature_name", keep="last")
        .set_index("feature_name")["feature_group"]
        .astype(str)
        .to_dict()
    )


def _select_features(matrix: pd.DataFrame, groups: dict[str, str], cfg: dict[str, Any], head: str) -> list[str]:
    stage4_cfg = cfg.get("stage4", {})
    if head == "environment":
        allowed_groups = set(
            stage4_cfg.get(
                "environment_feature_groups",
                [
                    "trend",
                    "volatility",
                    "correlation",
                    "dispersion",
                    "carry_environment",
                    "choppiness",
                    "sector_trend",
                    "sector_volatility",
                    "sector_carry",
                    "sector_choppiness",
                ],
            )
        )
        exclude_prefixes = ("stress.",)
    else:
        allowed_groups = set(stage4_cfg.get("stress_feature_groups", ["stress_overlay", "liquidity", "margin_limit", "correlation", "volatility"]))
        exclude_prefixes = tuple()
    min_coverage = float(stage4_cfg.get("min_feature_coverage", 0.80))
    selected = []
    for feature in matrix.columns:
        group = groups.get(str(feature), "")
        if group not in allowed_groups:
            continue
        if any(str(feature).startswith(prefix) for prefix in exclude_prefixes):
            continue
        if float(matrix[feature].notna().mean()) < min_coverage:
            continue
        selected.append(str(feature))
    max_features = int(stage4_cfg.get(f"{head}_max_features", 36 if head == "environment" else 24))
    if len(selected) <= max_features:
        return selected
    # Prefer broad universe/stress features over many sector variants, then keep high-variance features.
    non_sector = [f for f in selected if not f.startswith("sector.")]
    sector = [f for f in selected if f.startswith("sector.")]
    ordered = non_sector + sector
    variances = matrix[ordered].std(ddof=0).sort_values(ascending=False)
    return [feature for feature in ordered if feature in set(variances.head(max_features).index)]


def _period_ends(index: pd.DatetimeIndex, start_end: pd.Timestamp, frequency: str) -> list[pd.Timestamp]:
    dates = pd.DatetimeIndex(index[index > start_end])
    if dates.empty:
        return []
    if frequency.lower().startswith("m"):
        grouped = pd.Series(dates, index=dates).groupby(dates.to_period("M")).max()
    elif frequency.lower().startswith("q"):
        grouped = pd.Series(dates, index=dates).groupby(dates.to_period("Q")).max()
    else:
        grouped = pd.Series(dates, index=dates).groupby(dates.to_period("Y")).max()
    return [pd.Timestamp(start_end), *[pd.Timestamp(value) for value in grouped.tolist()]]


def _prediction_slices(index: pd.DatetimeIndex, initial_train_end: str, frequency: str) -> list[tuple[pd.Timestamp, pd.DatetimeIndex]]:
    start_end = pd.Timestamp(initial_train_end)
    ends = _period_ends(index, start_end, frequency)
    slices = []
    for pos in range(len(ends) - 1):
        fit_end = ends[pos]
        next_end = ends[pos + 1]
        pred_dates = pd.DatetimeIndex(index[(index > fit_end) & (index <= next_end)])
        if not pred_dates.empty:
            slices.append((fit_end, pred_dates))
    return slices


def _train_pred_fill(matrix: pd.DataFrame, features: list[str], fit_end: pd.Timestamp, pred_dates: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = matrix.loc[matrix.index <= fit_end, features].copy()
    pred = matrix.loc[pred_dates, features].copy()
    med = train.median(skipna=True)
    train = train.ffill().fillna(med).fillna(0.0)
    combined = pd.concat([train.tail(5), pred], axis=0).ffill().fillna(med).fillna(0.0)
    pred = combined.loc[pred_dates]
    return train.astype("float64"), pred.astype("float64")


def _garch_feature_candidates(features: list[str]) -> list[str]:
    keywords = ("momentum", "return", "vol_ratio", "carry_median", "basis", "choppiness", "drawdown", "stress")
    return [feature for feature in features if any(key in feature for key in keywords)]


def _fit_garch_student_t(series: pd.Series, project_root: Path, min_obs: int) -> dict[str, Any] | None:
    clean = series.replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    if clean.shape[0] < min_obs or float(clean.std(ddof=0)) == 0.0:
        return None
    _ensure_local_deps(project_root)
    from arch import arch_model

    y = clean * 100.0
    candidates = [
        ("Constant", {"mean": "Constant"}),
        ("AR(1)", {"mean": "AR", "lags": 1}),
    ]
    fitted = []
    for name, kwargs in candidates:
        try:
            model = arch_model(y, vol="GARCH", p=1, o=0, q=1, dist="StudentsT", rescale=False, **kwargs)
            result = model.fit(update_freq=0, disp="off", show_warning=False)
            fitted.append((name, result))
        except Exception:
            continue
    if not fitted:
        return None
    name, result = min(fitted, key=lambda item: float(item[1].bic))
    sigma = pd.Series(result.conditional_volatility, index=clean.index) / 100.0
    resid = pd.Series(result.resid, index=clean.index) / 100.0
    standardized = (resid / sigma.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)
    params = {str(key): float(value) for key, value in result.params.to_dict().items()}
    return {
        "mean_model": name,
        "result": result,
        "params": params,
        "conditional_vol": sigma,
        "residual": resid,
        "standardized": standardized,
        "bic": float(result.bic),
        "aic": float(result.aic),
        "loglik": float(result.loglikelihood),
        "convergence_flag": int(result.convergence_flag),
    }


def _apply_garch_preprocess(
    train: pd.DataFrame,
    pred: pd.DataFrame,
    features: list[str],
    *,
    project_root: Path,
    cfg: dict[str, Any],
    fit_end: pd.Timestamp,
    head: str,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    stage4_cfg = cfg.get("stage4", {})
    garch_key = "environment_max_garch_features" if head == "environment" else "stress_max_garch_features"
    max_garch_features = int(stage4_cfg.get(garch_key, 4))
    min_obs = int(stage4_cfg.get("garch_min_obs", 252))
    candidates = _garch_feature_candidates(features)[:max_garch_features]
    train_out = train.copy()
    pred_out = pred.copy()
    summary_rows: list[dict[str, Any]] = []
    cond_vol = pd.DataFrame(index=train.index.union(pred.index), columns=candidates, dtype="float64")
    residuals = pd.DataFrame(index=train.index.union(pred.index), columns=candidates, dtype="float64")
    standardized = pd.DataFrame(index=train.index.union(pred.index), columns=candidates, dtype="float64")

    for feature in candidates:
        train_change = train[feature].diff().dropna()
        fitted = _fit_garch_student_t(train_change, project_root=project_root, min_obs=min_obs)
        if fitted is None:
            summary_rows.append(
                {
                    "head": head,
                    "feature": feature,
                    "fit_end": fit_end.date().isoformat(),
                    "status": "fallback_rolling_std",
                    "n_obs": int(train_change.dropna().shape[0]),
                }
            )
            vol = train[feature].diff().rolling(60, min_periods=20).std(ddof=0)
            train_std = train[feature].diff() / vol.replace(0.0, np.nan)
        else:
            idx = fitted["standardized"].index
            train_std = pd.Series(np.nan, index=train.index, dtype="float64")
            train_std.loc[idx] = fitted["standardized"]
            cond_vol.loc[idx, feature] = fitted["conditional_vol"]
            residuals.loc[idx, feature] = fitted["residual"]
            standardized.loc[idx, feature] = fitted["standardized"]
            summary_rows.append(
                {
                    "head": head,
                    "feature": feature,
                    "fit_end": fit_end.date().isoformat(),
                    "status": "ok" if fitted["convergence_flag"] == 0 else "convergence_warning",
                    "mean_model": fitted["mean_model"],
                    "n_obs": int(train_change.dropna().shape[0]),
                    "aic": fitted["aic"],
                    "bic": fitted["bic"],
                    "loglik": fitted["loglik"],
                    "convergence_flag": fitted["convergence_flag"],
                    "alpha": fitted["params"].get("alpha[1]", np.nan),
                    "beta": fitted["params"].get("beta[1]", np.nan),
                    "nu": fitted["params"].get("nu", np.nan),
                }
            )
        # OOS standardization uses only past train scale; no future pred volatility fit.
        scale = train[feature].diff().rolling(60, min_periods=20).std(ddof=0).iloc[-1]
        if not np.isfinite(scale) or scale == 0.0:
            scale = float(train[feature].diff().std(ddof=0)) or 1.0
        pred_std = pred[feature].diff()
        if not pred.empty:
            first_diff = pred[feature].iloc[0] - train[feature].iloc[-1]
            pred_std.iloc[0] = first_diff
        pred_std = pred_std / scale
        train_out[feature] = train_std.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        pred_out[feature] = pred_std.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        standardized.loc[pred.index, feature] = pred_out[feature]
    return train_out, pred_out, summary_rows, cond_vol, residuals, standardized


def _ols_residual_fit(y: pd.Series, x: pd.DataFrame, min_obs: int) -> tuple[np.ndarray | None, dict[str, Any]]:
    frame = pd.concat([y.rename("y"), x], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    if frame.shape[0] < min_obs or x.empty:
        return None, {"n_obs": int(frame.shape[0]), "r_squared": np.nan, "status": "insufficient_obs"}
    yv = frame["y"].to_numpy(dtype="float64")
    xv = frame[x.columns].to_numpy(dtype="float64")
    design = np.column_stack([np.ones(frame.shape[0]), xv])
    beta, *_ = np.linalg.lstsq(design, yv, rcond=None)
    fitted = design @ beta
    sst = float(np.square(yv - yv.mean()).sum())
    sse = float(np.square(yv - fitted).sum())
    return beta, {"n_obs": int(frame.shape[0]), "r_squared": np.nan if sst <= 0 else 1.0 - sse / sst, "status": "ok"}


def _residualize_train_pred(
    train: pd.DataFrame,
    pred: pd.DataFrame,
    head: str,
    min_obs: int = 252,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]], list[dict[str, Any]]]:
    train_out = train.copy()
    pred_out = pred.copy()
    diagnostics: list[dict[str, Any]] = []
    coefficients: list[dict[str, Any]] = []
    anchors_by_feature: dict[str, list[str]] = {}
    for feature in train.columns:
        if feature.startswith("sector.") and ".trend_" in feature and "universe.trend_breadth_60" in train.columns:
            anchors_by_feature[feature] = ["universe.trend_breadth_60"]
        elif feature.startswith("sector.") and ".realized_vol_" in feature and "universe.realized_vol_median_20" in train.columns:
            anchors_by_feature[feature] = ["universe.realized_vol_median_20"]
        elif feature.startswith("sector.") and ".carry_" in feature and "universe.carry_median" in train.columns:
            anchors_by_feature[feature] = ["universe.carry_median"]
        elif feature == "universe.choppiness_20" and "universe.realized_vol_median_20" in train.columns:
            anchors_by_feature[feature] = ["universe.realized_vol_median_20"]
        elif feature == "stress.turnover_collapse_20" and "stress.volume_stress_20" in train.columns:
            anchors_by_feature[feature] = ["stress.volume_stress_20"]

    for feature, anchors in anchors_by_feature.items():
        anchors = [anchor for anchor in anchors if anchor in train.columns]
        if not anchors:
            continue
        beta, diag = _ols_residual_fit(train[feature], train[anchors], min_obs=min_obs)
        diagnostics.append({"head": head, "feature": feature, "anchors": ",".join(anchors), **diag})
        if beta is None:
            continue
        for name, value in zip(["intercept", *anchors], beta):
            coefficients.append({"head": head, "feature": feature, "coefficient": name, "value": float(value)})
        train_design = np.column_stack([np.ones(train.shape[0]), train[anchors].to_numpy(dtype="float64")])
        pred_design = np.column_stack([np.ones(pred.shape[0]), pred[anchors].to_numpy(dtype="float64")])
        train_out[feature] = train[feature].to_numpy(dtype="float64") - train_design @ beta
        pred_out[feature] = pred[feature].to_numpy(dtype="float64") - pred_design @ beta
    return train_out, pred_out, diagnostics, coefficients


def _entity_residual_anchors(feature: str, columns: list[str]) -> list[str]:
    available = [col for col in columns if col != feature]

    def choose(tokens: list[str], limit: int = 2) -> list[str]:
        matches = [col for col in available if any(token in col for token in tokens)]
        return matches[:limit]

    text = feature.lower()
    if any(token in text for token in ["momentum", "trend", "breakout", "ma_cross", "reversal"]):
        return choose(["realized_vol_20", "choppiness_20", "drawdown_pressure_20"])
    if any(token in text for token in ["carry", "basis", "contango", "backwardation"]):
        return choose(["realized_vol_20", "active_next_liquidity_gap", "volume_percentile"])
    if any(token in text for token in ["volume", "oi_", "open_interest", "liquidity", "turnover"]):
        return choose(["realized_vol_20", "volume_percentile", "open_interest_percentile"])
    if any(token in text for token in ["near_limit", "margin", "stress", "drawdown"]):
        return choose(["realized_vol_20", "high_low_range_vol", "choppiness_20"])
    return []


def _residualize_entity_train_pred(
    train: pd.DataFrame,
    pred: pd.DataFrame,
    head: str,
    min_obs: int = 252,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]], list[dict[str, Any]]]:
    train_out = train.copy()
    pred_out = pred.copy()
    diagnostics: list[dict[str, Any]] = []
    coefficients: list[dict[str, Any]] = []
    columns = list(train.columns)
    for feature in columns:
        anchors = [anchor for anchor in _entity_residual_anchors(str(feature), columns) if anchor in train.columns]
        if not anchors:
            continue
        beta, diag = _ols_residual_fit(train[feature], train[anchors], min_obs=min_obs)
        diagnostics.append({"head": head, "feature": feature, "anchors": ",".join(anchors), **diag})
        if beta is None:
            continue
        for name, value in zip(["intercept", *anchors], beta):
            coefficients.append({"head": head, "feature": feature, "coefficient": name, "value": float(value)})
        train_design = np.column_stack([np.ones(train.shape[0]), train[anchors].to_numpy(dtype="float64")])
        pred_design = np.column_stack([np.ones(pred.shape[0]), pred[anchors].to_numpy(dtype="float64")])
        train_out[feature] = train[feature].to_numpy(dtype="float64") - train_design @ beta
        pred_out[feature] = pred[feature].to_numpy(dtype="float64") - pred_design @ beta
    return train_out, pred_out, diagnostics, coefficients


def _robust_scale_train_pred(
    train: pd.DataFrame,
    pred: pd.DataFrame,
    head: str,
    fit_end: pd.Timestamp,
    min_scale: float = 1e-8,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    train_scaled = pd.DataFrame(index=train.index)
    pred_scaled = pd.DataFrame(index=pred.index)
    rows = []
    for feature in train.columns:
        clean = train[feature].replace([np.inf, -np.inf], np.nan).dropna()
        median = float(clean.median()) if not clean.empty else 0.0
        q1 = float(clean.quantile(0.25)) if not clean.empty else np.nan
        q3 = float(clean.quantile(0.75)) if not clean.empty else np.nan
        scale = q3 - q1
        method = "iqr"
        if not np.isfinite(scale) or abs(scale) < min_scale:
            scale = float((clean - median).abs().median()) * 1.4826 if not clean.empty else np.nan
            method = "mad"
        if not np.isfinite(scale) or abs(scale) < min_scale:
            scale = float(clean.std(ddof=0)) if not clean.empty else np.nan
            method = "std"
        if not np.isfinite(scale) or abs(scale) < min_scale:
            scale = 1.0
            method = "unit_fallback"
        train_scaled[feature] = ((train[feature] - median) / scale).clip(-8.0, 8.0)
        pred_scaled[feature] = ((pred[feature] - median) / scale).clip(-8.0, 8.0)
        rows.append(
            {
                "head": head,
                "feature": feature,
                "fit_end": fit_end.date().isoformat(),
                "median": median,
                "scale": float(scale),
                "scale_method": method,
                "n_fit": int(clean.shape[0]),
                "train_missing_rate": float(train[feature].isna().mean()),
            }
        )
    return train_scaled.fillna(0.0), pred_scaled.fillna(0.0), rows


def _log_multivariate_t_diag(x: np.ndarray, means: np.ndarray, variances: np.ndarray, df: float) -> np.ndarray:
    _, p = x.shape
    k = means.shape[0]
    out = np.empty((x.shape[0], k), dtype="float64")
    const = gammaln((df + p) / 2.0) - gammaln(df / 2.0) - 0.5 * p * np.log(df * np.pi)
    variances = np.maximum(variances, 1e-6)
    for j in range(k):
        diff = x - means[j]
        delta = np.sum((diff * diff) / variances[j], axis=1)
        out[:, j] = const - 0.5 * np.sum(np.log(variances[j])) - ((df + p) / 2.0) * np.log1p(delta / df)
    return out


def _initial_labels(x: np.ndarray, k: int, seed: int, *, n_init: int = 1) -> np.ndarray:
    if x.shape[0] <= k:
        return np.arange(x.shape[0]) % k
    return KMeans(n_clusters=k, n_init=max(int(n_init), 1), random_state=seed).fit_predict(x)


def _init_mixture_params(x: np.ndarray, k: int, seed: int, *, n_init: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    labels = _initial_labels(x, k, seed, n_init=n_init)
    n, p = x.shape
    weights = np.empty(k)
    means = np.empty((k, p))
    variances = np.empty((k, p))
    global_var = np.var(x, axis=0) + 1e-5
    rng = np.random.default_rng(seed)
    for state in range(k):
        mask = labels == state
        if not np.any(mask):
            weights[state] = 1.0 / k
            means[state] = x[rng.integers(0, n)]
            variances[state] = global_var
        else:
            weights[state] = float(mask.mean())
            means[state] = x[mask].mean(axis=0)
            variances[state] = np.var(x[mask], axis=0) + 1e-5
    return weights / weights.sum(), means, variances


def fit_student_t_mixture(x: np.ndarray, *, k: int, df: float, seed: int, max_iter: int, tol: float, kmeans_n_init: int = 1) -> StudentTMixtureResult:
    n, p = x.shape
    weights, means, variances = _init_mixture_params(x, k, seed, n_init=kmeans_n_init)
    posterior = np.full((n, k), 1.0 / k)
    prev = -np.inf
    converged = False
    for iteration in range(1, max_iter + 1):
        weighted = _log_multivariate_t_diag(x, means, variances, df) + np.log(np.maximum(weights, 1e-12))
        norm = _fast_logsumexp(weighted, axis=1)
        loglik = float(norm.sum())
        posterior = np.exp(weighted - norm[:, None])
        if np.isfinite(prev) and abs(loglik - prev) < tol * (1.0 + abs(prev)):
            converged = True
            break
        prev = loglik
        for state in range(k):
            diff = x - means[state]
            delta = np.sum((diff * diff) / np.maximum(variances[state], 1e-6), axis=1)
            u = (df + p) / (df + delta)
            tau = posterior[:, state]
            weight_u = tau * u
            denom = max(float(weight_u.sum()), 1e-12)
            means[state] = (weight_u[:, None] * x).sum(axis=0) / denom
            diff_new = x - means[state]
            nk = max(float(tau.sum()), 1e-12)
            variances[state] = np.maximum((weight_u[:, None] * diff_new * diff_new).sum(axis=0) / nk, 1e-5)
            weights[state] = nk / n
        weights = np.maximum(weights, 1e-4)
        weights = weights / weights.sum()
    weighted = _log_multivariate_t_diag(x, means, variances, df) + np.log(np.maximum(weights, 1e-12))
    norm = _fast_logsumexp(weighted, axis=1)
    posterior = np.exp(weighted - norm[:, None])
    return StudentTMixtureResult(k, df, seed, converged, iteration, float(norm.sum()), weights, means, variances, posterior)


def _forward_backward(log_emission: np.ndarray, initial: np.ndarray, transition: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    n, k = log_emission.shape
    log_initial = np.log(np.maximum(initial, 1e-12))
    log_transition = np.log(np.maximum(transition, 1e-12))
    log_alpha = np.empty((n, k), dtype="float64")
    log_beta = np.zeros((n, k), dtype="float64")
    log_alpha[0] = log_initial + log_emission[0]
    norm0 = float(_fast_logsumexp(log_alpha[0]))
    loglik = norm0
    log_alpha[0] -= norm0
    for t in range(1, n):
        log_alpha[t] = log_emission[t] + _fast_logsumexp(log_alpha[t - 1][:, None] + log_transition, axis=0)
        norm_t = float(_fast_logsumexp(log_alpha[t]))
        loglik += norm_t
        log_alpha[t] -= norm_t
    for t in range(n - 2, -1, -1):
        log_beta[t] = _fast_logsumexp(log_transition + log_emission[t + 1][None, :] + log_beta[t + 1][None, :], axis=1)
        log_beta[t] -= _fast_logsumexp(log_beta[t])
    log_gamma = log_alpha + log_beta
    log_gamma -= _fast_logsumexp(log_gamma, axis=1)[:, None]
    gamma = np.exp(log_gamma)
    xi_sum = np.zeros((k, k), dtype="float64")
    for t in range(n - 1):
        value = log_alpha[t][:, None] + log_transition + log_emission[t + 1][None, :] + log_beta[t + 1][None, :]
        value -= _fast_logsumexp(value)
        xi_sum += np.exp(value)
    return gamma, xi_sum, np.exp(log_alpha), loglik


def fit_student_t_hmm(x: np.ndarray, *, k: int, df: float, seed: int, max_iter: int, tol: float, sticky: float, kmeans_n_init: int = 1) -> StudentTHMMResult:
    n, p = x.shape
    labels = _initial_labels(x, k, seed, n_init=kmeans_n_init)
    means = np.vstack([x[labels == state].mean(axis=0) if np.any(labels == state) else x.mean(axis=0) for state in range(k)])
    variances = np.vstack([
        np.var(x[labels == state], axis=0) + 1e-5 if np.any(labels == state) else np.var(x, axis=0) + 1e-5
        for state in range(k)
    ])
    initial = np.bincount(labels[: max(1, min(20, n))], minlength=k).astype("float64") + 1.0
    initial /= initial.sum()
    transition = np.full((k, k), 1.0 + sticky)
    for a, b in zip(labels[:-1], labels[1:]):
        transition[int(a), int(b)] += 1.0
    transition /= transition.sum(axis=1, keepdims=True)
    prev = -np.inf
    converged = False
    posterior = np.full((n, k), 1.0 / k)
    filtered = posterior.copy()
    for iteration in range(1, max_iter + 1):
        log_emission = _log_multivariate_t_diag(x, means, variances, df)
        gamma, xi_sum, filtered, loglik = _forward_backward(log_emission, initial, transition)
        posterior = gamma
        if np.isfinite(prev) and abs(loglik - prev) < tol * (1.0 + abs(prev)):
            converged = True
            break
        prev = loglik
        initial = np.maximum(gamma[0], 1e-6)
        initial /= initial.sum()
        transition = xi_sum + sticky * np.eye(k) + 1e-4
        transition /= transition.sum(axis=1, keepdims=True)
        for state in range(k):
            diff = x - means[state]
            delta = np.sum((diff * diff) / np.maximum(variances[state], 1e-6), axis=1)
            u = (df + p) / (df + delta)
            weight_u = gamma[:, state] * u
            denom = max(float(weight_u.sum()), 1e-12)
            means[state] = (weight_u[:, None] * x).sum(axis=0) / denom
            diff_new = x - means[state]
            nk = max(float(gamma[:, state].sum()), 1e-12)
            variances[state] = np.maximum((weight_u[:, None] * diff_new * diff_new).sum(axis=0) / nk, 1e-5)
    log_emission = _log_multivariate_t_diag(x, means, variances, df)
    posterior, _, filtered, loglik = _forward_backward(log_emission, initial, transition)
    return StudentTHMMResult(k, df, seed, converged, iteration, float(loglik), initial, transition, means, variances, posterior, filtered)


def _filter_hmm_oos(result: StudentTHMMResult, x_pred: np.ndarray) -> np.ndarray:
    if x_pred.size == 0:
        return np.empty((0, result.k), dtype="float64")
    alpha = result.filtered[-1].copy()
    out = []
    log_emission = _log_multivariate_t_diag(x_pred, result.means, result.variances, result.df)
    for t in range(x_pred.shape[0]):
        prior = alpha @ result.transition
        score = np.log(np.maximum(prior, 1e-12)) + log_emission[t]
        score -= _fast_logsumexp(score)
        alpha = np.exp(score)
        out.append(alpha.copy())
    return np.vstack(out)


def _mixture_oos(result: StudentTMixtureResult, x_pred: np.ndarray) -> np.ndarray:
    if x_pred.size == 0:
        return np.empty((0, result.k), dtype="float64")
    weighted = _log_multivariate_t_diag(x_pred, result.means, result.variances, result.df) + np.log(np.maximum(result.weights, 1e-12))
    norm = _fast_logsumexp(weighted, axis=1)
    return np.exp(weighted - norm[:, None])


def _duration_average(labels: np.ndarray) -> float:
    if labels.size == 0:
        return np.nan
    lengths = []
    cur = labels[0]
    run = 1
    for label in labels[1:]:
        if label == cur:
            run += 1
        else:
            lengths.append(run)
            cur = label
            run = 1
    lengths.append(run)
    return float(np.mean(lengths))


def _run_lengths(labels: np.ndarray | pd.Series | list[Any]) -> list[int]:
    values = [value for value in list(labels) if not pd.isna(value)]
    if not values:
        return []
    lengths: list[int] = []
    current = values[0]
    run = 1
    for value in values[1:]:
        if value == current:
            run += 1
        else:
            lengths.append(run)
            current = value
            run = 1
    lengths.append(run)
    return lengths


def _label_transition_self_probs(labels: np.ndarray, state_count: int) -> np.ndarray:
    if labels.size <= 1:
        return np.full(state_count, np.nan)
    counts = np.zeros((state_count, state_count), dtype="float64")
    for a, b in zip(labels[:-1], labels[1:]):
        if 0 <= int(a) < state_count and 0 <= int(b) < state_count:
            counts[int(a), int(b)] += 1.0
    denom = counts.sum(axis=1)
    out = np.full(state_count, np.nan)
    valid = denom > 0
    out[valid] = np.diag(counts)[valid] / denom[valid]
    return out


def _label_sequence_stats(labels: np.ndarray, state_count: int) -> dict[str, float]:
    if labels.size == 0:
        return {"avg_duration_days": np.nan, "median_duration_days": np.nan, "min_self_transition_prob": np.nan}
    lengths = _run_lengths(labels)
    self_probs = _label_transition_self_probs(labels.astype(int), state_count)
    finite_self = self_probs[np.isfinite(self_probs)]
    return {
        "avg_duration_days": float(np.mean(lengths)) if lengths else np.nan,
        "median_duration_days": float(np.median(lengths)) if lengths else np.nan,
        "min_self_transition_prob": float(finite_self.min()) if finite_self.size else np.nan,
    }


def _count_params_t_hmm(k: int, p: int) -> int:
    return (k - 1) + k * (k - 1) + k * p * 2 + 1


def _count_params_t_mixture(k: int, p: int) -> int:
    return (k - 1) + k * p * 2 + 1


def _model_selection_row(
    head: str,
    engine: str,
    run_id: str,
    result: StudentTHMMResult | StudentTMixtureResult,
    x: np.ndarray,
    selected: bool = False,
    *,
    sticky: float | None = None,
) -> dict[str, Any]:
    labels = result.posterior.argmax(axis=1)
    shares = np.bincount(labels, minlength=result.k) / max(len(labels), 1)
    seq_stats = _label_sequence_stats(labels, result.k)
    p = x.shape[1]
    n_params = _count_params_t_hmm(result.k, p) if isinstance(result, StudentTHMMResult) else _count_params_t_mixture(result.k, p)
    aic = 2.0 * n_params - 2.0 * result.loglik
    bic = math.log(max(x.shape[0], 2)) * n_params - 2.0 * result.loglik
    return {
        "head": head,
        "engine": engine,
        "run_id": run_id,
        "k": result.k,
        "df": result.df,
        "seed": result.seed,
        "window": pd.NA,
        "loglik": result.loglik,
        "aic": aic,
        "bic": bic,
        "selection_score": -bic,
        "min_state_share": float(shares.min()),
        "max_state_share": float(shares.max()),
        "avg_confidence": float(result.posterior.max(axis=1).mean()),
        "avg_duration_days": seq_stats["avg_duration_days"],
        "median_duration_days": seq_stats["median_duration_days"],
        "min_self_transition_prob": seq_stats["min_self_transition_prob"],
        "target_min_avg_duration_days": pd.NA,
        "stability_status": pd.NA,
        "stability_penalty": pd.NA,
        "feature_role_fast_share": pd.NA,
        "sticky": sticky if sticky is not None else pd.NA,
        "selected": selected,
        "notes": "filtered_t_hmm" if isinstance(result, StudentTHMMResult) else "student_t_mixture_benchmark",
    }


def _stability_penalty(
    row: dict[str, Any],
    *,
    target_min_avg_duration_days: float,
    min_median_duration_days: float,
    min_self_transition_prob: float,
    min_state_share: float,
    max_state_share: float,
) -> float:
    def value(name: str, fallback: float = 0.0) -> float:
        numeric = pd.to_numeric(pd.Series([row.get(name)]), errors="coerce").iloc[0]
        return float(numeric) if np.isfinite(numeric) else fallback

    avg_duration = value("avg_duration_days")
    median_duration = value("median_duration_days")
    self_transition = value("min_self_transition_prob")
    min_share = value("min_state_share")
    max_share = value("max_state_share")
    penalty = 0.0
    penalty += max(0.0, target_min_avg_duration_days - avg_duration) / max(target_min_avg_duration_days, 1.0)
    penalty += max(0.0, min_median_duration_days - median_duration) / max(min_median_duration_days, 1.0)
    penalty += max(0.0, min_self_transition_prob - self_transition) / max(min_self_transition_prob, 1e-6)
    penalty += max(0.0, min_state_share - min_share) / max(min_state_share, 1e-6)
    penalty += max(0.0, max_share - max_state_share) / max(1.0 - max_state_share, 1e-6)
    return float(penalty)


def _passes_stability_gate(
    row: dict[str, Any],
    *,
    target_min_avg_duration_days: float,
    min_median_duration_days: float,
    min_self_transition_prob: float,
    min_state_share: float,
    max_state_share: float,
) -> bool:
    return (
        float(row.get("avg_duration_days", 0.0)) >= target_min_avg_duration_days
        and float(row.get("median_duration_days", 0.0)) >= min_median_duration_days
        and float(row.get("min_self_transition_prob", 0.0)) >= min_self_transition_prob
        and float(row.get("min_state_share", 0.0)) >= min_state_share
        and float(row.get("max_state_share", 1.0)) <= max_state_share
    )


def _choose_t_model_candidate(
    results: list[tuple[str, Any, dict[str, Any]]],
    *,
    min_share: float,
    max_share: float,
    target_min_avg_duration_days: float | None = None,
    min_median_duration_days: float | None = None,
    min_self_transition_prob: float | None = None,
    feature_role_fast_share: float | None = None,
) -> tuple[Any, list[dict[str, Any]]]:
    if not results:
        raise ValueError("No model candidates supplied.")
    rows = [row for _, _, row in results]
    if target_min_avg_duration_days is None or min_median_duration_days is None or min_self_transition_prob is None:
        eligible = [
            item
            for item in results
            if item[2]["min_state_share"] >= min_share and item[2]["max_state_share"] <= max_share
        ]
        pool = eligible or results
        selected = min(pool, key=lambda item: (float(item[2]["bic"]), str(item[0])))
        status = "share_pass" if eligible else "share_fallback"
        for row in rows:
            row["stability_status"] = status if row["run_id"] == selected[0] else "not_selected"
            row["stability_penalty"] = 0.0
            row["feature_role_fast_share"] = feature_role_fast_share if feature_role_fast_share is not None else pd.NA
            row["selected"] = row["run_id"] == selected[0]
        return selected[1], rows

    for _, _, row in results:
        row["target_min_avg_duration_days"] = float(target_min_avg_duration_days)
        row["feature_role_fast_share"] = feature_role_fast_share if feature_role_fast_share is not None else pd.NA
        row["stability_penalty"] = _stability_penalty(
            row,
            target_min_avg_duration_days=float(target_min_avg_duration_days),
            min_median_duration_days=float(min_median_duration_days),
            min_self_transition_prob=float(min_self_transition_prob),
            min_state_share=float(min_share),
            max_state_share=float(max_share),
        )
        row["stability_status"] = (
            "pass"
            if _passes_stability_gate(
                row,
                target_min_avg_duration_days=float(target_min_avg_duration_days),
                min_median_duration_days=float(min_median_duration_days),
                min_self_transition_prob=float(min_self_transition_prob),
                min_state_share=float(min_share),
                max_state_share=float(max_share),
            )
            else "failed"
        )

    passed = [item for item in results if item[2]["stability_status"] == "pass"]
    if passed:
        selected = min(passed, key=lambda item: (float(item[2]["bic"]), int(item[2]["k"]), str(item[0])))
        selected_status = "pass"
    else:
        selected = min(results, key=lambda item: (float(item[2]["stability_penalty"]), int(item[2]["k"]), float(item[2]["bic"]), str(item[0])))
        selected_status = "fallback_failed"
    for row in rows:
        row["selected"] = row["run_id"] == selected[0]
        if row["selected"]:
            row["stability_status"] = selected_status
        elif row["stability_status"] == "pass":
            row["stability_status"] = "pass_not_selected"
    return selected[1], rows


def _select_t_model(
    train_scaled: pd.DataFrame,
    cfg: dict[str, Any],
    *,
    head: str,
    engine: str,
    target_min_avg_duration_days: float | None = None,
    min_median_duration_days: float | None = None,
    min_self_transition_prob: float | None = None,
    feature_role_fast_share: float | None = None,
    min_state_share: float | None = None,
    max_state_share: float | None = None,
) -> tuple[StudentTHMMResult | StudentTMixtureResult, list[dict[str, Any]]]:
    x = train_scaled.to_numpy(dtype="float64")
    spec = cfg.get("stage4", {}).get("environment_t_hmm" if head == "environment" else "stress_t_hmm", {})
    if engine == "t_mixture":
        spec = cfg.get("stage4", {}).get("environment_t_mixture" if head == "environment" else "stress_t_mixture", {})
    k_values = [int(v) for v in spec.get("k_values", [4 if head == "environment" else 2])]
    df_values = [float(v) for v in spec.get("df_values", [6.0, 8.0, 12.0])]
    seeds = [int(v) for v in spec.get("seeds", [11, 23])]
    max_iter = int(spec.get("max_iter", 60))
    tol = float(spec.get("tol", 1e-4))
    kmeans_n_init = int(spec.get("kmeans_n_init", 10))
    sticky_values = [float(v) for v in spec.get("sticky_values", [spec.get("sticky", 5.0)])]
    min_share = float(min_state_share if min_state_share is not None else cfg.get("stage4", {}).get("min_state_share", 0.03))
    max_share = float(max_state_share if max_state_share is not None else cfg.get("stage4", {}).get("max_state_share", 0.85))
    results: list[tuple[str, StudentTHMMResult | StudentTMixtureResult, dict[str, Any]]] = []
    for k in k_values:
        if x.shape[0] <= k:
            continue
        for df in df_values:
            for seed in seeds:
                if engine == "t_mixture":
                    result = fit_student_t_mixture(x, k=k, df=df, seed=seed, max_iter=max_iter, tol=tol, kmeans_n_init=kmeans_n_init)
                    run_id = f"{head}_{engine}_k{k}_df{int(df)}_seed{seed}"
                    row = _model_selection_row(head, engine, run_id, result, x, selected=False)
                    results.append((run_id, result, row))
                else:
                    for sticky in sticky_values:
                        result = fit_student_t_hmm(x, k=k, df=df, seed=seed, max_iter=max_iter, tol=tol, sticky=sticky, kmeans_n_init=kmeans_n_init)
                        sticky_label = int(sticky) if float(sticky).is_integer() else sticky
                        run_id = f"{head}_{engine}_k{k}_df{int(df)}_seed{seed}_sticky{sticky_label}"
                        row = _model_selection_row(head, engine, run_id, result, x, selected=False, sticky=sticky)
                        results.append((run_id, result, row))
    if not results:
        raise ValueError(f"No {head} {engine} candidate could be fit.")
    selected, rows = _choose_t_model_candidate(
        results,
        min_share=min_share,
        max_share=max_share,
        target_min_avg_duration_days=target_min_avg_duration_days,
        min_median_duration_days=min_median_duration_days,
        min_self_transition_prob=min_self_transition_prob,
        feature_role_fast_share=feature_role_fast_share,
    )
    return selected, rows


def _state_profiles(
    probabilities: pd.DataFrame,
    labels: pd.Series,
    matrix: pd.DataFrame,
    *,
    head: str,
    engine: str,
    model_id: str,
    label_map: dict[int, str],
) -> pd.DataFrame:
    rows = []
    states = sorted(label_map)
    transition = _transition_matrix(labels, states)
    for state in states:
        idx = labels.index[labels.eq(state)]
        if len(idx) == 0:
            continue
        probs = probabilities.loc[idx, f"state_{state}"] if f"state_{state}" in probabilities.columns else pd.Series(np.nan, index=idx)
        durs = _state_duration_stats(labels, state)
        profile_score = float(matrix.reindex(idx).mean(axis=1).mean(skipna=True)) if not matrix.empty else np.nan
        rows.append(
            {
                "head": head,
                "engine": engine,
                "state": state,
                "economic_label": label_map[state],
                "n_obs": len(idx),
                "share": float(len(idx) / max(len(labels), 1)),
                "avg_duration_days": durs["avg_duration_days"],
                "median_duration_days": durs["median_duration_days"],
                "self_transition_prob": float(transition.loc[state, state]) if state in transition.index else np.nan,
                "mean_probability": float(probs.mean(skipna=True)),
                "profile_score": profile_score,
                "model_id": model_id,
                "target_min_avg_duration_days": pd.NA,
                "stability_status": pd.NA,
                "passes_stability_gate": pd.NA,
            }
        )
    return pd.DataFrame(rows, columns=STATE_PROFILE_COLUMNS)


def _state_duration_stats(labels: pd.Series, state: int) -> dict[str, float]:
    clean = labels.dropna().astype(int).tolist()
    lengths = []
    cur = None
    run = 0
    for label in clean:
        if label == state:
            run = run + 1 if cur == state else 1
        else:
            if cur == state and run:
                lengths.append(run)
            run = 0
        cur = label
    if cur == state and run:
        lengths.append(run)
    if not lengths:
        return {"avg_duration_days": np.nan, "median_duration_days": np.nan}
    return {"avg_duration_days": float(np.mean(lengths)), "median_duration_days": float(np.median(lengths))}


def _label_duration_stats(labels: pd.Series, label: str) -> dict[str, float]:
    clean = labels.dropna().astype(str).tolist()
    lengths = []
    run = 0
    for value in clean:
        if value == label:
            run += 1
        else:
            if run:
                lengths.append(run)
            run = 0
    if run:
        lengths.append(run)
    if not lengths:
        return {"avg_duration_days": np.nan, "median_duration_days": np.nan}
    return {"avg_duration_days": float(np.mean(lengths)), "median_duration_days": float(np.median(lengths))}


def _transition_matrix(labels: pd.Series, states: list[int]) -> pd.DataFrame:
    counts = pd.DataFrame(0.0, index=states, columns=states)
    values = labels.dropna().astype(int).tolist()
    for a, b in zip(values[:-1], values[1:]):
        if a in counts.index and b in counts.columns:
            counts.loc[a, b] += 1.0
    denom = counts.sum(axis=1).replace(0.0, np.nan)
    return counts.div(denom, axis=0).fillna(0.0)


def _environment_label_map(result: StudentTHMMResult | StudentTMixtureResult, columns: list[str]) -> dict[int, str]:
    labels = {
        "S0_TrendFriendly": np.zeros(result.k),
        "S1_ChoppyRangeBound": np.zeros(result.k),
        "S2_CarryFriendly": np.zeros(result.k),
        "S3_LowVolCompression": np.zeros(result.k),
    }

    def add_score(label: str, feature_keywords: list[str], sign: float = 1.0) -> None:
        for idx, col in enumerate(columns):
            if any(key in col for key in feature_keywords):
                labels[label] += sign * result.means[:, idx]

    add_score("S0_TrendFriendly", ["trend_breadth", "momentum_median", "momentum_", "trend_efficiency", "trend_slope", "ma_cross", "breakout"], 1.0)
    add_score("S1_ChoppyRangeBound", ["choppiness", "reversal"], 1.0)
    add_score("S1_ChoppyRangeBound", ["trend_efficiency"], -1.0)
    add_score("S2_CarryFriendly", ["carry_median", "carry_breadth", "carry_", "backwardation", "basis_proxy"], 1.0)
    add_score("S2_CarryFriendly", ["contango"], -1.0)
    add_score("S3_LowVolCompression", ["low_vol_compression"], 1.0)
    add_score("S3_LowVolCompression", ["realized_vol_median", "realized_vol_ratio", "high_low_range_vol"], -1.0)

    remaining_states = set(range(result.k))
    remaining_labels = list(labels)
    mapping: dict[int, str] = {}
    for label in remaining_labels:
        if not remaining_states:
            break
        scores = labels[label]
        state = max(remaining_states, key=lambda item: float(scores[item]))
        mapping[state] = label
        remaining_states.remove(state)
    fallback = [label for label in labels if label not in set(mapping.values())]
    for state, label in zip(sorted(remaining_states), fallback):
        mapping[state] = label
    return mapping


def _stress_label_map_from_scores(prob: pd.DataFrame, stress_matrix: pd.DataFrame, state_count: int) -> dict[int, str]:
    scores = {}
    for state in range(state_count):
        col = f"state_{state}"
        if col not in prob:
            scores[state] = -np.inf
            continue
        weights = prob[col].reindex(stress_matrix.index).fillna(0.0)
        denom = float(weights.sum())
        scores[state] = float((stress_matrix.mean(axis=1) * weights).sum() / denom) if denom > 0 else -np.inf
    high_state = max(scores, key=scores.get)
    positive_label = "S_STRESS_HighVolMarginLiquidity"
    if state_count <= 2:
        return {state: (positive_label if state == high_state else "S_STRESS_Normal") for state in range(state_count)}
    return {state: (positive_label if state == high_state else f"S_STRESS_Normal_{state}") for state in range(state_count)}


def _entity_key_values(scope: str, sector: object = pd.NA, instrument: object = pd.NA) -> dict[str, object]:
    return {
        "scope": scope,
        "sector": sector if not pd.isna(sector) else pd.NA,
        "instrument": instrument if not pd.isna(instrument) else pd.NA,
    }


def _entity_long_feature_values(
    frame: pd.DataFrame,
    *,
    scope: str,
    sector: object,
    instrument: object,
    head: str,
) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=ENTITY_FEATURE_VALUE_COLUMNS)
    stacked = frame.stack(future_stack=True).dropna().rename("value").reset_index()
    if stacked.empty:
        return pd.DataFrame(columns=ENTITY_FEATURE_VALUE_COLUMNS)
    date_col = stacked.columns[0]
    feature_col = stacked.columns[1]
    out = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(stacked[date_col], errors="coerce").dt.date.astype(str),
            **_entity_key_values(scope, sector, instrument),
            "head": head,
            "feature_name": stacked[feature_col].astype(str),
            "value": pd.to_numeric(stacked["value"], errors="coerce"),
        }
    )
    return out.reindex(columns=ENTITY_FEATURE_VALUE_COLUMNS)


def _entity_enrich_rows(
    rows: list[dict[str, Any]],
    *,
    scope: str,
    sector: object,
    instrument: object,
) -> list[dict[str, Any]]:
    return [{**_entity_key_values(scope, sector, instrument), **row} for row in rows]


def _entity_matrix_and_groups(feature_panel: pd.DataFrame, *, scope: str, sector: object = pd.NA, instrument: object = pd.NA) -> tuple[pd.DataFrame, dict[str, str]]:
    if feature_panel.empty:
        return pd.DataFrame(), {}
    panel = feature_panel.copy()
    panel = panel[panel["scope"].astype(str).eq(scope)]
    if scope == "sector":
        panel = panel[panel["sector"].astype(str).eq(str(sector))]
        panel = panel[panel["instrument"].isna()]
    elif scope == "instrument":
        panel = panel[panel["instrument"].astype(str).eq(str(instrument))]
    if panel.empty:
        return pd.DataFrame(), {}
    panel["trade_date"] = pd.to_datetime(panel["trade_date"], errors="coerce")
    panel["feature_value"] = pd.to_numeric(panel["feature_value"], errors="coerce")
    matrix = panel.pivot_table(index="trade_date", columns="feature_name", values="feature_value", aggfunc="last").sort_index()
    matrix.index.name = "trade_date"
    groups = (
        panel.loc[:, ["feature_name", "feature_group"]]
        .drop_duplicates("feature_name", keep="last")
        .set_index("feature_name")["feature_group"]
        .astype(str)
        .to_dict()
    )
    return matrix, groups


def _is_entity_stress_feature(feature: str, group: str) -> bool:
    text = f"{feature} {group}".lower()
    keywords = [
        "stress",
        "liquidity",
        "drawdown_pressure",
        "realized_vol",
        "vol_of_vol",
        "high_low_range_vol",
        "choppiness",
        "margin_rate",
        "near_limit",
        "volume_percentile",
        "open_interest_percentile",
        "turnover_collapse",
        "amount_stress",
        "volume_stress",
        "open_interest_stress",
        "active_next_liquidity_gap",
    ]
    return any(keyword in text for keyword in keywords)


def _entity_feature_role(feature: str, group: str) -> tuple[str, str]:
    text = f"{feature} {group}".lower()
    slow_environment_tokens = [
        "momentum_60",
        "momentum_120",
        "momentum_combo_20_60_120",
        "vol_adjusted_momentum_60",
        "trend_slope_60",
        "trend_efficiency_60",
        "ma_cross_20_60",
        "ma_cross_20_120",
        "breakout_60",
        "carry_zscore_60",
        "carry_zscore_120",
        "carry_active_next",
        "annualized_carry_active_next",
        "backwardation_dummy",
        "contango_pressure",
        "basis_proxy_zscore_60",
        "basis_proxy_zscore_120",
        "basis_proxy_momentum_60",
        "basis_proxy_curve_spread",
        "realized_vol_60",
        "realized_vol_ratio_20_60",
        "choppiness_60",
    ]
    tactical_tokens = [
        "volume_oi_divergence_20",
        "oi_zscore_20",
        "oi_change_20",
        "oi_change_5",
        "volume_zscore_20",
        "participation_ratio_20",
        "price_oi_confirmation_20",
        "price_oi_confirmation_5",
        "price_volume_confirmation_20",
        "price_volume_confirmation_5",
        "bollinger_reversal_20",
        "overextension_zscore_20",
        "large_move_reversal_5",
        "rsi_reversal_14",
        "reversal_1",
        "reversal_3",
        "reversal_5",
        "reversal_10",
        "choppiness_20",
        "momentum_20",
        "breakout_20",
        "carry_change_20",
        "carry_momentum_20",
        "basis_proxy_change_20",
        "trend_efficiency_20",
    ]
    if any(token in text for token in tactical_tokens):
        return "tactical_excluded", "fast_or_microstructure_feature"
    if any(token in text for token in slow_environment_tokens):
        return "environment_slow", ""
    if _is_entity_stress_feature(feature, group):
        return "stress", "stress_overlay_feature"
    return "tactical_excluded", "not_in_environment_slow_allowlist"


def _target_environment_duration(
    cfg: dict[str, Any],
    *,
    scope: str = "instrument",
    sector: object,
    feature_role_fast_share: float,
) -> float:
    spec = _environment_stabilization_config(cfg, scope=scope)
    baselines = spec.get("sector_baseline_min_avg_duration_days", {})
    base = float(baselines.get(str(sector), spec.get("default_min_avg_duration_days", 12)))
    if feature_role_fast_share >= float(spec.get("fast_feature_share_threshold", 0.40)):
        base += float(spec.get("fast_feature_duration_add_days", 3))
    return float(np.clip(base, float(spec.get("min_target_duration_days", 8)), float(spec.get("max_target_duration_days", 20))))


def _environment_stabilization_config(cfg: dict[str, Any], *, scope: str = "instrument") -> dict[str, Any]:
    hcfg = cfg.get("stage4_hierarchical", {})
    spec = dict(hcfg.get("environment_stabilization", {}))
    scope_spec = hcfg.get(f"{scope}_environment_stabilization", {})
    if isinstance(scope_spec, dict):
        spec.update(scope_spec)
    return spec


def _environment_stabilization_spec(cfg: dict[str, Any], *, scope: str = "instrument") -> dict[str, float]:
    spec = _environment_stabilization_config(cfg, scope=scope)
    return {
        "min_self_transition_prob": float(spec.get("min_self_transition_prob", 0.80)),
        "min_state_share": float(spec.get("min_state_share", cfg.get("stage4", {}).get("min_state_share", 0.05))),
        "max_state_share": float(spec.get("max_state_share", cfg.get("stage4", {}).get("max_state_share", 0.80))),
        "switch_margin": float(spec.get("switch_margin", 0.10)),
        "current_state_min_probability": float(spec.get("current_state_min_probability", 0.45)),
    }


def _select_entity_features(
    matrix: pd.DataFrame,
    groups: dict[str, str],
    cfg: dict[str, Any],
    *,
    scope: str,
    head: str,
    sector: object = pd.NA,
    instrument: object = pd.NA,
) -> tuple[list[str], pd.DataFrame]:
    hcfg = cfg.get("stage4_hierarchical", {})
    min_coverage = float(hcfg.get("min_feature_coverage", 0.70))
    max_features = int(hcfg.get(f"{scope}_{head}_max_features", 12 if head == "environment" else 8))
    rows = []
    for feature in matrix.columns:
        group = groups.get(str(feature), "")
        coverage = float(matrix[feature].notna().mean())
        std = float(pd.to_numeric(matrix[feature], errors="coerce").std(ddof=0))
        feature_role, exclusion_reason = _entity_feature_role(str(feature), group)
        eligible_head = feature_role == "stress" if head == "stress" else feature_role == "environment_slow"
        selected = bool(eligible_head and coverage >= min_coverage and np.isfinite(std) and std > 0.0)
        rows.append(
            {
                **_entity_key_values(scope, sector, instrument),
                "head": head,
                "feature_name": str(feature),
                "feature_group": group,
                "coverage": coverage,
                "std": std,
                "feature_role": feature_role,
                "exclusion_reason": "" if selected else exclusion_reason,
                "selected": selected,
                "rank": pd.NA,
            }
        )
    report = pd.DataFrame(rows, columns=ENTITY_FEATURE_SELECTION_COLUMNS)
    candidates = report[report["selected"].astype(bool)].sort_values(["std", "coverage"], ascending=[False, False])
    selected_features = candidates["feature_name"].head(max_features).astype(str).tolist()
    if selected_features:
        rank_map = {feature: rank for rank, feature in enumerate(selected_features, start=1)}
        report["rank"] = report["feature_name"].map(rank_map)
        report["selected"] = report["feature_name"].isin(selected_features)
    return selected_features, report


def _environment_fast_feature_share(report: pd.DataFrame, *, max_features: int) -> float:
    if report.empty:
        return 0.0
    candidates = report[
        report["head"].astype(str).eq("environment")
        & report["feature_role"].astype(str).isin(["environment_slow", "tactical_excluded"])
        & pd.to_numeric(report["coverage"], errors="coerce").ge(0.0)
        & pd.to_numeric(report["std"], errors="coerce").gt(0.0)
    ].copy()
    if candidates.empty:
        return 0.0
    top = candidates.sort_values(["std", "coverage", "feature_name"], ascending=[False, False, True]).head(max_features)
    return float(top["feature_role"].astype(str).eq("tactical_excluded").mean()) if not top.empty else 0.0


def _stabilized_state_path(
    prob: pd.DataFrame,
    *,
    switch_margin: float,
    current_state_min_probability: float,
    min_dwell_days: int,
) -> tuple[np.ndarray, np.ndarray]:
    if prob.empty:
        return np.array([], dtype=int), np.array([], dtype="float64")
    values = prob.to_numpy(dtype="float64")
    raw_state = values.argmax(axis=1)
    chosen = np.empty(raw_state.shape[0], dtype=int)
    confidence = np.empty(raw_state.shape[0], dtype="float64")
    current = int(raw_state[0])
    dwell = 1
    chosen[0] = current
    confidence[0] = float(values[0, current])
    for idx in range(1, raw_state.shape[0]):
        candidate = int(raw_state[idx])
        if candidate == current:
            dwell += 1
        else:
            current_prob = float(values[idx, current])
            candidate_prob = float(values[idx, candidate])
            can_switch = dwell >= min_dwell_days and (
                candidate_prob - current_prob >= switch_margin or current_prob < current_state_min_probability
            )
            if can_switch:
                current = candidate
                dwell = 1
            else:
                dwell += 1
        chosen[idx] = current
        confidence[idx] = float(values[idx, current])
    lengths = _run_lengths(chosen.tolist())
    if any(length < min_dwell_days for length in lengths):
        start = 0
        adjusted = chosen.copy()
        for length in lengths:
            end = start + length
            if length < min_dwell_days:
                replacement = adjusted[start - 1] if start > 0 else (adjusted[end] if end < len(adjusted) else adjusted[start])
                adjusted[start:end] = replacement
            start = end
        chosen = adjusted
        confidence = values[np.arange(values.shape[0]), chosen]
    return chosen, confidence


def _entity_timeline_from_state_ids(
    state_ids: np.ndarray,
    probabilities: np.ndarray,
    index: pd.DatetimeIndex,
    label_map: dict[int, str],
    *,
    scope: str,
    sector: object,
    instrument: object,
    head: str,
    engine: str,
    model_id: str,
) -> pd.DataFrame:
    if len(state_ids) == 0:
        return pd.DataFrame(columns=ENTITY_TIMELINE_COLUMNS)
    return pd.DataFrame(
        {
            "trade_date": [date.date().isoformat() for date in index],
            "scope": scope,
            "sector": sector if not pd.isna(sector) else pd.NA,
            "instrument": instrument if not pd.isna(instrument) else pd.NA,
            "head": head,
            "engine": engine,
            "state_id": state_ids,
            "state": [label_map.get(int(state), str(state)) for state in state_ids],
            "probability": probabilities,
            "model_id": model_id,
        },
        columns=ENTITY_TIMELINE_COLUMNS,
    )


def _fit_entity_environment_hmm(train_scaled: pd.DataFrame, cfg: dict[str, Any], *, scope: str) -> tuple[StudentTHMMResult, dict[str, Any]]:
    spec = cfg.get("stage4_hierarchical", {}).get("environment_t_hmm", {})
    k = int(spec.get("k_values", [4])[0])
    df = float(spec.get("df_values", [8])[0])
    seed = int(spec.get("seeds", [11])[0])
    max_iter = int(spec.get("max_iter", 12))
    tol = float(spec.get("tol", 1e-4))
    sticky = float(spec.get("sticky", 8.0))
    x = train_scaled.to_numpy(dtype="float64")
    if x.shape[0] <= k:
        raise ValueError(f"Not enough observations to fit {scope} entity T-HMM.")
    result = fit_student_t_hmm(x, k=k, df=df, seed=seed, max_iter=max_iter, tol=tol, sticky=sticky)
    row = _model_selection_row("environment", "t_hmm", f"{scope}_environment_t_hmm_k{k}_df{int(df)}_seed{seed}", result, x, selected=True)
    return result, row


def _entity_probability_long(
    prob: pd.DataFrame,
    label_map: dict[int, str],
    *,
    scope: str,
    sector: object,
    instrument: object,
    head: str,
    model_id: str,
) -> pd.DataFrame:
    rows = []
    for state, label in label_map.items():
        col = f"state_{state}"
        if col not in prob:
            continue
        rows.append(
            pd.DataFrame(
                {
                    "trade_date": [date.date().isoformat() for date in prob.index],
                    "scope": scope,
                    "sector": sector if not pd.isna(sector) else pd.NA,
                    "instrument": instrument if not pd.isna(instrument) else pd.NA,
                    "head": head,
                    "state": label,
                    "probability": pd.to_numeric(prob[col], errors="coerce").to_numpy(),
                    "is_filtered": True,
                    "model_id": model_id,
                }
            )
        )
    if not rows:
        return pd.DataFrame(columns=ENTITY_PROBABILITY_COLUMNS)
    return pd.concat(rows, ignore_index=True).reindex(columns=ENTITY_PROBABILITY_COLUMNS)


def _entity_timeline_from_prob(
    prob: pd.DataFrame,
    label_map: dict[int, str],
    *,
    scope: str,
    sector: object,
    instrument: object,
    head: str,
    engine: str,
    model_id: str,
) -> pd.DataFrame:
    if prob.empty:
        return pd.DataFrame(columns=ENTITY_TIMELINE_COLUMNS)
    state_ids = prob.to_numpy(dtype="float64").argmax(axis=1)
    confidence = prob.max(axis=1)
    return pd.DataFrame(
        {
            "trade_date": [date.date().isoformat() for date in prob.index],
            "scope": scope,
            "sector": sector if not pd.isna(sector) else pd.NA,
            "instrument": instrument if not pd.isna(instrument) else pd.NA,
            "head": head,
            "engine": engine,
            "state_id": state_ids,
            "state": [label_map.get(int(state), str(state)) for state in state_ids],
            "probability": confidence.to_numpy(),
            "model_id": model_id,
        },
        columns=ENTITY_TIMELINE_COLUMNS,
    )


def _probability_long(prob: pd.DataFrame, label_map: dict[int, str], *, head: str, model_id: str) -> pd.DataFrame:
    rows = []
    for state, label in label_map.items():
        col = f"state_{state}"
        if col not in prob:
            continue
        part = pd.DataFrame(
            {
                "trade_date": [date.date().isoformat() for date in prob.index],
                "head": head,
                "state": label,
                "probability": pd.to_numeric(prob[col], errors="coerce").to_numpy(),
                "is_filtered": True,
                "model_id": model_id,
            }
        )
        rows.append(part)
    if not rows:
        return empty_frame(REGIME_PROBABILITY_COLUMNS)
    return pd.concat(rows, ignore_index=True).reindex(columns=REGIME_PROBABILITY_COLUMNS)


def _timeline_from_prob(prob: pd.DataFrame, label_map: dict[int, str], *, head: str, engine: str, model_id: str) -> pd.DataFrame:
    if prob.empty:
        return pd.DataFrame(columns=["trade_date", "head", "engine", "state_id", "state", "probability", "model_id"])
    state_ids = prob.to_numpy(dtype="float64").argmax(axis=1)
    confidence = prob.max(axis=1)
    return pd.DataFrame(
        {
            "trade_date": [date.date().isoformat() for date in prob.index],
            "head": head,
            "engine": engine,
            "state_id": state_ids,
            "state": [label_map.get(int(state), str(state)) for state in state_ids],
            "probability": confidence.to_numpy(),
            "model_id": model_id,
        }
    )


def rolling_windows(panel: pd.DataFrame, window: int) -> tuple[np.ndarray, pd.DatetimeIndex]:
    values = panel.to_numpy(dtype="float64")
    if len(panel) < window:
        return np.empty((0, window, panel.shape[1])), pd.DatetimeIndex([])
    windows = np.stack([values[i - window + 1 : i + 1] for i in range(window - 1, len(panel))])
    return windows, pd.DatetimeIndex(panel.index[window - 1 :])


def _limit_wasserstein_windows(windows: np.ndarray, window_index: pd.DatetimeIndex, max_windows: int) -> tuple[np.ndarray, pd.DatetimeIndex]:
    if max_windows <= 0 or windows.shape[0] <= max_windows:
        return windows, window_index
    return windows[-max_windows:], pd.DatetimeIndex(window_index[-max_windows:])


def average_feature_wasserstein(windows: np.ndarray, *, chunk_size: int = 32) -> np.ndarray:
    n, _, p = windows.shape
    distance = np.zeros((n, n), dtype="float64")
    if n == 0:
        return distance
    sorted_windows = np.sort(windows, axis=1)
    flat = sorted_windows.transpose(0, 2, 1).reshape(n, p * windows.shape[1])
    chunk_size = max(int(chunk_size), 1)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        block = flat[start:end]
        distance[start:end] = np.abs(block[:, None, :] - flat[None, :, :]).mean(axis=2)
    np.fill_diagonal(distance, 0.0)
    return distance


def fit_kmedoids(distance: np.ndarray, *, k: int, seed: int, max_iter: int) -> tuple[np.ndarray, np.ndarray, float, int]:
    rng = np.random.default_rng(seed)
    n = distance.shape[0]
    medoids = np.sort(rng.choice(n, size=k, replace=False))
    labels = distance[:, medoids].argmin(axis=1)
    for iteration in range(1, max_iter + 1):
        updated = medoids.copy()
        for cluster in range(k):
            members = np.where(labels == cluster)[0]
            if members.size:
                intra = distance[np.ix_(members, members)].sum(axis=1)
                updated[cluster] = members[int(np.argmin(intra))]
        updated = np.sort(updated)
        new_labels = distance[:, updated].argmin(axis=1)
        if np.array_equal(updated, medoids) and np.array_equal(new_labels, labels):
            break
        medoids = updated
        labels = new_labels
    objective = float(distance[np.arange(n), medoids[labels]].sum())
    return labels, medoids, objective, iteration


def inverse_distance_probabilities(distance_to_medoids: np.ndarray) -> np.ndarray:
    positive = distance_to_medoids[distance_to_medoids > 0]
    scale = float(np.nanmedian(positive)) if positive.size else 1.0
    score = np.exp(-distance_to_medoids / max(scale, 1e-12))
    return score / score.sum(axis=1, keepdims=True)


def _stress_wasserstein_oos(
    train_scaled: pd.DataFrame,
    pred_scaled: pd.DataFrame,
    cfg: dict[str, Any],
    *,
    fit_end: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]], dict[str, Any]]:
    spec = cfg.get("stage4", {}).get("stress_wasserstein", {})
    windows = [int(v) for v in spec.get("windows", [20, 40])]
    k_values = [int(v) for v in spec.get("k_values", [2, 3])]
    seeds = [int(v) for v in spec.get("seeds", [11, 23])]
    max_iter = int(spec.get("max_iter", 80))
    max_train_windows = int(spec.get("max_train_windows", 520))
    distance_chunk_size = int(spec.get("distance_chunk_size", 32))
    candidates = []
    fitted: dict[str, dict[str, Any]] = {}
    for window in windows:
        train_windows, window_index = rolling_windows(train_scaled, window)
        train_windows, window_index = _limit_wasserstein_windows(train_windows, window_index, max_train_windows)
        if train_windows.shape[0] <= max(k_values):
            continue
        distance = average_feature_wasserstein(train_windows, chunk_size=distance_chunk_size)
        for k in k_values:
            if k >= distance.shape[0]:
                continue
            for seed in seeds:
                labels, medoids, objective, n_iter = fit_kmedoids(distance, k=k, seed=seed, max_iter=max_iter)
                shares = np.bincount(labels, minlength=k) / max(len(labels), 1)
                run_id = f"stress_wasserstein_w{window}_k{k}_seed{seed}"
                selection_score = -objective / max(len(labels), 1) + _duration_average(labels)
                row = {
                    "head": "stress_overlay",
                    "engine": "wasserstein",
                    "run_id": run_id,
                    "k": k,
                    "df": pd.NA,
                    "seed": seed,
                    "window": window,
                    "loglik": pd.NA,
                    "aic": pd.NA,
                    "bic": pd.NA,
                    "selection_score": float(selection_score),
                    "min_state_share": float(shares.min()),
                    "max_state_share": float(shares.max()),
                    "avg_confidence": pd.NA,
                    "avg_duration_days": _duration_average(labels),
                    "selected": False,
                    "notes": "rolling_average_feature_wasserstein",
                }
                candidates.append(row)
                fitted[run_id] = {
                    "labels": labels,
                    "medoids": medoids,
                    "distance": distance,
                    "train_windows": train_windows,
                    "window_index": window_index,
                    "window": window,
                    "k": k,
                    "seed": seed,
                }
    if not candidates:
        empty_prob = pd.DataFrame(index=pred_scaled.index)
        return empty_prob, pd.DataFrame(), [], {}
    registry = pd.DataFrame(candidates).sort_values(["selection_score", "min_state_share"], ascending=[False, False])
    selected_run_id = str(registry.iloc[0]["run_id"])
    registry.loc[registry["run_id"].eq(selected_run_id), "selected"] = True
    selected = fitted[selected_run_id]
    window = int(selected["window"])
    train_windows = selected["train_windows"]
    train_window_index = selected["window_index"]
    medoid_windows = train_windows[selected["medoids"]]
    combined = pd.concat([train_scaled.tail(window - 1), pred_scaled], axis=0)
    pred_windows, pred_index = rolling_windows(combined, window)
    if pred_windows.shape[0] > len(pred_scaled):
        pred_windows = pred_windows[-len(pred_scaled) :]
        pred_index = pred_scaled.index
    distance_to_medoids = np.zeros((pred_windows.shape[0], len(selected["medoids"])))
    for i in range(pred_windows.shape[0]):
        for j, medoid_window in enumerate(medoid_windows):
            distance_to_medoids[i, j] = np.mean(
                [
                    wasserstein_distance(pred_windows[i, :, feature_idx], medoid_window[:, feature_idx])
                    for feature_idx in range(pred_windows.shape[2])
                ]
            )
    prob = pd.DataFrame(
        inverse_distance_probabilities(distance_to_medoids),
        index=pred_index,
        columns=[f"state_{i}" for i in range(len(selected["medoids"]))],
    ).reindex(pred_scaled.index).ffill().fillna(1.0 / len(selected["medoids"]))
    train_prob = pd.DataFrame(
        inverse_distance_probabilities(selected["distance"][:, selected["medoids"]]),
        index=train_window_index,
        columns=[f"state_{i}" for i in range(len(selected["medoids"]))],
    )
    metadata = {"selected_run_id": selected_run_id, "fit_end": fit_end.date().isoformat(), "medoids": [int(x) for x in selected["medoids"]]}
    return prob, train_prob, registry.to_dict("records"), metadata


def _append_audit(
    rows: list[dict[str, Any]],
    *,
    dates: pd.DatetimeIndex,
    head: str,
    engine: str,
    model_id: str,
    fit_start: pd.Timestamp,
    fit_end: pd.Timestamp,
    n_train: int,
    n_features: int,
    status: str = "ok",
    notes: str = "",
) -> None:
    if dates.empty:
        return
    for date in dates:
        rows.append(
            {
                "trade_date": date.date().isoformat(),
                "head": head,
                "engine": engine,
                "model_id": model_id,
                "fit_start": fit_start.date().isoformat(),
                "fit_end": fit_end.date().isoformat(),
                "prediction_start": dates.min().date().isoformat(),
                "prediction_end": dates.max().date().isoformat(),
                "is_oos": bool(date > fit_end),
                "is_filtered": True,
                "n_train": n_train,
                "n_features": n_features,
                "status": status,
                "notes": notes,
            }
        )


def _build_diagnostics_markdown(
    env_profile: pd.DataFrame,
    stress_profile: pd.DataFrame,
    selection: pd.DataFrame,
    audit: pd.DataFrame,
) -> str:
    lines = [
        "# Stage4 Regime Diagnostics",
        "",
        "Stage4 uses expanding out-of-sample refits. Probabilities are filtered and each row has a fit-end audit.",
        "",
        "## Environment Profile",
        "",
        env_profile.to_markdown(index=False) if not env_profile.empty else "No environment profile.",
        "",
        "## Stress Profile",
        "",
        stress_profile.to_markdown(index=False) if not stress_profile.empty else "No stress profile.",
        "",
        "## Selected Models",
        "",
    ]
    if not selection.empty:
        selected = selection[selection["selected"].astype(bool)]
        lines.append(selected.to_markdown(index=False))
    else:
        lines.append("No model selection rows.")
    lines.extend(
        [
            "",
            "## No-Lookahead Audit",
            "",
            f"Rows: {len(audit)}",
            f"All OOS: {bool(audit['is_oos'].all()) if not audit.empty else False}",
            f"All filtered: {bool(audit['is_filtered'].all()) if not audit.empty else False}",
        ]
    )
    return "\n".join(lines)


def _build_one_oos_run(
    matrix: pd.DataFrame,
    groups: dict[str, str],
    cfg: dict[str, Any],
    *,
    project_root: Path,
) -> dict[str, Any]:
    stage4_cfg = cfg.get("stage4", {})
    initial_train_end = str(stage4_cfg.get("initial_train_end", "2018-12-31"))
    refit_frequency = str(stage4_cfg.get("refit_frequency", "quarterly"))
    min_train = int(stage4_cfg.get("min_train_observations", 504))
    env_features = _select_features(matrix, groups, cfg, "environment")
    stress_features = _select_features(matrix, groups, cfg, "stress")
    slices = _prediction_slices(matrix.index, initial_train_end, refit_frequency)
    if not slices:
        raise ValueError("No OOS prediction slices available for Stage4.")
    _stage4_log(
        (
            f"selected {len(env_features)} environment features and {len(stress_features)} stress features; "
            f"{len(slices)} expanding OOS refit slices from {initial_train_end} using {refit_frequency} cadence"
        ),
        cfg,
    )

    env_prob_parts: list[pd.DataFrame] = []
    env_bench_parts: list[pd.DataFrame] = []
    stress_prob_parts: list[pd.DataFrame] = []
    stress_bench_hmm_parts: list[pd.DataFrame] = []
    stress_bench_mix_parts: list[pd.DataFrame] = []
    env_timeline_parts: list[pd.DataFrame] = []
    stress_timeline_parts: list[pd.DataFrame] = []
    selection_rows: list[dict[str, Any]] = []
    garch_rows: list[dict[str, Any]] = []
    residual_diag_rows: list[dict[str, Any]] = []
    residual_coef_rows: list[dict[str, Any]] = []
    scaling_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    env_scaled_parts: list[pd.DataFrame] = []
    stress_scaled_parts: list[pd.DataFrame] = []
    cond_vol_parts: list[pd.DataFrame] = []
    garch_resid_parts: list[pd.DataFrame] = []
    garch_std_parts: list[pd.DataFrame] = []
    selected_params: dict[str, Any] = {"environment_t_hmm": [], "environment_t_mixture": [], "stress_wasserstein": [], "stress_t_hmm": [], "stress_t_mixture": []}

    for slice_idx, (fit_end, pred_dates) in enumerate(slices, start=1):
        fit_start = matrix.index.min()
        env_train, env_pred = _train_pred_fill(matrix, env_features, fit_end, pred_dates)
        stress_train, stress_pred = _train_pred_fill(matrix, stress_features, fit_end, pred_dates)
        if len(env_train) < min_train or len(stress_train) < min_train:
            _stage4_log(
                f"slice {slice_idx}/{len(slices)} fit_end={fit_end.date()} skipped: insufficient training observations",
                cfg,
            )
            continue
        _stage4_log(
            (
                f"slice {slice_idx}/{len(slices)} fit_end={fit_end.date()} "
                f"pred={pred_dates.min().date()}..{pred_dates.max().date()} "
                f"train_n={len(env_train)}"
            ),
            cfg,
        )

        _stage4_log("  preprocessing environment features with GARCH, residualisation, robust scaling", cfg)
        env_train, env_pred, rows, cond, resid, std = _apply_garch_preprocess(
            env_train, env_pred, env_features, project_root=project_root, cfg=cfg, fit_end=fit_end, head="environment"
        )
        garch_rows.extend(rows)
        cond_vol_parts.append(cond.add_prefix("environment."))
        garch_resid_parts.append(resid.add_prefix("environment."))
        garch_std_parts.append(std.add_prefix("environment."))

        _stage4_log("  preprocessing stress features with GARCH, residualisation, robust scaling", cfg)
        stress_train, stress_pred, rows, cond, resid, std = _apply_garch_preprocess(
            stress_train, stress_pred, stress_features, project_root=project_root, cfg=cfg, fit_end=fit_end, head="stress_overlay"
        )
        garch_rows.extend(rows)
        cond_vol_parts.append(cond.add_prefix("stress."))
        garch_resid_parts.append(resid.add_prefix("stress."))
        garch_std_parts.append(std.add_prefix("stress."))

        env_train, env_pred, diag, coefs = _residualize_train_pred(env_train, env_pred, "environment")
        residual_diag_rows.extend(diag)
        residual_coef_rows.extend(coefs)
        stress_train, stress_pred, diag, coefs = _residualize_train_pred(stress_train, stress_pred, "stress_overlay")
        residual_diag_rows.extend(diag)
        residual_coef_rows.extend(coefs)

        env_train_scaled, env_pred_scaled, rows = _robust_scale_train_pred(env_train, env_pred, "environment", fit_end)
        scaling_rows.extend(rows)
        stress_train_scaled, stress_pred_scaled, rows = _robust_scale_train_pred(stress_train, stress_pred, "stress_overlay", fit_end)
        scaling_rows.extend(rows)
        env_scaled_parts.append(env_pred_scaled)
        stress_scaled_parts.append(stress_pred_scaled)

        _stage4_log("  fitting environment Student-t HMM primary", cfg)
        env_hmm, rows = _select_t_model(env_train_scaled, cfg, head="environment", engine="t_hmm")
        selection_rows.extend(rows)
        env_hmm_model_id = f"environment_t_hmm_fit_{fit_end.date().isoformat()}"
        env_oos = pd.DataFrame(
            _filter_hmm_oos(env_hmm, env_pred_scaled.to_numpy(dtype="float64")),
            index=pred_dates,
            columns=[f"state_{i}" for i in range(env_hmm.k)],
        )
        env_map = _environment_label_map(env_hmm, list(env_train_scaled.columns))
        env_prob_parts.append(_probability_long(env_oos, env_map, head="environment", model_id=env_hmm_model_id))
        env_timeline_parts.append(_timeline_from_prob(env_oos, env_map, head="environment", engine="t_hmm", model_id=env_hmm_model_id))
        selected_params["environment_t_hmm"].append(
            {
                "fit_end": fit_end.date().isoformat(),
                "k": env_hmm.k,
                "df": env_hmm.df,
                "seed": env_hmm.seed,
                "transition": env_hmm.transition.tolist(),
                "features": list(env_train_scaled.columns),
                "label_map": {str(k): v for k, v in env_map.items()},
            }
        )
        _append_audit(
            audit_rows,
            dates=pred_dates,
            head="environment",
            engine="t_hmm",
            model_id=env_hmm_model_id,
            fit_start=fit_start,
            fit_end=fit_end,
            n_train=len(env_train_scaled),
            n_features=env_train_scaled.shape[1],
        )

        _stage4_log("  fitting environment Student-t mixture benchmark", cfg)
        env_mix, rows = _select_t_model(env_train_scaled, cfg, head="environment", engine="t_mixture")
        selection_rows.extend(rows)
        env_mix_model_id = f"environment_t_mixture_fit_{fit_end.date().isoformat()}"
        env_mix_oos = pd.DataFrame(
            _mixture_oos(env_mix, env_pred_scaled.to_numpy(dtype="float64")),
            index=pred_dates,
            columns=[f"state_{i}" for i in range(env_mix.k)],
        )
        env_mix_map = _environment_label_map(env_mix, list(env_train_scaled.columns))
        env_bench_parts.append(_probability_long(env_mix_oos, env_mix_map, head="environment_benchmark", model_id=env_mix_model_id))
        selected_params["environment_t_mixture"].append(
            {"fit_end": fit_end.date().isoformat(), "k": env_mix.k, "df": env_mix.df, "seed": env_mix.seed, "label_map": {str(k): v for k, v in env_mix_map.items()}}
        )

        _stage4_log("  fitting stress Wasserstein primary", cfg)
        stress_w_prob, stress_w_train_prob, rows, metadata = _stress_wasserstein_oos(stress_train_scaled, stress_pred_scaled, cfg, fit_end=fit_end)
        selection_rows.extend(rows)
        stress_w_model_id = f"stress_wasserstein_fit_{fit_end.date().isoformat()}"
        stress_map = _stress_label_map_from_scores(stress_w_train_prob, stress_train_scaled.reindex(stress_w_train_prob.index), stress_w_prob.shape[1])
        stress_prob_parts.append(_probability_long(stress_w_prob, stress_map, head="stress_overlay", model_id=stress_w_model_id))
        stress_timeline_parts.append(_timeline_from_prob(stress_w_prob, stress_map, head="stress_overlay", engine="wasserstein", model_id=stress_w_model_id))
        selected_params["stress_wasserstein"].append(metadata)
        _append_audit(
            audit_rows,
            dates=pred_dates,
            head="stress_overlay",
            engine="wasserstein",
            model_id=stress_w_model_id,
            fit_start=fit_start,
            fit_end=fit_end,
            n_train=len(stress_train_scaled),
            n_features=stress_train_scaled.shape[1],
        )

        _stage4_log("  fitting stress Student-t HMM benchmark", cfg)
        stress_hmm, rows = _select_t_model(stress_train_scaled, cfg, head="stress_overlay", engine="t_hmm")
        selection_rows.extend(rows)
        stress_hmm_oos = pd.DataFrame(
            _filter_hmm_oos(stress_hmm, stress_pred_scaled.to_numpy(dtype="float64")),
            index=pred_dates,
            columns=[f"state_{i}" for i in range(stress_hmm.k)],
        )
        stress_hmm_map = _stress_label_map_from_scores(
            pd.DataFrame(stress_hmm.posterior, index=stress_train_scaled.index, columns=[f"state_{i}" for i in range(stress_hmm.k)]),
            stress_train_scaled,
            stress_hmm.k,
        )
        stress_bench_hmm_parts.append(
            _probability_long(stress_hmm_oos, stress_hmm_map, head="stress_overlay_benchmark_t_hmm", model_id=f"stress_t_hmm_fit_{fit_end.date().isoformat()}")
        )
        selected_params["stress_t_hmm"].append(
            {
                "fit_end": fit_end.date().isoformat(),
                "k": stress_hmm.k,
                "df": stress_hmm.df,
                "seed": stress_hmm.seed,
                "transition": stress_hmm.transition.tolist(),
                "label_map": {str(k): v for k, v in stress_hmm_map.items()},
            }
        )

        _stage4_log("  fitting stress Student-t mixture benchmark", cfg)
        stress_mix, rows = _select_t_model(stress_train_scaled, cfg, head="stress_overlay", engine="t_mixture")
        selection_rows.extend(rows)
        stress_mix_oos = pd.DataFrame(
            _mixture_oos(stress_mix, stress_pred_scaled.to_numpy(dtype="float64")),
            index=pred_dates,
            columns=[f"state_{i}" for i in range(stress_mix.k)],
        )
        stress_mix_map = _stress_label_map_from_scores(
            pd.DataFrame(stress_mix.posterior, index=stress_train_scaled.index, columns=[f"state_{i}" for i in range(stress_mix.k)]),
            stress_train_scaled,
            stress_mix.k,
        )
        stress_bench_mix_parts.append(
            _probability_long(stress_mix_oos, stress_mix_map, head="stress_overlay_benchmark_t_mixture", model_id=f"stress_t_mixture_fit_{fit_end.date().isoformat()}")
        )
        selected_params["stress_t_mixture"].append(
            {
                "fit_end": fit_end.date().isoformat(),
                "k": stress_mix.k,
                "df": stress_mix.df,
                "seed": stress_mix.seed,
                "label_map": {str(k): v for k, v in stress_mix_map.items()},
            }
        )

    def concat(parts: list[pd.DataFrame], columns: list[str] | None = None) -> pd.DataFrame:
        if not parts:
            return pd.DataFrame(columns=columns)
        return pd.concat(parts, ignore_index=False if columns is None else True).sort_index() if columns is None else pd.concat(parts, ignore_index=True)

    env_prob = concat(env_prob_parts, REGIME_PROBABILITY_COLUMNS)
    env_bench = concat(env_bench_parts, REGIME_PROBABILITY_COLUMNS)
    stress_prob = concat(stress_prob_parts, REGIME_PROBABILITY_COLUMNS)
    stress_bench_hmm = concat(stress_bench_hmm_parts, REGIME_PROBABILITY_COLUMNS)
    stress_bench_mix = concat(stress_bench_mix_parts, REGIME_PROBABILITY_COLUMNS)
    env_timeline = pd.concat(env_timeline_parts, ignore_index=True) if env_timeline_parts else pd.DataFrame()
    stress_timeline = pd.concat(stress_timeline_parts, ignore_index=True) if stress_timeline_parts else pd.DataFrame()
    selection = pd.DataFrame(selection_rows, columns=MODEL_SELECTION_COLUMNS)
    audit = pd.DataFrame(audit_rows, columns=REGIME_AUDIT_COLUMNS)
    env_scaled = pd.concat(env_scaled_parts).sort_index() if env_scaled_parts else pd.DataFrame()
    stress_scaled = pd.concat(stress_scaled_parts).sort_index() if stress_scaled_parts else pd.DataFrame()

    def build_profile_from_timeline(
        timeline: pd.DataFrame,
        *,
        head: str,
        engine: str,
        model_id: str,
        label_order: list[str],
    ) -> pd.DataFrame:
        if timeline.empty:
            return pd.DataFrame(columns=STATE_PROFILE_COLUMNS)
        observed = [str(label) for label in timeline["state"].dropna().unique()]
        ordered = [label for label in label_order if label in observed] + sorted(label for label in observed if label not in set(label_order))
        label_to_state = {label: idx for idx, label in enumerate(ordered)}
        label_series = (
            timeline.assign(trade_date=lambda x: pd.to_datetime(x["trade_date"], errors="coerce"))
            .set_index("trade_date")["state"]
            .astype(str)
            .sort_index()
        )
        transition = pd.crosstab(label_series.shift(1), label_series, normalize="index")
        rows = []
        for label in ordered:
            group = timeline[timeline["state"].astype(str).eq(label)]
            if group.empty:
                continue
            durs = _label_duration_stats(label_series, label)
            self_transition_prob = (
                float(transition.loc[label, label])
                if label in transition.index and label in transition.columns
                else np.nan
            )
            rows.append(
                {
                    "head": head,
                    "engine": engine,
                    "state": label_to_state[label],
                    "economic_label": label,
                    "n_obs": int(len(group)),
                    "share": float(len(group) / max(len(timeline), 1)),
                    "avg_duration_days": durs["avg_duration_days"],
                    "median_duration_days": durs["median_duration_days"],
                    "self_transition_prob": self_transition_prob,
                    "mean_probability": float(group["probability"].mean()),
                    "profile_score": pd.NA,
                    "model_id": model_id,
                    "target_min_avg_duration_days": pd.NA,
                    "stability_status": pd.NA,
                    "passes_stability_gate": pd.NA,
                }
            )
        return pd.DataFrame(rows, columns=STATE_PROFILE_COLUMNS)

    env_profile = build_profile_from_timeline(
        env_timeline,
        head="environment",
        engine="t_hmm",
        model_id="rolling_environment_t_hmm",
        label_order=list(cfg.get("environment_head", {}).get("labels", [])),
    )
    stress_profile = build_profile_from_timeline(
        stress_timeline,
        head="stress_overlay",
        engine="wasserstein",
        model_id="rolling_stress_wasserstein",
        label_order=[
            str(cfg.get("stress_overlay_head", {}).get("positive_label", "S_STRESS_HighVolMarginLiquidity")),
            "S_STRESS_Normal",
        ],
    )

    transition_states = sorted(env_timeline["state"].dropna().unique()) if not env_timeline.empty else []
    transition_matrix = (
        pd.crosstab(env_timeline["state"].shift(1), env_timeline["state"], normalize="index")
        .reindex(index=transition_states, columns=transition_states)
        .fillna(0.0)
        .reset_index(names="from_state")
        if transition_states
        else pd.DataFrame()
    )
    return {
        "environment_regime_probabilities": env_prob,
        "environment_benchmark_probabilities": env_bench,
        "stress_overlay_probabilities": stress_prob,
        "stress_t_hmm_benchmark_probabilities": stress_bench_hmm,
        "stress_t_mixture_benchmark_probabilities": stress_bench_mix,
        "environment_regime_timeline": env_timeline,
        "stress_regime_timeline": stress_timeline,
        "state_profile": (
            pd.concat([part for part in [env_profile, stress_profile] if not part.empty], ignore_index=True)
            if not env_profile.empty or not stress_profile.empty
            else pd.DataFrame(columns=STATE_PROFILE_COLUMNS)
        ),
        "transition_matrix": transition_matrix,
        "model_selection_report": selection,
        "garch_fit_summary": pd.DataFrame(garch_rows),
        "garch_conditional_volatility": pd.concat(cond_vol_parts).sort_index() if cond_vol_parts else pd.DataFrame(),
        "garch_residuals": pd.concat(garch_resid_parts).sort_index() if garch_resid_parts else pd.DataFrame(),
        "garch_standardized_residuals": pd.concat(garch_std_parts).sort_index() if garch_std_parts else pd.DataFrame(),
        "residualisation_diagnostics": pd.DataFrame(residual_diag_rows),
        "residualisation_coefficients": pd.DataFrame(residual_coef_rows),
        "scaling_quality_report": pd.DataFrame(scaling_rows),
        "environment_feature_matrix_scaled": env_scaled,
        "stress_feature_matrix_scaled": stress_scaled,
        "regime_model_audit": audit,
        "selected_model_params": selected_params,
    }


def _entity_label(entity: object) -> str:
    return str(entity).replace("/", "_").replace(" ", "_").lower()


def _entity_runtime_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    runtime = dict(cfg)
    hcfg = cfg.get("stage4_hierarchical", {})
    stage4_base = dict(cfg.get("stage4", {}))
    stage4_base.update(
        {
            "verbose": hcfg.get("verbose", stage4_base.get("verbose", True)),
            "environment_max_garch_features": hcfg.get(
                "environment_max_garch_features",
                stage4_base.get("environment_max_garch_features", 1),
            ),
            "stress_max_garch_features": hcfg.get(
                "stress_max_garch_features",
                stage4_base.get("stress_max_garch_features", 1),
            ),
            "garch_min_obs": hcfg.get("garch_min_obs", stage4_base.get("garch_min_obs", 252)),
            "min_state_share": hcfg.get("min_state_share", stage4_base.get("min_state_share", 0.03)),
            "max_state_share": hcfg.get("max_state_share", stage4_base.get("max_state_share", 0.90)),
            "environment_t_hmm": hcfg.get("environment_t_hmm", stage4_base.get("environment_t_hmm", {})),
            "environment_t_mixture": hcfg.get("environment_t_mixture", stage4_base.get("environment_t_mixture", {})),
            "stress_wasserstein": hcfg.get("stress_wasserstein", stage4_base.get("stress_wasserstein", {})),
            "stress_t_hmm": hcfg.get("stress_t_hmm", stage4_base.get("stress_t_hmm", {})),
            "stress_t_mixture": hcfg.get("stress_t_mixture", stage4_base.get("stress_t_mixture", {})),
        }
    )
    runtime["stage4"] = stage4_base
    return runtime


def _append_entity_audit(
    rows: list[dict[str, Any]],
    *,
    dates: pd.DatetimeIndex,
    scope: str,
    sector: object,
    instrument: object,
    head: str,
    engine: str,
    model_id: str,
    fit_start: pd.Timestamp,
    fit_end: pd.Timestamp,
    n_train: int,
    n_features: int,
    status: str = "ok",
    notes: str = "",
) -> None:
    if dates.empty:
        return
    for date in dates:
        rows.append(
            {
                **_entity_key_values(scope, sector, instrument),
                "trade_date": date.date().isoformat(),
                "head": head,
                "engine": engine,
                "model_id": model_id,
                "fit_start": fit_start.date().isoformat(),
                "fit_end": fit_end.date().isoformat(),
                "prediction_start": dates.min().date().isoformat(),
                "prediction_end": dates.max().date().isoformat(),
                "is_oos": bool(date > fit_end),
                "is_filtered": True,
                "n_train": n_train,
                "n_features": n_features,
                "status": status,
                "notes": notes,
            }
        )


def _entity_profile_from_timeline(
    timeline: pd.DataFrame,
    *,
    scope: str,
    sector: object,
    instrument: object,
    head: str,
    engine: str,
    model_id: str,
    label_order: list[str],
    target_min_avg_duration_days: float | None = None,
    min_self_transition_prob: float | None = None,
    stability_status: str | None = None,
) -> pd.DataFrame:
    if timeline.empty:
        return pd.DataFrame(columns=ENTITY_STATE_PROFILE_COLUMNS)
    observed = [str(label) for label in timeline["state"].dropna().unique()]
    ordered = [label for label in label_order if label in observed] + sorted(label for label in observed if label not in set(label_order))
    label_to_state = {label: idx for idx, label in enumerate(ordered)}
    label_series = (
        timeline.assign(trade_date=lambda x: pd.to_datetime(x["trade_date"], errors="coerce"))
        .set_index("trade_date")["state"]
        .astype(str)
        .sort_index()
    )
    transition = pd.crosstab(label_series.shift(1), label_series, normalize="index")
    rows = []
    for label in ordered:
        group = timeline[timeline["state"].astype(str).eq(label)]
        if group.empty:
            continue
        durs = _label_duration_stats(label_series, label)
        self_transition_prob = float(transition.loc[label, label]) if label in transition.index and label in transition.columns else np.nan
        passes_stability = pd.NA
        if target_min_avg_duration_days is not None and min_self_transition_prob is not None:
            passes_stability = bool(
                durs["avg_duration_days"] >= target_min_avg_duration_days
                and self_transition_prob >= min_self_transition_prob
            )
        rows.append(
            {
                **_entity_key_values(scope, sector, instrument),
                "head": head,
                "engine": engine,
                "state": label_to_state[label],
                "economic_label": label,
                "n_obs": int(len(group)),
                "share": float(len(group) / max(len(timeline), 1)),
                "avg_duration_days": durs["avg_duration_days"],
                "median_duration_days": durs["median_duration_days"],
                "self_transition_prob": self_transition_prob,
                "mean_probability": float(group["probability"].mean()),
                "profile_score": pd.NA,
                "model_id": model_id,
                "target_min_avg_duration_days": target_min_avg_duration_days if target_min_avg_duration_days is not None else pd.NA,
                "stability_status": stability_status if stability_status is not None else pd.NA,
                "passes_stability_gate": passes_stability,
            }
        )
    return pd.DataFrame(rows, columns=ENTITY_STATE_PROFILE_COLUMNS)


def _timeline_switch_stats(timeline: pd.DataFrame) -> dict[str, float]:
    if timeline.empty or "state" not in timeline:
        return {"switch_count": 0, "avg_run_days": np.nan, "state_count": 0}
    states = timeline.sort_values("trade_date")["state"].astype(str).to_numpy()
    if states.size == 0:
        return {"switch_count": 0, "avg_run_days": np.nan, "state_count": 0}
    switch_count = int(np.sum(states[1:] != states[:-1])) if states.size > 1 else 0
    lengths = _run_lengths(states.tolist())
    return {
        "switch_count": switch_count,
        "avg_run_days": float(np.mean(lengths)) if lengths else np.nan,
        "state_count": int(pd.Series(states).nunique()),
    }


def _environment_stability_report_row(
    profile: pd.DataFrame,
    raw_timeline: pd.DataFrame,
    stabilized_timeline: pd.DataFrame,
    *,
    scope: str,
    sector: object,
    instrument: object,
    target_min_avg_duration_days: float,
    min_dwell_days: int,
    stability_status: str,
    feature_role_fast_share: float,
) -> dict[str, Any]:
    env_profile = profile[profile["head"].astype(str).eq("environment")].copy()
    for column in ["share", "avg_duration_days", "median_duration_days", "self_transition_prob"]:
        if column in env_profile:
            env_profile[column] = pd.to_numeric(env_profile[column], errors="coerce")
    raw_stats = _timeline_switch_stats(raw_timeline)
    stable_stats = _timeline_switch_stats(stabilized_timeline)
    passes = (
        not env_profile.empty
        and bool(env_profile["avg_duration_days"].ge(target_min_avg_duration_days).all())
        and bool(env_profile["self_transition_prob"].ge(0.80).all())
    )
    return {
        **_entity_key_values(scope, sector, instrument),
        "target_min_avg_duration_days": target_min_avg_duration_days,
        "min_dwell_days": min_dwell_days,
        "stability_status": stability_status,
        "passes_stability_gate": passes,
        "state_count": int(env_profile["economic_label"].nunique()) if not env_profile.empty else 0,
        "min_state_share": float(env_profile["share"].min()) if not env_profile.empty else np.nan,
        "max_state_share": float(env_profile["share"].max()) if not env_profile.empty else np.nan,
        "min_avg_duration_days": float(env_profile["avg_duration_days"].min()) if not env_profile.empty else np.nan,
        "min_median_duration_days": float(env_profile["median_duration_days"].min()) if not env_profile.empty else np.nan,
        "min_self_transition_prob": float(env_profile["self_transition_prob"].min()) if not env_profile.empty else np.nan,
        "raw_switch_count": raw_stats["switch_count"],
        "raw_avg_run_days": raw_stats["avg_run_days"],
        "stabilized_switch_count": stable_stats["switch_count"],
        "stabilized_avg_run_days": stable_stats["avg_run_days"],
        "feature_role_fast_share": feature_role_fast_share,
    }


def _load_previous_entity_environment_timeline(project_root: Path, scope: str) -> pd.DataFrame:
    if scope == "instrument":
        path = project_root / "outputs" / "stage4c_instrument_regime" / "instrument_environment_timeline.parquet"
    elif scope == "sector":
        path = project_root / "outputs" / "stage4b_sector_regime" / "sector_environment_timeline.parquet"
    else:
        return pd.DataFrame(columns=ENTITY_TIMELINE_COLUMNS)
    if not path.exists():
        return pd.DataFrame(columns=ENTITY_TIMELINE_COLUMNS)
    try:
        return pd.read_parquet(path)
    except Exception:
        return pd.DataFrame(columns=ENTITY_TIMELINE_COLUMNS)


def _build_environment_v1_v2_comparison(
    previous: pd.DataFrame,
    current: pd.DataFrame,
    stability: pd.DataFrame,
) -> pd.DataFrame:
    if current.empty:
        return pd.DataFrame(columns=ENTITY_ENVIRONMENT_COMPARISON_COLUMNS)
    rows = []
    def key_value(value: object) -> str:
        return "" if pd.isna(value) else str(value)

    def entity_key(row: dict[str, Any]) -> tuple[str, str, str]:
        return (key_value(row.get("scope")), key_value(row.get("sector")), key_value(row.get("instrument")))

    stability_lookup = {}
    if not stability.empty:
        for row in stability.to_dict("records"):
            stability_lookup[entity_key(row)] = row
    for (scope, sector, instrument), group in current.groupby(["scope", "sector", "instrument"], dropna=False, sort=True):
        previous_group = pd.DataFrame()
        if not previous.empty:
            prev_scope = previous.get("scope", pd.Series(dtype=object, index=previous.index)).map(key_value).eq(key_value(scope))
            prev_sector = previous.get("sector", pd.Series(dtype=object, index=previous.index)).map(key_value).eq(key_value(sector))
            prev_instrument = previous.get("instrument", pd.Series(dtype=object, index=previous.index)).map(key_value).eq(key_value(instrument))
            if key_value(scope) == "sector":
                previous_group = previous[prev_scope & prev_sector]
            else:
                previous_group = previous[prev_scope & prev_instrument]
        prev_stats = _timeline_switch_stats(previous_group)
        curr_stats = _timeline_switch_stats(group)
        stable_row = stability_lookup.get((key_value(scope), key_value(sector), key_value(instrument)), {})
        rows.append(
            {
                "scope": scope,
                "sector": sector,
                "instrument": instrument,
                "previous_available": not previous_group.empty,
                "v1_switch_count": prev_stats["switch_count"] if not previous_group.empty else pd.NA,
                "v1_avg_run_days": prev_stats["avg_run_days"] if not previous_group.empty else pd.NA,
                "v1_state_count": prev_stats["state_count"] if not previous_group.empty else pd.NA,
                "v2_switch_count": curr_stats["switch_count"],
                "v2_avg_run_days": curr_stats["avg_run_days"],
                "v2_state_count": curr_stats["state_count"],
                "target_min_avg_duration_days": stable_row.get("target_min_avg_duration_days", pd.NA),
                "stability_status": stable_row.get("stability_status", pd.NA),
            }
        )
    return pd.DataFrame(rows, columns=ENTITY_ENVIRONMENT_COMPARISON_COLUMNS)


def _build_one_entity_regime(
    feature_panel: pd.DataFrame,
    cfg: dict[str, Any],
    *,
    project_root: Path,
    scope: str,
    sector: object = pd.NA,
    instrument: object = pd.NA,
) -> dict[str, Any]:
    hcfg = cfg.get("stage4_hierarchical", {})
    initial_train_end = str(hcfg.get("initial_train_end", "2018-12-31"))
    refit_frequency = str(hcfg.get("refit_frequency", "yearly"))
    min_train = int(hcfg.get("min_train_observations", 504))
    matrix, groups = _entity_matrix_and_groups(feature_panel, scope=scope, sector=sector, instrument=instrument)
    if matrix.empty:
        return {}
    env_features, env_feature_report = _select_entity_features(matrix, groups, cfg, scope=scope, head="environment", sector=sector, instrument=instrument)
    stress_features, stress_feature_report = _select_entity_features(matrix, groups, cfg, scope=scope, head="stress", sector=sector, instrument=instrument)
    env_max_features = int(hcfg.get(f"{scope}_environment_max_features", 12))
    feature_role_fast_share = _environment_fast_feature_share(env_feature_report, max_features=env_max_features)
    target_min_avg_duration_days = _target_environment_duration(
        cfg,
        scope=scope,
        sector=sector,
        feature_role_fast_share=feature_role_fast_share,
    )
    min_dwell_days = max(3, int(round(target_min_avg_duration_days / 3.0)))
    min_median_duration_days = float(min_dwell_days)
    stabilization_spec = _environment_stabilization_spec(cfg, scope=scope)
    slices = _prediction_slices(matrix.index, initial_train_end, refit_frequency)
    entity_name = instrument if scope == "instrument" else sector
    _stage4_log(
        f"{scope}={entity_name}: env_features={len(env_features)} stress_features={len(stress_features)} slices={len(slices)}",
        cfg,
    )
    if not env_features or not stress_features or not slices:
        return {
            "feature_selection": pd.concat([env_feature_report, stress_feature_report], ignore_index=True),
            "feature_role_report": pd.concat([env_feature_report, stress_feature_report], ignore_index=True),
            "notes": [f"{scope}={entity_name} skipped due to missing features or OOS slices."],
        }

    runtime_cfg = _entity_runtime_cfg(cfg)
    env_prob_parts: list[pd.DataFrame] = []
    env_bench_prob_parts: list[pd.DataFrame] = []
    stress_prob_parts: list[pd.DataFrame] = []
    stress_bench_hmm_parts: list[pd.DataFrame] = []
    stress_bench_mix_parts: list[pd.DataFrame] = []
    env_timeline_parts: list[pd.DataFrame] = []
    env_raw_timeline_parts: list[pd.DataFrame] = []
    stress_timeline_parts: list[pd.DataFrame] = []
    env_slice_stability_statuses: list[str] = []
    selection_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    garch_rows: list[dict[str, Any]] = []
    residual_diag_rows: list[dict[str, Any]] = []
    residual_coef_rows: list[dict[str, Any]] = []
    scaling_rows: list[dict[str, Any]] = []
    env_scaled_parts: list[pd.DataFrame] = []
    stress_scaled_parts: list[pd.DataFrame] = []
    cond_vol_parts: list[pd.DataFrame] = []
    garch_resid_parts: list[pd.DataFrame] = []
    garch_std_parts: list[pd.DataFrame] = []
    selected_params: dict[str, list[dict[str, Any]]] = {
        "environment_t_hmm": [],
        "environment_t_mixture": [],
        "stress_wasserstein": [],
        "stress_t_hmm": [],
        "stress_t_mixture": [],
    }

    for slice_idx, (fit_end, pred_dates) in enumerate(slices, start=1):
        fit_start = matrix.index.min()
        env_train, env_pred = _train_pred_fill(matrix, env_features, fit_end, pred_dates)
        stress_train, stress_pred = _train_pred_fill(matrix, stress_features, fit_end, pred_dates)
        if len(env_train) < min_train or len(stress_train) < min_train:
            continue
        env_train, env_pred, rows, cond, resid, std = _apply_garch_preprocess(
            env_train,
            env_pred,
            env_features,
            project_root=project_root,
            cfg=runtime_cfg,
            fit_end=fit_end,
            head="environment",
        )
        garch_rows.extend(_entity_enrich_rows(rows, scope=scope, sector=sector, instrument=instrument))
        cond_vol_parts.append(
            _entity_long_feature_values(cond, scope=scope, sector=sector, instrument=instrument, head="environment")
        )
        garch_resid_parts.append(
            _entity_long_feature_values(resid, scope=scope, sector=sector, instrument=instrument, head="environment")
        )
        garch_std_parts.append(
            _entity_long_feature_values(std, scope=scope, sector=sector, instrument=instrument, head="environment")
        )

        stress_train, stress_pred, rows, cond, resid, std = _apply_garch_preprocess(
            stress_train,
            stress_pred,
            stress_features,
            project_root=project_root,
            cfg=runtime_cfg,
            fit_end=fit_end,
            head="stress_overlay",
        )
        garch_rows.extend(_entity_enrich_rows(rows, scope=scope, sector=sector, instrument=instrument))
        cond_vol_parts.append(
            _entity_long_feature_values(cond, scope=scope, sector=sector, instrument=instrument, head="stress_overlay")
        )
        garch_resid_parts.append(
            _entity_long_feature_values(resid, scope=scope, sector=sector, instrument=instrument, head="stress_overlay")
        )
        garch_std_parts.append(
            _entity_long_feature_values(std, scope=scope, sector=sector, instrument=instrument, head="stress_overlay")
        )

        env_train, env_pred, diag, coefs = _residualize_entity_train_pred(env_train, env_pred, f"{scope}_environment")
        residual_diag_rows.extend(_entity_enrich_rows(diag, scope=scope, sector=sector, instrument=instrument))
        residual_coef_rows.extend(_entity_enrich_rows(coefs, scope=scope, sector=sector, instrument=instrument))
        stress_train, stress_pred, diag, coefs = _residualize_entity_train_pred(stress_train, stress_pred, f"{scope}_stress_overlay")
        residual_diag_rows.extend(_entity_enrich_rows(diag, scope=scope, sector=sector, instrument=instrument))
        residual_coef_rows.extend(_entity_enrich_rows(coefs, scope=scope, sector=sector, instrument=instrument))

        env_train_scaled, env_pred_scaled, rows = _robust_scale_train_pred(env_train, env_pred, f"{scope}_environment", fit_end)
        scaling_rows.extend(_entity_enrich_rows(rows, scope=scope, sector=sector, instrument=instrument))
        stress_train_scaled, stress_pred_scaled, rows = _robust_scale_train_pred(stress_train, stress_pred, f"{scope}_stress_overlay", fit_end)
        scaling_rows.extend(_entity_enrich_rows(rows, scope=scope, sector=sector, instrument=instrument))
        env_scaled_parts.append(
            _entity_long_feature_values(env_pred_scaled, scope=scope, sector=sector, instrument=instrument, head="environment")
        )
        stress_scaled_parts.append(
            _entity_long_feature_values(stress_pred_scaled, scope=scope, sector=sector, instrument=instrument, head="stress_overlay")
        )

        env_hmm, rows = _select_t_model(
            env_train_scaled,
            runtime_cfg,
            head="environment",
            engine="t_hmm",
            target_min_avg_duration_days=target_min_avg_duration_days,
            min_median_duration_days=min_median_duration_days,
            min_self_transition_prob=stabilization_spec["min_self_transition_prob"],
            feature_role_fast_share=feature_role_fast_share,
            min_state_share=stabilization_spec["min_state_share"],
            max_state_share=stabilization_spec["max_state_share"],
        )
        env_selected_row = next((row for row in rows if bool(row.get("selected"))), {})
        env_stability_status = str(env_selected_row.get("stability_status", "unknown"))
        env_slice_stability_statuses.append(env_stability_status)
        env_model_id = f"{scope}_{_entity_label(entity_name)}_environment_t_hmm_fit_{fit_end.date().isoformat()}"
        for item in rows:
            enriched = {**_entity_key_values(scope, sector, instrument), **item}
            enriched["run_id"] = f"{env_model_id}_{item.get('run_id', '')}"
            selection_rows.append(enriched)
        env_oos = pd.DataFrame(
            _filter_hmm_oos(env_hmm, env_pred_scaled.to_numpy(dtype="float64")),
            index=pred_dates,
            columns=[f"state_{i}" for i in range(env_hmm.k)],
        )
        env_map = _environment_label_map(env_hmm, list(env_train_scaled.columns))
        env_prob_parts.append(
            _entity_probability_long(
                env_oos,
                env_map,
                scope=scope,
                sector=sector,
                instrument=instrument,
                head="environment",
                model_id=env_model_id,
            )
        )
        env_raw_timeline = _entity_timeline_from_prob(
            env_oos,
            env_map,
            scope=scope,
            sector=sector,
            instrument=instrument,
            head="environment",
            engine="t_hmm",
            model_id=env_model_id,
        )
        env_raw_timeline_parts.append(env_raw_timeline)
        stable_state_ids, stable_probability = _stabilized_state_path(
            env_oos,
            switch_margin=stabilization_spec["switch_margin"],
            current_state_min_probability=stabilization_spec["current_state_min_probability"],
            min_dwell_days=min_dwell_days,
        )
        env_timeline_parts.append(
            _entity_timeline_from_state_ids(
                stable_state_ids,
                stable_probability,
                pd.DatetimeIndex(pred_dates),
                env_map,
                scope=scope,
                sector=sector,
                instrument=instrument,
                head="environment",
                engine="t_hmm",
                model_id=env_model_id,
            )
        )
        selected_params["environment_t_hmm"].append(
            {
                "scope": scope,
                "sector": None if pd.isna(sector) else str(sector),
                "instrument": None if pd.isna(instrument) else str(instrument),
                "fit_end": fit_end.date().isoformat(),
                "k": env_hmm.k,
                "df": env_hmm.df,
                "seed": env_hmm.seed,
                "transition": env_hmm.transition.tolist(),
                "features": list(env_train_scaled.columns),
                "label_map": {str(k): v for k, v in env_map.items()},
                "target_min_avg_duration_days": target_min_avg_duration_days,
                "min_dwell_days": min_dwell_days,
                "stability_status": env_stability_status,
                "feature_role_fast_share": feature_role_fast_share,
            }
        )
        _append_entity_audit(
            audit_rows,
            dates=pred_dates,
            scope=scope,
            sector=sector,
            instrument=instrument,
            head="environment",
            engine="t_hmm",
            model_id=env_model_id,
            fit_start=fit_start,
            fit_end=fit_end,
            n_train=len(env_train_scaled),
            n_features=env_train_scaled.shape[1],
        )

        env_mix, rows = _select_t_model(
            env_train_scaled,
            runtime_cfg,
            head="environment",
            engine="t_mixture",
            target_min_avg_duration_days=target_min_avg_duration_days,
            min_median_duration_days=min_median_duration_days,
            min_self_transition_prob=stabilization_spec["min_self_transition_prob"],
            feature_role_fast_share=feature_role_fast_share,
            min_state_share=stabilization_spec["min_state_share"],
            max_state_share=stabilization_spec["max_state_share"],
        )
        env_mix_selected_row = next((row for row in rows if bool(row.get("selected"))), {})
        env_mix_model_id = f"{scope}_{_entity_label(entity_name)}_environment_t_mixture_fit_{fit_end.date().isoformat()}"
        for item in rows:
            enriched = {**_entity_key_values(scope, sector, instrument), **item}
            enriched["run_id"] = f"{env_mix_model_id}_{item.get('run_id', '')}"
            selection_rows.append(enriched)
        env_mix_oos = pd.DataFrame(
            _mixture_oos(env_mix, env_pred_scaled.to_numpy(dtype="float64")),
            index=pred_dates,
            columns=[f"state_{i}" for i in range(env_mix.k)],
        )
        env_mix_map = _environment_label_map(env_mix, list(env_train_scaled.columns))
        env_bench_prob_parts.append(
            _entity_probability_long(
                env_mix_oos,
                env_mix_map,
                scope=scope,
                sector=sector,
                instrument=instrument,
                head="environment_benchmark",
                model_id=env_mix_model_id,
            )
        )
        selected_params["environment_t_mixture"].append(
            {
                "scope": scope,
                "sector": None if pd.isna(sector) else str(sector),
                "instrument": None if pd.isna(instrument) else str(instrument),
                "fit_end": fit_end.date().isoformat(),
                "k": env_mix.k,
                "df": env_mix.df,
                "seed": env_mix.seed,
                "features": list(env_train_scaled.columns),
                "label_map": {str(k): v for k, v in env_mix_map.items()},
                "target_min_avg_duration_days": target_min_avg_duration_days,
                "stability_status": str(env_mix_selected_row.get("stability_status", "unknown")),
                "feature_role_fast_share": feature_role_fast_share,
            }
        )

        stress_prob, stress_train_prob, rows, metadata = _stress_wasserstein_oos(stress_train_scaled, stress_pred_scaled, runtime_cfg, fit_end=fit_end)
        if stress_prob.empty or stress_prob.shape[1] == 0:
            continue
        stress_model_id = f"{scope}_{_entity_label(entity_name)}_stress_wasserstein_fit_{fit_end.date().isoformat()}"
        for item in rows:
            enriched = {**_entity_key_values(scope, sector, instrument), **item}
            enriched["run_id"] = f"{stress_model_id}_{item.get('run_id', '')}"
            selection_rows.append(enriched)
        stress_map = _stress_label_map_from_scores(stress_train_prob, stress_train_scaled.reindex(stress_train_prob.index), stress_prob.shape[1])
        stress_prob_parts.append(
            _entity_probability_long(
                stress_prob,
                stress_map,
                scope=scope,
                sector=sector,
                instrument=instrument,
                head="stress_overlay",
                model_id=stress_model_id,
            )
        )
        stress_timeline_parts.append(
            _entity_timeline_from_prob(
                stress_prob,
                stress_map,
                scope=scope,
                sector=sector,
                instrument=instrument,
                head="stress_overlay",
                engine="wasserstein",
                model_id=stress_model_id,
            )
        )
        selected_params["stress_wasserstein"].append(
            {
                **metadata,
                "scope": scope,
                "sector": None if pd.isna(sector) else str(sector),
                "instrument": None if pd.isna(instrument) else str(instrument),
                "features": list(stress_train_scaled.columns),
            }
        )
        _append_entity_audit(
            audit_rows,
            dates=pred_dates,
            scope=scope,
            sector=sector,
            instrument=instrument,
            head="stress_overlay",
            engine="wasserstein",
            model_id=stress_model_id,
            fit_start=fit_start,
            fit_end=fit_end,
            n_train=len(stress_train_scaled),
            n_features=stress_train_scaled.shape[1],
        )

        stress_hmm, rows = _select_t_model(stress_train_scaled, runtime_cfg, head="stress_overlay", engine="t_hmm")
        stress_hmm_model_id = f"{scope}_{_entity_label(entity_name)}_stress_t_hmm_fit_{fit_end.date().isoformat()}"
        for item in rows:
            enriched = {**_entity_key_values(scope, sector, instrument), **item}
            enriched["run_id"] = f"{stress_hmm_model_id}_{item.get('run_id', '')}"
            selection_rows.append(enriched)
        stress_hmm_oos = pd.DataFrame(
            _filter_hmm_oos(stress_hmm, stress_pred_scaled.to_numpy(dtype="float64")),
            index=pred_dates,
            columns=[f"state_{i}" for i in range(stress_hmm.k)],
        )
        stress_hmm_map = _stress_label_map_from_scores(
            pd.DataFrame(stress_hmm.posterior, index=stress_train_scaled.index, columns=[f"state_{i}" for i in range(stress_hmm.k)]),
            stress_train_scaled,
            stress_hmm.k,
        )
        stress_bench_hmm_parts.append(
            _entity_probability_long(
                stress_hmm_oos,
                stress_hmm_map,
                scope=scope,
                sector=sector,
                instrument=instrument,
                head="stress_overlay_benchmark_t_hmm",
                model_id=stress_hmm_model_id,
            )
        )
        selected_params["stress_t_hmm"].append(
            {
                "scope": scope,
                "sector": None if pd.isna(sector) else str(sector),
                "instrument": None if pd.isna(instrument) else str(instrument),
                "fit_end": fit_end.date().isoformat(),
                "k": stress_hmm.k,
                "df": stress_hmm.df,
                "seed": stress_hmm.seed,
                "transition": stress_hmm.transition.tolist(),
                "features": list(stress_train_scaled.columns),
                "label_map": {str(k): v for k, v in stress_hmm_map.items()},
            }
        )

        stress_mix, rows = _select_t_model(stress_train_scaled, runtime_cfg, head="stress_overlay", engine="t_mixture")
        stress_mix_model_id = f"{scope}_{_entity_label(entity_name)}_stress_t_mixture_fit_{fit_end.date().isoformat()}"
        for item in rows:
            enriched = {**_entity_key_values(scope, sector, instrument), **item}
            enriched["run_id"] = f"{stress_mix_model_id}_{item.get('run_id', '')}"
            selection_rows.append(enriched)
        stress_mix_oos = pd.DataFrame(
            _mixture_oos(stress_mix, stress_pred_scaled.to_numpy(dtype="float64")),
            index=pred_dates,
            columns=[f"state_{i}" for i in range(stress_mix.k)],
        )
        stress_mix_map = _stress_label_map_from_scores(
            pd.DataFrame(stress_mix.posterior, index=stress_train_scaled.index, columns=[f"state_{i}" for i in range(stress_mix.k)]),
            stress_train_scaled,
            stress_mix.k,
        )
        stress_bench_mix_parts.append(
            _entity_probability_long(
                stress_mix_oos,
                stress_mix_map,
                scope=scope,
                sector=sector,
                instrument=instrument,
                head="stress_overlay_benchmark_t_mixture",
                model_id=stress_mix_model_id,
            )
        )
        selected_params["stress_t_mixture"].append(
            {
                "scope": scope,
                "sector": None if pd.isna(sector) else str(sector),
                "instrument": None if pd.isna(instrument) else str(instrument),
                "fit_end": fit_end.date().isoformat(),
                "k": stress_mix.k,
                "df": stress_mix.df,
                "seed": stress_mix.seed,
                "features": list(stress_train_scaled.columns),
                "label_map": {str(k): v for k, v in stress_mix_map.items()},
            }
        )
        _stage4_log(f"  {scope}={entity_name} slice {slice_idx}/{len(slices)} fit_end={fit_end.date()} done", cfg)

    env_timeline = pd.concat(env_timeline_parts, ignore_index=True) if env_timeline_parts else pd.DataFrame(columns=ENTITY_TIMELINE_COLUMNS)
    env_raw_timeline = pd.concat(env_raw_timeline_parts, ignore_index=True) if env_raw_timeline_parts else pd.DataFrame(columns=ENTITY_TIMELINE_COLUMNS)
    stress_timeline = pd.concat(stress_timeline_parts, ignore_index=True) if stress_timeline_parts else pd.DataFrame(columns=ENTITY_TIMELINE_COLUMNS)
    env_entity_stability_status = "pass" if env_slice_stability_statuses and all(status == "pass" for status in env_slice_stability_statuses) else "fallback_failed"
    env_profile = _entity_profile_from_timeline(
        env_timeline,
        scope=scope,
        sector=sector,
        instrument=instrument,
        head="environment",
        engine="t_hmm",
        model_id=f"rolling_{scope}_{_entity_label(entity_name)}_environment_t_hmm",
        label_order=list(cfg.get("environment_head", {}).get("labels", [])),
        target_min_avg_duration_days=target_min_avg_duration_days,
        min_self_transition_prob=stabilization_spec["min_self_transition_prob"],
        stability_status=env_entity_stability_status,
    )
    stress_profile = _entity_profile_from_timeline(
        stress_timeline,
        scope=scope,
        sector=sector,
        instrument=instrument,
        head="stress_overlay",
        engine="wasserstein",
        model_id=f"rolling_{scope}_{_entity_label(entity_name)}_stress_wasserstein",
        label_order=[
            str(cfg.get("stress_overlay_head", {}).get("positive_label", "S_STRESS_HighVolMarginLiquidity")),
            "S_STRESS_Normal",
        ],
    )
    stability_report = pd.DataFrame(
        [
            _environment_stability_report_row(
                env_profile,
                env_raw_timeline,
                env_timeline,
                scope=scope,
                sector=sector,
                instrument=instrument,
                target_min_avg_duration_days=target_min_avg_duration_days,
                min_dwell_days=min_dwell_days,
                stability_status=env_entity_stability_status,
                feature_role_fast_share=feature_role_fast_share,
            )
        ],
        columns=ENTITY_ENVIRONMENT_STABILITY_COLUMNS,
    )
    profile_records: list[dict[str, Any]] = []
    for frame in [env_profile, stress_profile]:
        if not frame.empty:
            profile_records.extend(frame.reindex(columns=ENTITY_STATE_PROFILE_COLUMNS).to_dict("records"))
    state_profile = pd.DataFrame(profile_records, columns=ENTITY_STATE_PROFILE_COLUMNS)
    return {
        "environment_probabilities": pd.concat(env_prob_parts, ignore_index=True) if env_prob_parts else pd.DataFrame(columns=ENTITY_PROBABILITY_COLUMNS),
        "environment_benchmark_probabilities": (
            pd.concat(env_bench_prob_parts, ignore_index=True) if env_bench_prob_parts else pd.DataFrame(columns=ENTITY_PROBABILITY_COLUMNS)
        ),
        "stress_probabilities": pd.concat(stress_prob_parts, ignore_index=True) if stress_prob_parts else pd.DataFrame(columns=ENTITY_PROBABILITY_COLUMNS),
        "stress_t_hmm_benchmark_probabilities": (
            pd.concat(stress_bench_hmm_parts, ignore_index=True) if stress_bench_hmm_parts else pd.DataFrame(columns=ENTITY_PROBABILITY_COLUMNS)
        ),
        "stress_t_mixture_benchmark_probabilities": (
            pd.concat(stress_bench_mix_parts, ignore_index=True) if stress_bench_mix_parts else pd.DataFrame(columns=ENTITY_PROBABILITY_COLUMNS)
        ),
        "environment_timeline": env_timeline,
        "environment_raw_timeline": env_raw_timeline,
        "stress_timeline": stress_timeline,
        "state_profile": state_profile,
        "environment_stability_report": stability_report,
        "model_selection_report": pd.DataFrame(selection_rows, columns=ENTITY_MODEL_SELECTION_COLUMNS),
        "regime_model_audit": pd.DataFrame(audit_rows, columns=ENTITY_AUDIT_COLUMNS),
        "garch_fit_summary": pd.DataFrame(garch_rows),
        "garch_conditional_volatility": (
            pd.concat(cond_vol_parts, ignore_index=True) if cond_vol_parts else pd.DataFrame(columns=ENTITY_FEATURE_VALUE_COLUMNS)
        ),
        "garch_residuals": pd.concat(garch_resid_parts, ignore_index=True) if garch_resid_parts else pd.DataFrame(columns=ENTITY_FEATURE_VALUE_COLUMNS),
        "garch_standardized_residuals": (
            pd.concat(garch_std_parts, ignore_index=True) if garch_std_parts else pd.DataFrame(columns=ENTITY_FEATURE_VALUE_COLUMNS)
        ),
        "residualisation_diagnostics": pd.DataFrame(residual_diag_rows),
        "residualisation_coefficients": pd.DataFrame(residual_coef_rows),
        "scaling_quality_report": pd.DataFrame(scaling_rows),
        "environment_feature_matrix_scaled": (
            pd.concat(env_scaled_parts, ignore_index=True) if env_scaled_parts else pd.DataFrame(columns=ENTITY_FEATURE_VALUE_COLUMNS)
        ),
        "stress_feature_matrix_scaled": (
            pd.concat(stress_scaled_parts, ignore_index=True) if stress_scaled_parts else pd.DataFrame(columns=ENTITY_FEATURE_VALUE_COLUMNS)
        ),
        "feature_selection_report": pd.concat([env_feature_report, stress_feature_report], ignore_index=True),
        "feature_role_report": pd.concat([env_feature_report, stress_feature_report], ignore_index=True),
        "selected_model_params": selected_params,
    }


def _build_entity_regime_dataset(configs: dict[str, dict[str, Any]], *, project_root: Path, scope: str) -> Stage4Build:
    _ensure_local_deps(project_root)
    cfg = configs.get("regime_model", {})
    previous_environment_timeline = _load_previous_entity_environment_timeline(project_root, scope)
    feature_panel = _load_stage3_table(project_root, "regime_feature_panel")
    if feature_panel.empty:
        return Stage4Build(
            tables={
                "environment_probabilities": pd.DataFrame(columns=ENTITY_PROBABILITY_COLUMNS),
                "environment_benchmark_probabilities": pd.DataFrame(columns=ENTITY_PROBABILITY_COLUMNS),
                "stress_probabilities": pd.DataFrame(columns=ENTITY_PROBABILITY_COLUMNS),
                "stress_t_hmm_benchmark_probabilities": pd.DataFrame(columns=ENTITY_PROBABILITY_COLUMNS),
                "stress_t_mixture_benchmark_probabilities": pd.DataFrame(columns=ENTITY_PROBABILITY_COLUMNS),
                "regime_model_audit": pd.DataFrame(columns=ENTITY_AUDIT_COLUMNS),
            },
            json_payloads={},
            markdown={"entity_regime_diagnostics": f"# Stage4 {scope.title()} Regime Diagnostics\n\nStage3 feature panel is empty.\n"},
            notes=[f"Stage4 {scope} regime skipped because Stage3 feature panel is empty."],
        )
    scoped = feature_panel[feature_panel["scope"].astype(str).eq(scope)].copy()
    if scoped.empty:
        return Stage4Build(
            tables={
                "environment_probabilities": pd.DataFrame(columns=ENTITY_PROBABILITY_COLUMNS),
                "environment_benchmark_probabilities": pd.DataFrame(columns=ENTITY_PROBABILITY_COLUMNS),
                "stress_probabilities": pd.DataFrame(columns=ENTITY_PROBABILITY_COLUMNS),
                "stress_t_hmm_benchmark_probabilities": pd.DataFrame(columns=ENTITY_PROBABILITY_COLUMNS),
                "stress_t_mixture_benchmark_probabilities": pd.DataFrame(columns=ENTITY_PROBABILITY_COLUMNS),
                "regime_model_audit": pd.DataFrame(columns=ENTITY_AUDIT_COLUMNS),
            },
            json_payloads={},
            markdown={"entity_regime_diagnostics": f"# Stage4 {scope.title()} Regime Diagnostics\n\nNo {scope} features found.\n"},
            notes=[f"Stage4 {scope} regime skipped because no {scope} features were found."],
        )
    if scope == "sector":
        entities = [(sector, pd.NA) for sector in sorted(scoped["sector"].dropna().astype(str).unique())]
    elif scope == "instrument":
        entities = (
            scoped.loc[:, ["sector", "instrument"]]
            .dropna(subset=["instrument"])
            .drop_duplicates()
            .sort_values(["sector", "instrument"])
            .itertuples(index=False, name=None)
        )
        entities = list(entities)
    else:
        raise ValueError(f"Unsupported entity scope: {scope}")

    _stage4_log(f"building {scope} regimes for {len(entities)} entities", cfg)
    parts: dict[str, list[pd.DataFrame]] = {
        "environment_probabilities": [],
        "environment_benchmark_probabilities": [],
        "stress_probabilities": [],
        "stress_t_hmm_benchmark_probabilities": [],
        "stress_t_mixture_benchmark_probabilities": [],
        "environment_timeline": [],
        "environment_raw_timeline": [],
        "stress_timeline": [],
        "state_profile": [],
        "environment_stability_report": [],
        "model_selection_report": [],
        "regime_model_audit": [],
        "garch_fit_summary": [],
        "garch_conditional_volatility": [],
        "garch_residuals": [],
        "garch_standardized_residuals": [],
        "residualisation_diagnostics": [],
        "residualisation_coefficients": [],
        "scaling_quality_report": [],
        "environment_feature_matrix_scaled": [],
        "stress_feature_matrix_scaled": [],
        "feature_selection_report": [],
        "feature_role_report": [],
    }
    selected_params: dict[str, list[dict[str, Any]]] = {
        "environment_t_hmm": [],
        "environment_t_mixture": [],
        "stress_wasserstein": [],
        "stress_t_hmm": [],
        "stress_t_mixture": [],
    }
    notes: list[str] = []
    worker_count = int(cfg.get("stage4_hierarchical", {}).get(f"{scope}_parallel_workers", 1))
    worker_count = max(1, min(worker_count, len(entities)))
    if worker_count > 1:
        _stage4_log(f"using {worker_count} parallel workers for {scope} regimes", cfg)
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            futures = [
                executor.submit(_build_one_entity_regime, feature_panel, cfg, project_root=project_root, scope=scope, sector=sector, instrument=instrument)
                for sector, instrument in entities
            ]
            entity_results = [future.result() for future in futures]
    else:
        entity_results = [
            _build_one_entity_regime(feature_panel, cfg, project_root=project_root, scope=scope, sector=sector, instrument=instrument)
            for sector, instrument in entities
        ]
    for (sector, instrument), result in zip(entities, entity_results):
        if not result:
            notes.append(f"{scope} {instrument if scope == 'instrument' else sector}: no result.")
            continue
        for key in parts:
            value = result.get(key)
            if isinstance(value, pd.DataFrame) and not value.empty:
                parts[key].append(value)
        params = result.get("selected_model_params", {})
        if isinstance(params, dict):
            selected_params["environment_t_hmm"].extend(params.get("environment_t_hmm", []))
            selected_params["environment_t_mixture"].extend(params.get("environment_t_mixture", []))
            selected_params["stress_wasserstein"].extend(params.get("stress_wasserstein", []))
            selected_params["stress_t_hmm"].extend(params.get("stress_t_hmm", []))
            selected_params["stress_t_mixture"].extend(params.get("stress_t_mixture", []))
        notes.extend(result.get("notes", []))

    tables = {
        key: pd.concat(value, ignore_index=True) if value else pd.DataFrame()
        for key, value in parts.items()
    }
    for key, columns in {
        "environment_probabilities": ENTITY_PROBABILITY_COLUMNS,
        "environment_benchmark_probabilities": ENTITY_PROBABILITY_COLUMNS,
        "stress_probabilities": ENTITY_PROBABILITY_COLUMNS,
        "stress_t_hmm_benchmark_probabilities": ENTITY_PROBABILITY_COLUMNS,
        "stress_t_mixture_benchmark_probabilities": ENTITY_PROBABILITY_COLUMNS,
        "environment_timeline": ENTITY_TIMELINE_COLUMNS,
        "environment_raw_timeline": ENTITY_TIMELINE_COLUMNS,
        "stress_timeline": ENTITY_TIMELINE_COLUMNS,
        "state_profile": ENTITY_STATE_PROFILE_COLUMNS,
        "environment_stability_report": ENTITY_ENVIRONMENT_STABILITY_COLUMNS,
        "model_selection_report": ENTITY_MODEL_SELECTION_COLUMNS,
        "regime_model_audit": ENTITY_AUDIT_COLUMNS,
        "garch_conditional_volatility": ENTITY_FEATURE_VALUE_COLUMNS,
        "garch_residuals": ENTITY_FEATURE_VALUE_COLUMNS,
        "garch_standardized_residuals": ENTITY_FEATURE_VALUE_COLUMNS,
        "environment_feature_matrix_scaled": ENTITY_FEATURE_VALUE_COLUMNS,
        "stress_feature_matrix_scaled": ENTITY_FEATURE_VALUE_COLUMNS,
        "feature_selection_report": ENTITY_FEATURE_SELECTION_COLUMNS,
        "feature_role_report": ENTITY_FEATURE_SELECTION_COLUMNS,
    }.items():
        tables[key] = tables.get(key, pd.DataFrame()).reindex(columns=columns)
    tables["environment_v1_v2_comparison"] = _build_environment_v1_v2_comparison(
        previous_environment_timeline,
        tables["environment_timeline"],
        tables["environment_stability_report"],
    )
    audit = tables["regime_model_audit"]
    profile = tables["state_profile"]
    selected = tables["model_selection_report"]
    diagnostics = [
        f"# Stage4 {scope.title()} Regime Diagnostics",
        "",
        "Entity-level regimes use the same experimental family as Stage4A.",
        "Preprocessing uses GARCH shock extraction, entity-aware residualisation, and robust scaling.",
        "Environment primary is Student-t HMM with Student-t mixture benchmark.",
        "Stress primary is rolling Wasserstein distance with stress T-HMM and Student-t mixture benchmarks.",
        "Protocol is expanding OOS refit with filtered probabilities only.",
        "",
        f"Entities: {len(entities)}",
        f"Probability rows: environment={len(tables['environment_probabilities'])}, stress={len(tables['stress_probabilities'])}",
        f"Audit rows: {len(audit)}",
        f"All OOS: {bool(audit['is_oos'].all()) if not audit.empty else False}",
        f"All filtered: {bool(audit['is_filtered'].all()) if not audit.empty else False}",
        "",
        "## State Profile",
        "",
        profile.head(80).to_markdown(index=False) if not profile.empty else "No state profile.",
        "",
        "## Selected Models",
        "",
        selected[selected["selected"].astype(bool)].head(80).to_markdown(index=False) if not selected.empty else "No model selection rows.",
    ]
    notes = [
        f"Stage4 {scope} regime uses Stage3 scope={scope} features.",
        "Environment primary model is Student-t HMM; Student-t mixture benchmark is written.",
        "Stress primary model is rolling Wasserstein distance; stress T-HMM and Student-t mixture benchmarks are written.",
        "Entity-level preprocessing uses GARCH shock extraction, entity-aware residualisation, and robust scaling.",
        *notes,
    ]
    return Stage4Build(
        tables=tables,
        json_payloads={"selected_model_params": selected_params},
        markdown={"entity_regime_diagnostics": "\n".join(diagnostics)},
        notes=notes,
    )


def build_stage4_sector_dataset(configs: dict[str, dict[str, Any]], *, project_root: Path) -> Stage4Build:
    return _build_entity_regime_dataset(configs, project_root=project_root, scope="sector")


def build_stage4_instrument_dataset(configs: dict[str, dict[str, Any]], *, project_root: Path) -> Stage4Build:
    return _build_entity_regime_dataset(configs, project_root=project_root, scope="instrument")


def build_stage4_dataset(configs: dict[str, dict[str, Any]], *, project_root: Path) -> Stage4Build:
    _ensure_local_deps(project_root)
    feature_panel = _load_stage3_table(project_root, "regime_feature_panel")
    if feature_panel.empty:
        empty_probs = empty_frame(REGIME_PROBABILITY_COLUMNS)
        return Stage4Build(
            tables={
                "environment_regime_probabilities": empty_probs,
                "stress_overlay_probabilities": empty_probs,
                "state_profile": pd.DataFrame(columns=STATE_PROFILE_COLUMNS),
                "transition_matrix": pd.DataFrame(),
                "regime_model_audit": pd.DataFrame(columns=REGIME_AUDIT_COLUMNS),
            },
            json_payloads={},
            markdown={"regime_diagnostics": "# Regime Diagnostics\n\nStage3 feature panel is empty.\n"},
            notes=["Stage4 skipped because Stage3 feature panel is empty."],
        )
    matrix = _feature_matrix(feature_panel)
    groups = _feature_groups(feature_panel)
    result = _build_one_oos_run(matrix, groups, configs.get("regime_model", {}), project_root=project_root)
    profile = result.get("state_profile", pd.DataFrame())
    env_profile = profile.loc[profile["head"].eq("environment")].copy() if not profile.empty and "head" in profile else pd.DataFrame()
    stress_profile = profile.loc[profile["head"].eq("stress_overlay")].copy() if not profile.empty and "head" in profile else pd.DataFrame()
    diagnostics = _build_diagnostics_markdown(
        env_profile,
        stress_profile,
        result.get("model_selection_report", pd.DataFrame()),
        result.get("regime_model_audit", pd.DataFrame()),
    )
    tables = {
        "regime_feature_matrix_raw": matrix,
        **{key: value for key, value in result.items() if isinstance(value, pd.DataFrame)},
    }
    notes = [
        "Stage4 uses expanding OOS refits; all emitted regime probabilities are filtered and audited.",
        "Environment primary model is Student-t HMM; Student-t mixture is written as benchmark.",
        "Stress primary model is rolling Wasserstein distance; stress T-HMM and t-mixture benchmarks are written.",
        "GARCH dependencies are loaded from project-local .deps when needed.",
    ]
    return Stage4Build(
        tables=tables,
        json_payloads={"selected_model_params": result.get("selected_model_params", {})},
        markdown={"regime_diagnostics": diagnostics},
        notes=notes,
    )


def build_empty_environment_probabilities(regime_config: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for state in regime_config.get("environment_head", {}).get("labels", []):
        rows.append(
            {
                "trade_date": pd.NaT,
                "head": "environment",
                "state": state,
                "probability": pd.NA,
                "is_filtered": True,
                "model_id": "pending_fit",
            }
        )
    return pd.DataFrame(rows, columns=REGIME_PROBABILITY_COLUMNS) if rows else empty_frame(REGIME_PROBABILITY_COLUMNS)


def build_empty_stress_probabilities(regime_config: dict[str, Any]) -> pd.DataFrame:
    label = regime_config.get("stress_overlay_head", {}).get("positive_label", "STRESS")
    return pd.DataFrame(
        [
            {
                "trade_date": pd.NaT,
                "head": "stress_overlay",
                "state": label,
                "probability": pd.NA,
                "is_filtered": True,
                "model_id": "pending_fit",
            }
        ],
        columns=REGIME_PROBABILITY_COLUMNS,
    )


def build_state_profile(regime_config: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for state in regime_config.get("environment_head", {}).get("labels", []):
        rows.append(
            {
                "state": state,
                "share": pd.NA,
                "avg_duration_days": pd.NA,
                "economic_label": state,
                "conditional_signal_note": "pending_signal_attribution",
            }
        )
    return pd.DataFrame(rows)


def build_transition_matrix(regime_config: dict[str, Any]) -> pd.DataFrame:
    states = regime_config.get("environment_head", {}).get("labels", [])
    return pd.DataFrame(index=states, columns=states).reset_index(names="from_state")
