"""Stage4 regime models for the CTA pipeline.

This module implements a CTA daily upgrade of the regime_v5 workflow:

- preprocessing: GARCH shock extraction, residualisation, robust scaling
- environment head: Student-t HMM primary, Student-t mixture benchmark
- stress head: rolling Wasserstein distance primary, stress T-HMM / t-mixture benchmarks
- protocol: expanding OOS refits and filtered probabilities only
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import math
import sys
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import gammaln, logsumexp
from scipy.stats import wasserstein_distance
from sklearn.cluster import KMeans

from cta_regime.artifacts import empty_frame
from cta_regime.schemas import REGIME_PROBABILITY_COLUMNS


def _stage4_log(message: str, cfg: dict[str, Any]) -> None:
    if bool(cfg.get("stage4", {}).get("verbose", True)):
        print(f"[Stage4] {message}", flush=True)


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
    "selected",
    "rank",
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


def _initial_labels(x: np.ndarray, k: int, seed: int) -> np.ndarray:
    if x.shape[0] <= k:
        return np.arange(x.shape[0]) % k
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(x)


def _init_mixture_params(x: np.ndarray, k: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    labels = _initial_labels(x, k, seed)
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


def fit_student_t_mixture(x: np.ndarray, *, k: int, df: float, seed: int, max_iter: int, tol: float) -> StudentTMixtureResult:
    n, p = x.shape
    weights, means, variances = _init_mixture_params(x, k, seed)
    posterior = np.full((n, k), 1.0 / k)
    prev = -np.inf
    converged = False
    for iteration in range(1, max_iter + 1):
        weighted = _log_multivariate_t_diag(x, means, variances, df) + np.log(np.maximum(weights, 1e-12))
        norm = logsumexp(weighted, axis=1)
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
    norm = logsumexp(weighted, axis=1)
    posterior = np.exp(weighted - norm[:, None])
    return StudentTMixtureResult(k, df, seed, converged, iteration, float(norm.sum()), weights, means, variances, posterior)


def _forward_backward(log_emission: np.ndarray, initial: np.ndarray, transition: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    n, k = log_emission.shape
    log_initial = np.log(np.maximum(initial, 1e-12))
    log_transition = np.log(np.maximum(transition, 1e-12))
    log_alpha = np.empty((n, k), dtype="float64")
    log_beta = np.zeros((n, k), dtype="float64")
    log_alpha[0] = log_initial + log_emission[0]
    log_alpha[0] -= logsumexp(log_alpha[0])
    for t in range(1, n):
        log_alpha[t] = log_emission[t] + logsumexp(log_alpha[t - 1][:, None] + log_transition, axis=0)
        log_alpha[t] -= logsumexp(log_alpha[t])
    for t in range(n - 2, -1, -1):
        log_beta[t] = logsumexp(log_transition + log_emission[t + 1][None, :] + log_beta[t + 1][None, :], axis=1)
        log_beta[t] -= logsumexp(log_beta[t])
    log_gamma = log_alpha + log_beta
    log_gamma -= logsumexp(log_gamma, axis=1)[:, None]
    gamma = np.exp(log_gamma)
    xi = np.zeros((max(n - 1, 0), k, k), dtype="float64")
    for t in range(n - 1):
        value = log_alpha[t][:, None] + log_transition + log_emission[t + 1][None, :] + log_beta[t + 1][None, :]
        value -= logsumexp(value)
        xi[t] = np.exp(value)
    # approximate normalized loglik from scaling-free alpha recursions
    raw = log_initial + log_emission[0]
    loglik = float(logsumexp(raw))
    for t in range(1, n):
        raw = log_emission[t] + logsumexp(raw[:, None] + log_transition, axis=0)
        loglik += float(logsumexp(raw))
        raw -= logsumexp(raw)
    return gamma, xi, np.exp(log_alpha), loglik


def fit_student_t_hmm(x: np.ndarray, *, k: int, df: float, seed: int, max_iter: int, tol: float, sticky: float) -> StudentTHMMResult:
    n, p = x.shape
    labels = _initial_labels(x, k, seed)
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
        gamma, xi, filtered, loglik = _forward_backward(log_emission, initial, transition)
        posterior = gamma
        if np.isfinite(prev) and abs(loglik - prev) < tol * (1.0 + abs(prev)):
            converged = True
            break
        prev = loglik
        initial = np.maximum(gamma[0], 1e-6)
        initial /= initial.sum()
        transition = xi.sum(axis=0) + sticky * np.eye(k) + 1e-4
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
        score -= logsumexp(score)
        alpha = np.exp(score)
        out.append(alpha.copy())
    return np.vstack(out)


def _mixture_oos(result: StudentTMixtureResult, x_pred: np.ndarray) -> np.ndarray:
    if x_pred.size == 0:
        return np.empty((0, result.k), dtype="float64")
    weighted = _log_multivariate_t_diag(x_pred, result.means, result.variances, result.df) + np.log(np.maximum(result.weights, 1e-12))
    norm = logsumexp(weighted, axis=1)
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


def _count_params_t_hmm(k: int, p: int) -> int:
    return (k - 1) + k * (k - 1) + k * p * 2 + 1


def _count_params_t_mixture(k: int, p: int) -> int:
    return (k - 1) + k * p * 2 + 1


def _model_selection_row(head: str, engine: str, run_id: str, result: StudentTHMMResult | StudentTMixtureResult, x: np.ndarray, selected: bool = False) -> dict[str, Any]:
    labels = result.posterior.argmax(axis=1)
    shares = np.bincount(labels, minlength=result.k) / max(len(labels), 1)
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
        "avg_duration_days": _duration_average(labels),
        "selected": selected,
        "notes": "filtered_t_hmm" if isinstance(result, StudentTHMMResult) else "student_t_mixture_benchmark",
    }


def _select_t_model(
    train_scaled: pd.DataFrame,
    cfg: dict[str, Any],
    *,
    head: str,
    engine: str,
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
    sticky = float(spec.get("sticky", 5.0))
    min_share = float(cfg.get("stage4", {}).get("min_state_share", 0.03))
    max_share = float(cfg.get("stage4", {}).get("max_state_share", 0.85))
    results: list[tuple[str, StudentTHMMResult | StudentTMixtureResult, dict[str, Any]]] = []
    for k in k_values:
        if x.shape[0] <= k:
            continue
        for df in df_values:
            for seed in seeds:
                if engine == "t_mixture":
                    result = fit_student_t_mixture(x, k=k, df=df, seed=seed, max_iter=max_iter, tol=tol)
                else:
                    result = fit_student_t_hmm(x, k=k, df=df, seed=seed, max_iter=max_iter, tol=tol, sticky=sticky)
                run_id = f"{head}_{engine}_k{k}_df{int(df)}_seed{seed}"
                row = _model_selection_row(head, engine, run_id, result, x, selected=False)
                results.append((run_id, result, row))
    if not results:
        raise ValueError(f"No {head} {engine} candidate could be fit.")
    rows = [row for _, _, row in results]
    eligible = [
        item
        for item in results
        if item[2]["min_state_share"] >= min_share and item[2]["max_state_share"] <= max_share
    ]
    pool = eligible or results
    selected = min(pool, key=lambda item: (float(item[2]["bic"]), str(item[0])))
    for row in rows:
        row["selected"] = row["run_id"] == selected[0]
    return selected[1], rows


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
        stress_like = _is_entity_stress_feature(str(feature), group)
        eligible_head = stress_like if head == "stress" else not stress_like
        selected = bool(eligible_head and coverage >= min_coverage and np.isfinite(std) and std > 0.0)
        rows.append(
            {
                **_entity_key_values(scope, sector, instrument),
                "head": head,
                "feature_name": str(feature),
                "feature_group": group,
                "coverage": coverage,
                "std": std,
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
            }
        )
    return pd.DataFrame(rows, columns=ENTITY_STATE_PROFILE_COLUMNS)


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
    slices = _prediction_slices(matrix.index, initial_train_end, refit_frequency)
    entity_name = instrument if scope == "instrument" else sector
    _stage4_log(
        f"{scope}={entity_name}: env_features={len(env_features)} stress_features={len(stress_features)} slices={len(slices)}",
        cfg,
    )
    if not env_features or not stress_features or not slices:
        return {
            "feature_selection": pd.concat([env_feature_report, stress_feature_report], ignore_index=True),
            "notes": [f"{scope}={entity_name} skipped due to missing features or OOS slices."],
        }

    runtime_cfg = _entity_runtime_cfg(cfg)
    env_prob_parts: list[pd.DataFrame] = []
    env_bench_prob_parts: list[pd.DataFrame] = []
    stress_prob_parts: list[pd.DataFrame] = []
    stress_bench_hmm_parts: list[pd.DataFrame] = []
    stress_bench_mix_parts: list[pd.DataFrame] = []
    env_timeline_parts: list[pd.DataFrame] = []
    stress_timeline_parts: list[pd.DataFrame] = []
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

        env_hmm, rows = _select_t_model(env_train_scaled, runtime_cfg, head="environment", engine="t_hmm")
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
        env_timeline_parts.append(
            _entity_timeline_from_prob(
                env_oos,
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

        env_mix, rows = _select_t_model(env_train_scaled, runtime_cfg, head="environment", engine="t_mixture")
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
    stress_timeline = pd.concat(stress_timeline_parts, ignore_index=True) if stress_timeline_parts else pd.DataFrame(columns=ENTITY_TIMELINE_COLUMNS)
    env_profile = _entity_profile_from_timeline(
        env_timeline,
        scope=scope,
        sector=sector,
        instrument=instrument,
        head="environment",
        engine="t_hmm",
        model_id=f"rolling_{scope}_{_entity_label(entity_name)}_environment_t_hmm",
        label_order=list(cfg.get("environment_head", {}).get("labels", [])),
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
        "stress_timeline": stress_timeline,
        "state_profile": pd.concat([env_profile, stress_profile], ignore_index=True),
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
        "selected_model_params": selected_params,
    }


def _build_entity_regime_dataset(configs: dict[str, dict[str, Any]], *, project_root: Path, scope: str) -> Stage4Build:
    _ensure_local_deps(project_root)
    cfg = configs.get("regime_model", {})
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
        "stress_timeline": [],
        "state_profile": [],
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
    }
    selected_params: dict[str, list[dict[str, Any]]] = {
        "environment_t_hmm": [],
        "environment_t_mixture": [],
        "stress_wasserstein": [],
        "stress_t_hmm": [],
        "stress_t_mixture": [],
    }
    notes: list[str] = []
    for sector, instrument in entities:
        result = _build_one_entity_regime(feature_panel, cfg, project_root=project_root, scope=scope, sector=sector, instrument=instrument)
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
        "stress_timeline": ENTITY_TIMELINE_COLUMNS,
        "state_profile": ENTITY_STATE_PROFILE_COLUMNS,
        "model_selection_report": ENTITY_MODEL_SELECTION_COLUMNS,
        "regime_model_audit": ENTITY_AUDIT_COLUMNS,
        "garch_conditional_volatility": ENTITY_FEATURE_VALUE_COLUMNS,
        "garch_residuals": ENTITY_FEATURE_VALUE_COLUMNS,
        "garch_standardized_residuals": ENTITY_FEATURE_VALUE_COLUMNS,
        "environment_feature_matrix_scaled": ENTITY_FEATURE_VALUE_COLUMNS,
        "stress_feature_matrix_scaled": ENTITY_FEATURE_VALUE_COLUMNS,
        "feature_selection_report": ENTITY_FEATURE_SELECTION_COLUMNS,
    }.items():
        tables[key] = tables.get(key, pd.DataFrame()).reindex(columns=columns)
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
