"""Stage4C instrument-level regime interpretation workflow."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


STATE_DRIVER_COLUMNS = [
    "instrument",
    "sector",
    "head",
    "model",
    "state",
    "neutral_state",
    "driver_side",
    "driver_rank",
    "feature_name",
    "feature_group",
    "mean_scaled_value",
    "abs_mean_scaled_value",
    "semantic_family",
    "selected",
    "selected_rank",
]

LABEL_AUDIT_COLUMNS = [
    "instrument",
    "sector",
    "head",
    "model",
    "state",
    "neutral_state",
    "existing_label",
    "state_profile_obs",
    "state_profile_share",
    "state_profile_mean_probability",
    "state_profile_avg_duration_days",
    "state_profile_self_transition_prob",
    "target_min_avg_duration_days",
    "stability_status",
    "passes_stability_gate",
    "suggested_label",
    "label_confidence",
    "label_support_status",
    "top_driver_family_share",
    "primary_benchmark_semantic_agreement",
    "top_positive_drivers",
    "top_negative_drivers",
    "conflict_warnings",
]

MODEL_DISAGREEMENT_COLUMNS = [
    "instrument",
    "sector",
    "head",
    "primary_model",
    "benchmark_model",
    "overlap_dates",
    "dominant_state_match_rate",
    "semantic_group_match_rate",
    "confidence_gap_mean",
    "primary_high_stress_rate",
    "benchmark_high_stress_rate",
    "notes",
]

MODEL_SPECS = [
    {
        "model": "environment_t_hmm",
        "head": "environment",
        "role": "primary",
        "engine": "t_hmm",
        "path": "instrument_environment_probabilities.parquet",
    },
    {
        "model": "environment_t_mixture",
        "head": "environment",
        "role": "benchmark",
        "engine": "t_mixture",
        "path": "instrument_environment_benchmark_probabilities.parquet",
    },
    {
        "model": "stress_wasserstein",
        "head": "stress_overlay",
        "role": "primary",
        "engine": "wasserstein",
        "path": "instrument_stress_probabilities.parquet",
    },
    {
        "model": "stress_t_hmm",
        "head": "stress_overlay",
        "role": "benchmark",
        "engine": "t_hmm",
        "path": "instrument_stress_t_hmm_benchmark_probabilities.parquet",
    },
    {
        "model": "stress_t_mixture",
        "head": "stress_overlay",
        "role": "benchmark",
        "engine": "t_mixture",
        "path": "instrument_stress_t_mixture_benchmark_probabilities.parquet",
    },
]

PRIMARY_MODELS = {"environment": "environment_t_hmm", "stress_overlay": "stress_wasserstein"}

NEUTRAL_PALETTE = [
    "#4c78a8",
    "#f58518",
    "#54a24b",
    "#b279a2",
    "#72b7b2",
    "#e45756",
]

MODEL_TO_ENGINE = {str(spec["model"]): str(spec["engine"]) for spec in MODEL_SPECS}


@dataclass(frozen=True)
class Stage4CInterpretationBuild:
    artifacts: dict[str, Path]
    tables: dict[str, pd.DataFrame]
    notes: list[str]


def semantic_family(feature_name: object, value: object) -> str:
    """Map a signed state driver to a compact economic family."""

    name = str(feature_name).lower()
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(numeric):
        return "Mixed / Unlabeled"

    if any(token in name for token in ["basis", "carry", "backwardation"]):
        return "Carry/Basis Friendly" if numeric > 0 else "Carry Drag / Contango Pressure"
    if "contango" in name:
        return "Carry Drag / Contango Pressure" if numeric > 0 else "Carry/Basis Friendly"
    if any(token in name for token in ["trend", "momentum", "ma_cross", "breakout"]):
        return "Trend Following" if numeric > 0 else "Choppy / Mean-Reverting"
    if any(token in name for token in ["reversal", "choppiness", "overextension", "bollinger"]):
        return "Choppy / Mean-Reverting" if numeric > 0 else "Trend Following"
    if any(
        token in name
        for token in [
            "stress",
            "liquidity",
            "vol",
            "drawdown",
            "margin",
            "limit",
            "turnover",
            "volume",
            "open_interest",
            "oi_",
        ]
    ):
        return "Stress / Liquidity Pressure" if numeric > 0 else "Mixed / Unlabeled"
    return "Mixed / Unlabeled"


def expected_family_from_existing_label(label: object) -> str:
    text = str(label).lower()
    if "trend" in text:
        return "Trend Following"
    if "carry" in text:
        return "Carry/Basis Friendly"
    if "choppy" in text or "range" in text:
        return "Choppy / Mean-Reverting"
    if "stress" in text and "normal" not in text:
        return "Stress / Liquidity Pressure"
    return "Mixed / Unlabeled"


def suggest_state_label(driver_rows: pd.DataFrame, *, top_n: int = 5) -> tuple[str, float]:
    """Suggest an entity-specific state label from top signed drivers."""

    if driver_rows.empty:
        return "Mixed / Unlabeled", 0.0
    top = driver_rows.sort_values(["abs_mean_scaled_value", "feature_name"], ascending=[False, True]).head(top_n)
    usable = top[top["semantic_family"].ne("Mixed / Unlabeled")].copy()
    if usable.empty:
        return "Mixed / Unlabeled", 0.0
    weights = usable.groupby("semantic_family")["abs_mean_scaled_value"].sum().sort_values(ascending=False)
    total = float(top["abs_mean_scaled_value"].sum())
    if total <= 0.0:
        return "Mixed / Unlabeled", 0.0
    return str(weights.index[0]), float(weights.iloc[0] / total)


def _neutral_state_map(states: list[str], head: str, instrument: object = "") -> dict[str, str]:
    prefix = "Stress" if head == "stress_overlay" else "Env"
    letters = [chr(ord("A") + idx) for idx in range(len(states))]
    inst = str(instrument).strip()
    entity_prefix = f"{inst} " if inst else ""
    return {state: f"{entity_prefix}{prefix} {letter}" for state, letter in zip(states, letters)}


def _read_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _write_frame(frame: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def _load_probabilities(stage4c_dir: Path) -> pd.DataFrame:
    parts = []
    for spec in MODEL_SPECS:
        frame = _read_table(stage4c_dir / str(spec["path"]))
        if frame.empty:
            continue
        out = frame.copy()
        out["trade_date"] = pd.to_datetime(out["trade_date"], errors="coerce")
        out["probability"] = pd.to_numeric(out["probability"], errors="coerce")
        out["model"] = spec["model"]
        out["model_role"] = spec["role"]
        out["engine"] = spec["engine"]
        out["head"] = spec["head"]
        parts.append(out)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def dominant_states(probabilities: pd.DataFrame) -> pd.DataFrame:
    if probabilities.empty:
        return pd.DataFrame(
            columns=[
                "trade_date",
                "scope",
                "sector",
                "instrument",
                "head",
                "model",
                "model_role",
                "engine",
                "state",
                "probability",
                "model_id",
            ]
        )
    work = probabilities.dropna(subset=["trade_date", "instrument", "state"]).copy()
    work = work.sort_values(
        ["trade_date", "instrument", "head", "model", "probability", "state"],
        ascending=[True, True, True, True, False, True],
    )
    idx_cols = ["trade_date", "instrument", "head", "model"]
    out = work.drop_duplicates(idx_cols, keep="first")
    return out.loc[
        :,
        [
            "trade_date",
            "scope",
            "sector",
            "instrument",
            "head",
            "model",
            "model_role",
            "engine",
            "state",
            "probability",
            "model_id",
        ],
    ].reset_index(drop=True)


def _load_feature_values(stage4c_dir: Path) -> pd.DataFrame:
    env = _read_table(stage4c_dir / "instrument_environment_feature_matrix_scaled.parquet")
    stress = _read_table(stage4c_dir / "instrument_stress_feature_matrix_scaled.parquet")
    parts = []
    for frame, head in [(env, "environment"), (stress, "stress_overlay")]:
        if frame.empty:
            continue
        out = frame.copy()
        out["trade_date"] = pd.to_datetime(out["trade_date"], errors="coerce")
        out["head"] = head
        out["value"] = pd.to_numeric(out["value"], errors="coerce")
        parts.append(out)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def _load_feature_selection(stage4c_dir: Path) -> pd.DataFrame:
    report = _read_table(stage4c_dir / "instrument_feature_selection_report.csv")
    if report.empty:
        return pd.DataFrame(columns=["instrument", "head", "feature_name", "feature_group", "selected", "rank"])
    out = report.copy()
    out["head"] = out["head"].replace({"stress": "stress_overlay"})
    out["selected"] = out["selected"].astype(str).str.lower().isin(["true", "1", "yes"])
    out["rank"] = pd.to_numeric(out["rank"], errors="coerce")
    return out


def _load_state_profile(stage4c_dir: Path) -> pd.DataFrame:
    profile = _read_table(stage4c_dir / "instrument_state_profile.csv")
    if profile.empty:
        return pd.DataFrame(
            columns=[
                "instrument",
                "sector",
                "head",
                "engine",
                "economic_label",
                "state_profile_obs",
                "state_profile_share",
                "state_profile_mean_probability",
                "state_profile_avg_duration_days",
                "state_profile_self_transition_prob",
                "target_min_avg_duration_days",
                "stability_status",
                "passes_stability_gate",
            ]
        )
    out = profile.copy()
    out["state_profile_obs"] = pd.to_numeric(out.get("n_obs"), errors="coerce")
    out["state_profile_share"] = pd.to_numeric(out.get("share"), errors="coerce")
    out["state_profile_mean_probability"] = pd.to_numeric(out.get("mean_probability"), errors="coerce")
    out["state_profile_avg_duration_days"] = pd.to_numeric(out.get("avg_duration_days"), errors="coerce")
    out["state_profile_self_transition_prob"] = pd.to_numeric(out.get("self_transition_prob"), errors="coerce")
    out["target_min_avg_duration_days"] = pd.to_numeric(out.get("target_min_avg_duration_days"), errors="coerce")
    if "stability_status" not in out:
        out["stability_status"] = pd.NA
    if "passes_stability_gate" not in out:
        out["passes_stability_gate"] = pd.NA
    return out.rename(columns={"economic_label": "existing_label"}).reindex(
        columns=[
            "instrument",
            "sector",
            "head",
            "engine",
            "existing_label",
            "state_profile_obs",
            "state_profile_share",
            "state_profile_mean_probability",
            "state_profile_avg_duration_days",
            "state_profile_self_transition_prob",
            "target_min_avg_duration_days",
            "stability_status",
            "passes_stability_gate",
        ]
    )


def _load_timelines(stage4c_dir: Path) -> pd.DataFrame:
    parts = []
    for path, model in [
        ("instrument_environment_timeline.parquet", "environment_t_hmm"),
        ("instrument_stress_timeline.parquet", "stress_wasserstein"),
    ]:
        frame = _read_table(stage4c_dir / path)
        if frame.empty:
            continue
        out = frame.copy()
        out["trade_date"] = pd.to_datetime(out["trade_date"], errors="coerce")
        out["model"] = model
        parts.append(out)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def _load_selected_model_params(stage4c_dir: Path) -> dict[str, Any]:
    path = stage4c_dir / "instrument_selected_model_params.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def build_state_driver_profile(
    dominant: pd.DataFrame,
    feature_values: pd.DataFrame,
    feature_selection: pd.DataFrame,
    *,
    top_n_each_side: int = 6,
) -> pd.DataFrame:
    if dominant.empty or feature_values.empty:
        return pd.DataFrame(columns=STATE_DRIVER_COLUMNS)

    dominant_cols = ["trade_date", "instrument", "head", "model", "state"]
    joined = feature_values.merge(
        dominant.loc[:, dominant_cols],
        on=["trade_date", "instrument", "head"],
        how="inner",
    )
    if "sector" not in joined.columns and "sector" in dominant:
        sector_lookup = dominant.loc[:, ["instrument", "sector"]].drop_duplicates("instrument")
        joined = joined.merge(sector_lookup, on="instrument", how="left")
    if joined.empty:
        return pd.DataFrame(columns=STATE_DRIVER_COLUMNS)

    means = (
        joined.groupby(["instrument", "sector", "head", "model", "state", "feature_name"], dropna=False)["value"]
        .mean()
        .reset_index(name="mean_scaled_value")
    )
    means["abs_mean_scaled_value"] = means["mean_scaled_value"].abs()
    means["semantic_family"] = [
        semantic_family(feature, value) for feature, value in zip(means["feature_name"], means["mean_scaled_value"], strict=False)
    ]
    selection_cols = ["instrument", "head", "feature_name", "feature_group", "selected", "rank"]
    means = means.merge(feature_selection.loc[:, selection_cols].drop_duplicates(), on=["instrument", "head", "feature_name"], how="left")
    means["feature_group"] = means["feature_group"].fillna("unknown")
    means["selected"] = means["selected"].fillna(False).astype(bool)
    means["selected_rank"] = means["rank"]
    means = means.drop(columns=["rank"])

    rows = []
    for (instrument, sector, head, model, state), group in means.groupby(
        ["instrument", "sector", "head", "model", "state"],
        sort=True,
        dropna=False,
    ):
        states = sorted(means.loc[(means["instrument"].eq(instrument)) & (means["head"].eq(head)) & (means["model"].eq(model)), "state"].astype(str).unique())
        neutral_map = _neutral_state_map(states, str(head), instrument)
        positive = group[group["mean_scaled_value"] > 0].sort_values(["mean_scaled_value", "feature_name"], ascending=[False, True])
        negative = group[group["mean_scaled_value"] < 0].sort_values(["mean_scaled_value", "feature_name"], ascending=[True, True])
        for side, frame in [("positive", positive.head(top_n_each_side)), ("negative", negative.head(top_n_each_side))]:
            for rank, record in enumerate(frame.to_dict("records"), start=1):
                rows.append(
                    {
                        "instrument": instrument,
                        "sector": sector,
                        "head": head,
                        "model": model,
                        "state": state,
                        "neutral_state": neutral_map.get(str(state), str(state)),
                        "driver_side": side,
                        "driver_rank": rank,
                        "feature_name": record["feature_name"],
                        "feature_group": record["feature_group"],
                        "mean_scaled_value": record["mean_scaled_value"],
                        "abs_mean_scaled_value": record["abs_mean_scaled_value"],
                        "semantic_family": record["semantic_family"],
                        "selected": record["selected"],
                        "selected_rank": record["selected_rank"],
                    }
                )
    return pd.DataFrame(rows, columns=STATE_DRIVER_COLUMNS).sort_values(
        ["instrument", "head", "model", "neutral_state", "driver_side", "driver_rank"]
    )


def _primary_benchmark_agreement(dominant: pd.DataFrame, label_lookup: dict[tuple[str, str, str, str], str]) -> pd.DataFrame:
    rows = []
    for head, primary_model in PRIMARY_MODELS.items():
        primary = dominant[(dominant["head"].eq(head)) & (dominant["model"].eq(primary_model))].copy()
        if primary.empty:
            continue
        benchmarks = sorted(dominant[(dominant["head"].eq(head)) & (dominant["model"].ne(primary_model))]["model"].dropna().unique())
        for benchmark_model in benchmarks:
            benchmark = dominant[(dominant["head"].eq(head)) & (dominant["model"].eq(benchmark_model))].copy()
            merged = primary.merge(
                benchmark,
                on=["trade_date", "instrument", "head"],
                how="inner",
                suffixes=("_primary", "_benchmark"),
            )
            if merged.empty:
                continue
            merged["primary_family"] = [
                label_lookup.get((str(inst), head, primary_model, str(state)), "Mixed / Unlabeled")
                for inst, state in zip(merged["instrument"], merged["state_primary"], strict=False)
            ]
            merged["benchmark_family"] = [
                label_lookup.get((str(inst), head, benchmark_model, str(state)), "Mixed / Unlabeled")
                for inst, state in zip(merged["instrument"], merged["state_benchmark"], strict=False)
            ]
            for instrument, group in merged.groupby("instrument", sort=True):
                stress_primary = group["state_primary"].astype(str).str.contains("HighVolMarginLiquidity", regex=False)
                stress_benchmark = group["state_benchmark"].astype(str).str.contains("HighVolMarginLiquidity", regex=False)
                rows.append(
                    {
                        "instrument": instrument,
                        "sector": group["sector_primary"].dropna().iloc[0] if group["sector_primary"].notna().any() else pd.NA,
                        "head": head,
                        "primary_model": primary_model,
                        "benchmark_model": benchmark_model,
                        "overlap_dates": int(len(group)),
                        "dominant_state_match_rate": float(group["state_primary"].astype(str).eq(group["state_benchmark"].astype(str)).mean()),
                        "semantic_group_match_rate": float(group["primary_family"].eq(group["benchmark_family"]).mean()),
                        "confidence_gap_mean": float((group["probability_primary"] - group["probability_benchmark"]).abs().mean()),
                        "primary_high_stress_rate": float(stress_primary.mean()) if head == "stress_overlay" else pd.NA,
                        "benchmark_high_stress_rate": float(stress_benchmark.mean()) if head == "stress_overlay" else pd.NA,
                        "notes": "",
                    }
                )
    out = pd.DataFrame(rows, columns=MODEL_DISAGREEMENT_COLUMNS)
    if not out.empty:
        low = out["semantic_group_match_rate"].lt(0.70)
        out.loc[low, "notes"] = "semantic_agreement_below_70pct"
    return out


def _profile_is_unstable(profile_row: dict[str, Any]) -> bool:
    if not profile_row:
        return False
    status = str(profile_row.get("stability_status", "")).lower()
    if status == "fallback_failed":
        return True
    passes = profile_row.get("passes_stability_gate", pd.NA)
    if str(passes).lower() in {"false", "0", "no"}:
        return True
    avg_duration = pd.to_numeric(pd.Series([profile_row.get("state_profile_avg_duration_days")]), errors="coerce").iloc[0]
    target_duration = pd.to_numeric(pd.Series([profile_row.get("target_min_avg_duration_days")]), errors="coerce").iloc[0]
    self_transition = pd.to_numeric(pd.Series([profile_row.get("state_profile_self_transition_prob")]), errors="coerce").iloc[0]
    if np.isfinite(avg_duration) and np.isfinite(target_duration) and avg_duration < target_duration:
        return True
    if np.isfinite(self_transition) and self_transition < 0.80:
        return True
    return False


def build_label_audit(
    driver_profile: pd.DataFrame,
    dominant: pd.DataFrame,
    state_profile: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if driver_profile.empty:
        return pd.DataFrame(columns=LABEL_AUDIT_COLUMNS), pd.DataFrame(columns=MODEL_DISAGREEMENT_COLUMNS)

    profile_lookup: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    if state_profile is not None and not state_profile.empty:
        for row in state_profile.to_dict("records"):
            key = (
                str(row.get("instrument")),
                str(row.get("head")),
                str(row.get("engine")),
                str(row.get("existing_label")),
            )
            profile_lookup[key] = row

    suggestions = []
    label_lookup: dict[tuple[str, str, str, str], str] = {}
    for (instrument, sector, head, model, state, neutral_state), group in driver_profile.groupby(
        ["instrument", "sector", "head", "model", "state", "neutral_state"],
        sort=True,
        dropna=False,
    ):
        suggested, family_share = suggest_state_label(group)
        label_lookup[(str(instrument), str(head), str(model), str(state))] = suggested
        profile_row = profile_lookup.get(
            (str(instrument), str(head), MODEL_TO_ENGINE.get(str(model), str(model)), str(state)),
            {},
        )
        existing_label = str(profile_row.get("existing_label", state))
        top_pos = (
            group[group["driver_side"].eq("positive")]
            .sort_values("driver_rank")["feature_name"]
            .head(3)
            .astype(str)
            .tolist()
        )
        top_neg = (
            group[group["driver_side"].eq("negative")]
            .sort_values("driver_rank")["feature_name"]
            .head(3)
            .astype(str)
            .tolist()
        )
        existing_expected = expected_family_from_existing_label(existing_label)
        if suggested == "Mixed / Unlabeled":
            support = "weak"
        elif existing_expected == "Mixed / Unlabeled":
            support = "weak"
        elif existing_expected == suggested:
            support = "supported"
        else:
            support = "contradicted"
        unstable_profile = _profile_is_unstable(profile_row)
        warnings = []
        if support == "contradicted":
            warnings.append("existing_label_contradicted_by_drivers")
        if unstable_profile:
            warnings.append("unstable_state_profile")
        suggestions.append(
            {
                "instrument": instrument,
                "sector": sector,
                "head": head,
                "model": model,
                "state": state,
                "neutral_state": neutral_state,
                "existing_label": existing_label,
                "state_profile_obs": profile_row.get("state_profile_obs", pd.NA),
                "state_profile_share": profile_row.get("state_profile_share", pd.NA),
                "state_profile_mean_probability": profile_row.get("state_profile_mean_probability", pd.NA),
                "state_profile_avg_duration_days": profile_row.get("state_profile_avg_duration_days", pd.NA),
                "state_profile_self_transition_prob": profile_row.get("state_profile_self_transition_prob", pd.NA),
                "target_min_avg_duration_days": profile_row.get("target_min_avg_duration_days", pd.NA),
                "stability_status": profile_row.get("stability_status", pd.NA),
                "passes_stability_gate": profile_row.get("passes_stability_gate", pd.NA),
                "suggested_label": suggested,
                "label_confidence": "low",
                "label_support_status": support,
                "top_driver_family_share": family_share,
                "primary_benchmark_semantic_agreement": pd.NA,
                "top_positive_drivers": ";".join(top_pos),
                "top_negative_drivers": ";".join(top_neg),
                "conflict_warnings": ";".join(warnings),
            }
        )

    disagreement = _primary_benchmark_agreement(dominant, label_lookup)
    agreement_map = {}
    if not disagreement.empty:
        agreement_map = (
            disagreement.groupby(["instrument", "head"])["semantic_group_match_rate"].mean().to_dict()
        )
    audit = pd.DataFrame(suggestions, columns=LABEL_AUDIT_COLUMNS)
    for idx, row in audit.iterrows():
        agreement = agreement_map.get((row["instrument"], row["head"]), np.nan)
        audit.at[idx, "primary_benchmark_semantic_agreement"] = agreement
        family_share = float(row["top_driver_family_share"])
        unstable_profile = "unstable_state_profile" in str(row.get("conflict_warnings", ""))
        if row["suggested_label"] == "Mixed / Unlabeled" or row["label_support_status"] == "contradicted" or unstable_profile:
            confidence = "low"
        elif np.isfinite(agreement) and agreement >= 0.70 and family_share >= 0.60:
            confidence = "high"
        elif family_share >= 0.50:
            confidence = "medium"
        else:
            confidence = "low"
        audit.at[idx, "label_confidence"] = confidence
    return audit.sort_values(["instrument", "head", "model", "neutral_state"]), disagreement


def _state_code_lookup(label_audit: pd.DataFrame, instrument: str, head: str, model: str) -> dict[str, str]:
    frame = label_audit[
        label_audit["instrument"].astype(str).eq(instrument)
        & label_audit["head"].astype(str).eq(head)
        & label_audit["model"].astype(str).eq(model)
    ]
    return frame.set_index("state")["neutral_state"].astype(str).to_dict()


def _plot_instrument(
    instrument: str,
    price: pd.DataFrame,
    dominant: pd.DataFrame,
    driver_profile: pd.DataFrame,
    label_audit: pd.DataFrame,
    out_path: Path,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    price_panel = price[price["instrument"].astype(str).eq(instrument)].copy()
    if price_panel.empty:
        return out_path
    price_panel["trade_date"] = pd.to_datetime(price_panel["trade_date"], errors="coerce")
    price_series = (
        price_panel.set_index("trade_date")["continuous_close"]
        .astype(float)
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .sort_index()
    )
    if price_series.empty:
        return out_path
    price_series = price_series / price_series.iloc[0]
    sector = price_panel["sector"].dropna().iloc[0] if price_panel["sector"].notna().any() else ""
    rows = [
        ("environment", "environment_t_hmm", "Env primary T-HMM"),
        ("environment", "environment_t_mixture", "Env benchmark T-mixture"),
        ("stress_overlay", "stress_wasserstein", "Stress primary Wasserstein"),
        ("stress_overlay", "stress_t_hmm", "Stress benchmark T-HMM"),
        ("stress_overlay", "stress_t_mixture", "Stress benchmark T-mixture"),
    ]
    fig, axes = plt.subplots(
        7,
        1,
        figsize=(17, 11.5),
        sharex=False,
        gridspec_kw={"height_ratios": [2.2, 0.8, 0.8, 0.8, 0.8, 0.8, 2.0]},
        constrained_layout=True,
    )
    fig.suptitle(f"Stage4C Instrument Regime Interpretation: {instrument} ({sector})", x=0.01, ha="left", fontsize=15, fontweight="bold")
    axes[0].plot(price_series.index, price_series.to_numpy(), color="#212529", lw=1.35)
    axes[0].set_title("Normalized continuous close", loc="left", fontsize=10)
    axes[0].grid(True, axis="y", color="#dee2e6", lw=0.7)
    axes[0].spines[["top", "right"]].set_visible(False)

    x_min, x_max = price_series.index.min(), price_series.index.max()
    for ax, (head, model, title) in zip(axes[1:6], rows):
        frame = dominant[
            dominant["instrument"].astype(str).eq(instrument)
            & dominant["head"].astype(str).eq(head)
            & dominant["model"].astype(str).eq(model)
        ].sort_values("trade_date")
        code_lookup = _state_code_lookup(label_audit, instrument, head, model)
        states = sorted(frame["state"].dropna().astype(str).unique())
        colors = {state: NEUTRAL_PALETTE[idx % len(NEUTRAL_PALETTE)] for idx, state in enumerate(states)}
        if not frame.empty:
            previous_state = None
            start = None
            dates = frame["trade_date"].tolist()
            values = frame["state"].astype(str).tolist()
            for pos, (date, state) in enumerate(zip(dates, values, strict=False)):
                if previous_state is None:
                    start, previous_state = date, state
                    continue
                if state != previous_state:
                    ax.axvspan(start, dates[pos - 1] + pd.Timedelta(days=1), color=colors.get(previous_state, "#868e96"), alpha=0.80, lw=0)
                    start, previous_state = date, state
            if previous_state is not None and start is not None:
                ax.axvspan(start, dates[-1] + pd.Timedelta(days=1), color=colors.get(previous_state, "#868e96"), alpha=0.80, lw=0)
            ax.plot(frame["trade_date"], frame["probability"], color="#111111", lw=0.7)
        labels = []
        for state in states:
            audit_row = label_audit[
                label_audit["instrument"].astype(str).eq(instrument)
                & label_audit["head"].astype(str).eq(head)
                & label_audit["model"].astype(str).eq(model)
                & label_audit["state"].astype(str).eq(state)
            ]
            if audit_row.empty:
                labels.append(f"{code_lookup.get(state, state)}={state}")
            else:
                row = audit_row.iloc[0]
                labels.append(
                    f"{row['neutral_state']}={row['suggested_label']} "
                    f"[{row['label_support_status']}/{row['label_confidence']}]"
                )
        ax.set_title(f"{title} | " + " | ".join(labels[:4]), loc="left", fontsize=8)
        ax.set_ylim(0, 1.02)
        ax.set_yticks([0, 1])
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(x_min, x_max)

    primary_drivers = driver_profile[
        driver_profile["instrument"].astype(str).eq(instrument)
        & driver_profile["model"].isin(["environment_t_hmm", "stress_wasserstein"])
        & driver_profile["driver_rank"].le(3)
    ].copy()
    ax = axes[6]
    if not primary_drivers.empty:
        primary_drivers["row"] = primary_drivers["head"].str.replace("_overlay", "", regex=False) + " " + primary_drivers["neutral_state"].astype(str)
        primary_drivers["col"] = primary_drivers["feature_name"].astype(str)
        pivot = primary_drivers.pivot_table(index="row", columns="col", values="mean_scaled_value", aggfunc="mean").fillna(0.0)
        pivot = pivot.reindex(index=sorted(pivot.index), columns=sorted(pivot.columns))
        image = ax.imshow(pivot.to_numpy(dtype="float64"), aspect="auto", cmap="RdBu_r", vmin=-2.5, vmax=2.5)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index, fontsize=8)
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns, rotation=45, ha="right", fontsize=7)
        ax.set_title("Primary-model top driver heatmap (mean scaled feature by dominant state)", loc="left", fontsize=10)
        fig.colorbar(image, ax=ax, orientation="vertical", fraction=0.025, pad=0.01)
    else:
        ax.text(0.01, 0.5, "No driver profile available", transform=ax.transAxes, va="center")
    for ax in axes[:6]:
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_instrument_interpretation(
    instrument: str,
    price: pd.DataFrame,
    dominant: pd.DataFrame,
    driver_profile: pd.DataFrame,
    label_audit: pd.DataFrame,
    out_path: Path,
) -> Path:
    return _plot_instrument(instrument, price, dominant, driver_profile, label_audit, out_path)


def build_summary_markdown(
    label_audit: pd.DataFrame,
    disagreement: pd.DataFrame,
    driver_profile: pd.DataFrame,
    plot_count: int,
    input_diagnostics: dict[str, Any] | None = None,
) -> str:
    instruments = label_audit["instrument"].nunique() if not label_audit.empty else 0
    low_conf = int(label_audit["label_confidence"].eq("low").sum()) if not label_audit.empty else 0
    contradicted = int(label_audit["label_support_status"].eq("contradicted").sum()) if not label_audit.empty else 0
    unstable = int(label_audit["conflict_warnings"].astype(str).str.contains("unstable_state_profile", regex=False).sum()) if not label_audit.empty else 0
    low_agreement = int(disagreement["semantic_group_match_rate"].lt(0.70).sum()) if not disagreement.empty else 0
    top_conf = (
        {str(key): int(value) for key, value in label_audit["label_confidence"].value_counts().to_dict().items()}
        if not label_audit.empty
        else {}
    )
    diagnostics = input_diagnostics or {}
    lines = [
        "# Stage4C Instrument Regime Interpretation",
        "",
        "This report explains Stage4C instrument-level regimes from scaled feature drivers. It does not refit any model.",
        "",
        "## Coverage",
        "",
        f"- Instruments interpreted: {instruments}",
        f"- State driver rows: {len(driver_profile)}",
        f"- Label audit rows: {len(label_audit)}",
        f"- Model disagreement rows: {len(disagreement)}",
        f"- Plots written: {plot_count}",
        f"- Primary timeline rows loaded: {int(diagnostics.get('timeline_rows', 0))}",
        f"- State profile rows loaded: {int(diagnostics.get('state_profile_rows', 0))}",
        f"- Selected model parameter groups loaded: {int(diagnostics.get('selected_model_param_groups', 0))}",
        "",
        "## Label Audit",
        "",
        f"- Confidence counts: {json.dumps(top_conf, sort_keys=True)}",
        f"- Low-confidence state labels: {low_conf}",
        f"- Existing labels contradicted by top drivers: {contradicted}",
        f"- State labels downgraded by unstable profiles: {unstable}",
        "",
        "## Model Disagreement",
        "",
        f"- Primary/benchmark comparisons below 70% semantic agreement: {low_agreement}",
        "",
        "## Interpretation Policy",
        "",
        "- Existing Stage4C labels are preserved as audit fields, not assumed to be final truth.",
        "- Suggested labels are derived from each instrument's own top scaled feature drivers.",
        "- Plots use neutral state names plus suggested semantic tags.",
        "- Stage5 signal attribution remains the final gate for trading value.",
    ]
    return "\n".join(lines) + "\n"


def build_stage4c_regime_interpretation(*, project_root: Path) -> Stage4CInterpretationBuild:
    stage4c_dir = project_root / "outputs" / "stage4c_instrument_regime"
    output_dir = stage4c_dir / "interpretation"
    output_dir.mkdir(parents=True, exist_ok=True)

    probabilities = _load_probabilities(stage4c_dir)
    dominant = dominant_states(probabilities)
    timelines = _load_timelines(stage4c_dir)
    feature_values = _load_feature_values(stage4c_dir)
    feature_selection = _load_feature_selection(stage4c_dir)
    state_profile = _load_state_profile(stage4c_dir)
    selected_model_params = _load_selected_model_params(stage4c_dir)
    driver_profile = build_state_driver_profile(dominant, feature_values, feature_selection)
    label_audit, disagreement = build_label_audit(driver_profile, dominant, state_profile)

    price = _read_table(project_root / "outputs" / "stage1_tradable_futures_panel" / "research_continuous_panel.parquet")
    plot_dir = output_dir / "plots"
    plot_paths = []
    for instrument in sorted(dominant["instrument"].dropna().astype(str).unique()):
        plot_paths.append(
            _plot_instrument(
                instrument,
                price,
                dominant,
                driver_profile,
                label_audit,
                plot_dir / f"{instrument}_regime_interpretation.png",
            )
        )

    plot_count = sum(1 for path in plot_paths if path.exists() and path.stat().st_size > 0)
    summary = build_summary_markdown(
        label_audit,
        disagreement,
        driver_profile,
        plot_count,
        {
            "timeline_rows": len(timelines),
            "state_profile_rows": len(state_profile),
            "selected_model_param_groups": len(selected_model_params),
        },
    )
    artifacts = {
        "instrument_state_driver_profile": _write_frame(driver_profile, output_dir / "instrument_state_driver_profile.csv"),
        "instrument_state_label_audit": _write_frame(label_audit, output_dir / "instrument_state_label_audit.csv"),
        "instrument_model_disagreement": _write_frame(disagreement, output_dir / "instrument_model_disagreement.csv"),
        "instrument_regime_interpretation_summary": output_dir / "instrument_regime_interpretation_summary.md",
    }
    artifacts["instrument_regime_interpretation_summary"].write_text(summary, encoding="utf-8")
    registry = pd.DataFrame(
        [
            {"artifact": name, "path": str(path), "exists": path.exists(), "size_bytes": path.stat().st_size if path.exists() else 0}
            for name, path in artifacts.items()
        ]
        + [
            {"artifact": f"plot_{path.stem}", "path": str(path), "exists": path.exists(), "size_bytes": path.stat().st_size if path.exists() else 0}
            for path in plot_paths
        ]
    )
    artifacts["output_file_registry"] = _write_frame(registry, output_dir / "output_file_registry.csv")
    notes = [
        "Stage4C interpretation is post-processing only; no model is refit.",
        "Existing labels are preserved as audit fields and checked against entity-specific feature drivers.",
        "Neutral state names are used in plots to avoid overclaiming global label meaning.",
    ]
    return Stage4CInterpretationBuild(
        artifacts=artifacts,
        tables={
            "dominant_states": dominant,
            "instrument_state_driver_profile": driver_profile,
            "instrument_state_label_audit": label_audit,
            "instrument_model_disagreement": disagreement,
            "primary_timelines": timelines,
            "instrument_state_profile": state_profile,
        },
        notes=notes,
    )
