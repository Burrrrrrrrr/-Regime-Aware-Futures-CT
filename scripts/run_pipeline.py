from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

STAGES = [
    ("stage0", "build_stage0_contract_master.py", "stage0_contract_master"),
    ("stage1", "build_stage1_tradable_futures_panel.py", "stage1_tradable_futures_panel"),
    ("stage2", "build_stage2_signal_sleeves.py", "stage2_signal_sleeves"),
    ("stage3", "build_stage3_regime_features.py", "stage3_regime_features"),
    ("stage4", "build_stage4_regime_models.py", "stage4_regime_models"),
    ("stage4b", "build_stage4b_sector_regime.py", "stage4b_sector_regime"),
    ("stage4c", "build_stage4c_instrument_regime.py", "stage4c_instrument_regime"),
    ("stage4c_interp", "build_stage4c_regime_interpretation.py", "stage4c_regime_interpretation"),
    ("stage5", "build_stage5_signal_attribution.py", "stage5_signal_attribution"),
    ("stage6", "build_stage6_dynamic_signal_allocation.py", "stage6_dynamic_signal_allocation"),
    ("stage7", "build_stage7_risk_model.py", "stage7_risk_model"),
    ("stage8", "build_stage8_optimizer_backtest.py", "stage8_optimizer_backtest"),
    ("stage9", "build_stage9_ablation_robustness.py", "stage9_ablation_robustness"),
    ("stage10", "build_stage10_report.py", "stage10_report"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the regime-aware futures CTA pipeline.")
    parser.add_argument("--from-stage", default="stage0", choices=[stage for stage, _, _ in STAGES])
    parser.add_argument("--to-stage", default="stage10", choices=[stage for stage, _, _ in STAGES])
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    names = [stage for stage, _, _ in STAGES]
    start = names.index(args.from_stage)
    end = names.index(args.to_stage)
    if start > end:
        raise ValueError("--from-stage must be earlier than or equal to --to-stage")

    for stage_label, script_name, stage_name in STAGES[start : end + 1]:
        script_path = ROOT / "scripts" / script_name
        command = [sys.executable, str(script_path)]
        print(f"[{stage_label}] {stage_name}: {' '.join(command)}", flush=True)
        if args.dry_run:
            continue
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
