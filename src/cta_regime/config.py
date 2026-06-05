"""Project configuration and stage context helpers."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_DIR = PROJECT_ROOT / "configs"
DEFAULT_OUTPUT_ROOT = Path(os.environ.get("CTA_OUTPUT_ROOT", PROJECT_ROOT / "outputs")).expanduser()
if not DEFAULT_OUTPUT_ROOT.is_absolute():
    DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / DEFAULT_OUTPUT_ROOT


CONFIG_FILES = {
    "project": "project.yml",
    "universe": "universe.yml",
    "roll_rules": "roll_rules.yml",
    "cost_model": "cost_model.yml",
    "margin_model": "margin_model.yml",
    "regime_model": "regime_model.yml",
    "signal_allocation": "signal_allocation.yml",
    "optimizer_constraints": "optimizer_constraints.yml",
    "backtest": "backtest.yml",
    "data_sources": "data_sources.yml",
}


def resolve_path(path: str | Path, *, root: Path = PROJECT_ROOT) -> Path:
    resolved = Path(path).expanduser()
    return resolved if resolved.is_absolute() else root / resolved


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        raise TypeError(f"Expected YAML mapping at {path}")
    return payload


def load_config_bundle(config_dir: str | Path = DEFAULT_CONFIG_DIR) -> dict[str, dict[str, Any]]:
    directory = resolve_path(config_dir)
    bundle: dict[str, dict[str, Any]] = {}
    for key, file_name in CONFIG_FILES.items():
        path = directory / file_name
        if not path.exists():
            raise FileNotFoundError(f"Missing config file: {path}")
        bundle[key] = load_yaml(path)
    return bundle


@dataclass(frozen=True)
class StageContext:
    """Resolved paths and configs for one pipeline stage."""

    stage_name: str
    project_root: Path = PROJECT_ROOT
    output_root: Path = DEFAULT_OUTPUT_ROOT
    config_bundle: dict[str, dict[str, Any]] | None = None

    @property
    def configs(self) -> dict[str, dict[str, Any]]:
        return self.config_bundle or load_config_bundle(self.project_root / "configs")

    @property
    def output_dir(self) -> Path:
        path = self.output_root / self.stage_name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def path(self, *parts: str | Path) -> Path:
        return self.output_dir.joinpath(*map(Path, parts))

    def write_json(self, name: str, payload: dict[str, Any]) -> Path:
        path = self.path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=True, default=str)
        return path

    def write_markdown(self, name: str, text: str) -> Path:
        path = self.path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def write_registry(self, artifacts: dict[str, Path]) -> Path:
        rows = []
        for artifact, path in artifacts.items():
            rows.append(
                {
                    "artifact": artifact,
                    "path": str(path),
                    "exists": path.exists(),
                    "size_bytes": path.stat().st_size if path.exists() else 0,
                }
            )
        registry_path = self.path("output_file_registry.csv")
        pd.DataFrame(rows).to_csv(registry_path, index=False)
        return registry_path


def stage_context(stage_name: str, *, output_root: Path | None = None) -> StageContext:
    return StageContext(stage_name=stage_name, output_root=output_root or DEFAULT_OUTPUT_ROOT)


def selected_stage_names(config_bundle: dict[str, dict[str, Any]] | None = None) -> list[str]:
    configs = config_bundle or load_config_bundle()
    stages = configs["project"].get("stages", [])
    return [str(stage) for stage in stages]


def ensure_columns(frame: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    out = frame.copy()
    for column in columns:
        if column not in out.columns:
            out[column] = pd.NA
    return out.loc[:, list(columns)]
