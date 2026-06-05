"""Artifact write helpers with stable schema fallbacks."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd


def empty_frame(columns: Iterable[str]) -> pd.DataFrame:
    return pd.DataFrame(columns=list(columns))


def write_frame(frame: pd.DataFrame, path: Path, *, index: bool = False) -> Path:
    """Write a DataFrame, falling back from parquet to csv when optional engines are absent."""

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        try:
            frame.to_parquet(path, index=index)
            return path
        except Exception:
            fallback = path.with_suffix(".csv")
            frame.to_csv(fallback, index=index)
            return fallback
    if path.suffix in {".csv", ".txt"}:
        frame.to_csv(path, index=index)
        return path
    frame.to_csv(path, index=index)
    return path


def manifest(stage: str, artifacts: dict[str, Path], notes: list[str] | None = None) -> dict[str, object]:
    return {
        "stage": stage,
        "notes": notes or [],
        "artifacts": {name: str(path) for name, path in artifacts.items()},
    }
