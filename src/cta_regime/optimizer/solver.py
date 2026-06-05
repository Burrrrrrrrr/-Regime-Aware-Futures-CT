"""Portfolio optimizer interface.

The first production implementation should solve a continuous problem and then
round to futures contract lots, followed by a post-rounding constraint check.
"""

from __future__ import annotations

import pandas as pd

from cta_regime.artifacts import empty_frame
from cta_regime.schemas import OPTIMIZER_STATUS_COLUMNS, TARGET_WEIGHT_COLUMNS


def build_empty_target_weights() -> pd.DataFrame:
    return empty_frame(TARGET_WEIGHT_COLUMNS)


def build_empty_optimizer_status() -> pd.DataFrame:
    return empty_frame(OPTIMIZER_STATUS_COLUMNS)
