from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from .config import ANCHOR_HOURS, MODEL
from .data import DataError


ANCHOR_OFFSETS = pd.to_timedelta(ANCHOR_HOURS, unit="h").to_numpy()


@dataclass(frozen=True)
class IntervalPolicy:
    window_days: int | None = None
    scale: float = 1.0


def residual_offsets(residuals: np.ndarray) -> np.ndarray:
    radii = []
    for column in residuals.T:
        finite = column[np.isfinite(column)]
        rank = math.ceil((len(finite) + 1) * MODEL["interval_level"])
        if rank > len(finite):
            raise DataError("Недостаточно известных замеров для калибровки интервала.")
        radii.append(np.sort(finite)[rank - 1])
    radius = np.asarray(radii)
    return np.stack((-radius, radius))


def offsets_before(
    days: pd.DatetimeIndex, residuals: np.ndarray, cutoff: pd.Timestamp, policy: IntervalPolicy
) -> np.ndarray:
    eligible = days < cutoff
    if policy.window_days is not None:
        eligible &= days >= cutoff - pd.Timedelta(days=policy.window_days)
    target_times = days[eligible].to_numpy()[:, None] + ANCHOR_OFFSETS
    known = np.where(target_times < cutoff.to_datetime64(), residuals[eligible], np.nan)
    return residual_offsets(known) * policy.scale
