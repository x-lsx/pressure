from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import ANCHOR_HOURS, DATA, TARGETS
from .data import DataError


ANCHORS = pd.to_timedelta(ANCHOR_HOURS, unit="h")
HISTORICAL_OFFSETS = pd.to_timedelta(
    np.arange(DATA["history_points"], 0, -1) * 2, unit="h"
)
TELEMETRY_PREFIXES = ("Tnv_", "GPAinwork_")


def features_at(history: pd.DataFrame, day: pd.Timestamp) -> tuple[dict, np.ndarray]:
    """Return features and both reference pressures using data before midnight."""
    window = history.reindex(day - HISTORICAL_OFFSETS)
    raw = window.loc[:, list(TARGETS)]
    if (raw.isna().sum() > DATA["max_missing_history"]).any():
        raise DataError("Перед этой датой недостаточно замеров давления за последние 48 часов.")
    pressures = raw.ffill(limit=DATA["max_fill_points"])
    if pressures.isna().any().any():
        raise DataError("В последних 48 часах есть слишком длинный пропуск давления.")

    values = pressures.to_numpy()
    reference = values[-1]
    relative = values - reference
    features = {}
    for index, target in enumerate(TARGETS):
        for step, change in enumerate(relative[-2::-1, index], start=1):
            features[f"{target}_lag_{step * 2}h"] = change
        for hours in (12, 24, 48):
            recent = relative[-hours // 2:, index]
            features[f"{target}_mean_{hours}h"] = recent.mean()
            features[f"{target}_min_{hours}h"] = recent.min()
            features[f"{target}_max_{hours}h"] = recent.max()
            features[f"{target}_std_{hours}h"] = recent.std()

    week_ago = history.reindex([day - pd.Timedelta(days=7, hours=2)])
    for index, target in enumerate(TARGETS):
        features[f"{target}_lag_168h"] = week_ago[target].iloc[0] - reference[index]

    features["pressure_difference"] = reference[1] - reference[0]
    week_angle = 2 * np.pi * day.dayofweek / 7
    year_angle = 2 * np.pi * (day.dayofyear - 1) / 365.25
    features["week_sin"] = np.sin(week_angle)
    features["week_cos"] = np.cos(week_angle)
    features["year_sin"] = np.sin(year_angle)
    features["year_cos"] = np.cos(year_angle)

    for column in ("Tnv", "GPAinwork"):
        recent = window[column].dropna()
        features[f"{column}_last"] = recent.iloc[-1] if not recent.empty else np.nan
        features[f"{column}_mean_24h"] = window[column].iloc[-12:].mean()
        features[f"{column}_change"] = (
            recent.iloc[-1] - recent.iloc[0] if not recent.empty else np.nan
        )
    return features, reference


def anchored_pressures(history: pd.DataFrame, day: pd.Timestamp) -> np.ndarray:
    return history.reindex(day + ANCHORS).loc[:, list(TARGETS)].to_numpy()


@dataclass
class DailyWindows:
    features: pd.DataFrame
    references: np.ndarray
    actual: np.ndarray


def daily_windows(history: pd.DataFrame, start, end) -> DailyWindows:
    days, rows, references, actual = [], [], [], []
    cutoff = pd.Timestamp(end)
    visible = history.loc[history.index < cutoff]
    for day in pd.date_range(start, cutoff - pd.Timedelta(days=1), freq="D"):
        try:
            row, reference = features_at(visible, day)
        except DataError:
            continue
        days.append(day)
        rows.append(row)
        references.append(reference)
        actual.append(anchored_pressures(visible, day))
    if not days:
        raise DataError(f"Недостаточно данных для построения прогнозов за период {start} — {end}.")
    return DailyWindows(
        features=pd.DataFrame(rows, index=pd.DatetimeIndex(days, name="date")),
        references=np.stack(references),
        actual=np.stack(actual),
    )


def seasonal_pressures(history: pd.DataFrame, day: pd.Timestamp, days_back: int) -> np.ndarray:
    times = day + ANCHORS - pd.Timedelta(days=days_back)
    series = history.reindex(times[times < day]).loc[:, list(TARGETS)]
    return series.reindex(times).to_numpy()
