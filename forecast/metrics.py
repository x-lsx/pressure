import numpy as np


def errors(actual: np.ndarray, predicted: np.ndarray) -> dict:
    mask = np.isfinite(actual) & np.isfinite(predicted) & (actual > 0)
    if not mask.any():
        return {"points": 0, "mape": None, "mae": None, "rmse": None}
    delta = predicted[mask] - actual[mask]
    return {
        "points": int(mask.sum()),
        "mape": float(np.mean(np.abs(delta) / actual[mask]) * 100),
        "mae": float(np.mean(np.abs(delta))),
        "rmse": float(np.sqrt(np.mean(np.square(delta)))),
    }


def coverage(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float | None:
    mask = np.isfinite(actual) & np.isfinite(lower) & np.isfinite(upper)
    if not mask.any():
        return None
    return float(np.mean((lower[mask] <= actual[mask]) & (actual[mask] <= upper[mask])) * 100)
