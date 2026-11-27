import csv
from dataclasses import dataclass
from io import BytesIO, StringIO
import json
from time import perf_counter

import numpy as np
import pandas as pd

from .calibration import IntervalPolicy, offsets_before
from .config import ALGORITHMS, CATBOOST, SPLITS, STATIONS, TARGETS
from .data import DataError, read_history, station_history
from .features import daily_windows, features_at
from .metrics import errors
from .model import Model, artifact_directory, hourly_values, load_metadata, load_station_models, predict_changes


CSV_FIELDS = (
    "DateTime", "source",
    "P_in", "P_in_lower", "P_in_upper", "P_in_actual",
    "P_out", "P_out_lower", "P_out_upper", "P_out_actual",
    "P_in_diff", "P_out_diff",
)


def parse_day(value: str) -> pd.Timestamp:
    try:
        day = pd.to_datetime(value, format="%Y-%m-%d", errors="raise")
    except (ValueError, TypeError) as exc:
        raise DataError("Укажите дату в формате ГГГГ-ММ-ДД.") from exc
    if pd.isna(day) or day.strftime("%Y-%m-%d") != value:
        raise DataError("Укажите дату в формате ГГГГ-ММ-ДД.")
    return day


@dataclass
class ForecastModels:
    metadata: dict
    intervals: dict
    stations: dict[str, dict[str, Model]]
    interval_policy: IntervalPolicy


class ForecastService:
    def __init__(self) -> None:
        self.models: dict[str, ForecastModels] = {}
        for algorithm in ALGORITHMS:
            directory = artifact_directory(algorithm)
            intervals_path = directory / "intervals.json"
            if not intervals_path.is_file():
                continue
            metadata = load_metadata(algorithm)
            intervals = json.loads(intervals_path.read_text(encoding="utf-8"))
            stations = {station: load_station_models(station, metadata, algorithm) for station in STATIONS}
            policy = IntervalPolicy(**intervals.pop("_policy", {}))
            self.models[algorithm] = ForecastModels(metadata, intervals, stations, policy)
        if not self.models:
            raise DataError("Подготовьте модели командами python -m forecast.training validate и evaluate.")
        self.histories = {station: station_history(station) for station in STATIONS}

    def history_for(self, station: str, payload: bytes | None, filename: str | None) -> pd.DataFrame:
        if station not in self.histories:
            raise DataError("Выберите станцию из списка.")
        original = self.histories[station]
        if payload is None:
            return original
        uploaded = read_history(BytesIO(payload), filename=filename or "")
        expected = original.attrs["object_id"]
        supplied = uploaded.attrs["object_id"]
        if expected and supplied and expected != supplied:
            raise DataError("Идентификатор ObjectID не совпадает с выбранной станцией.")
        return uploaded

    def forecast(
        self, station: str, day: pd.Timestamp, *, history: pd.DataFrame | None = None,
        algorithm: str = CATBOOST,
    ) -> dict:
        started = perf_counter()
        if station not in self.histories:
            raise DataError("Выберите станцию из списка.")
        if algorithm not in self.models:
            raise DataError("Выбранная модель недоступна. Выберите одну из обученных моделей.")
        models = self.models[algorithm]
        if history is None:
            history = self.histories[station]
        features, reference = features_at(history, day)
        recent = None
        policy = models.interval_policy
        if policy.window_days is not None:
            window_start = max(day - pd.Timedelta(days=policy.window_days), pd.Timestamp(SPLITS["validation_start"]))
            try:
                recent = daily_windows(history, window_start, day)
            except DataError:
                pass  # Sparse history can still support the point forecast and saved intervals.
        times = pd.date_range(day, periods=24, freq="h")
        actual = history.reindex(times)
        results = [
            {"DateTime": time.isoformat(timespec="minutes"),
             "source": "interpolated" if time.hour % 2 else "model"}
            for time in times
        ]
        metrics = {}
        for index, target in enumerate(TARGETS):
            columns = models.metadata[station][target]["features"]
            model = models.stations[station][target]
            matrix = pd.DataFrame([features], columns=columns)
            anchor_pred = predict_changes(model, matrix, reference[index])[0]
            offsets = np.asarray(models.intervals[station][target])
            if recent is not None:
                past_predictions = predict_changes(model, recent.features[columns], recent.references[:, index])
                residuals = np.abs(recent.actual[:, :, index] - past_predictions)
                try:
                    offsets = offsets_before(recent.features.index, residuals, day, policy)
                except DataError:
                    pass  # Keep saved intervals when there are too few observed anchors.
            predicted = hourly_values(anchor_pred)
            lower = hourly_values(anchor_pred + offsets[0])
            upper = hourly_values(anchor_pred + offsets[1])
            observed = actual[target].to_numpy()
            metrics[target] = errors(observed, predicted)
            for hour, row in enumerate(results):
                estimate = float(predicted[hour])
                measurement = float(observed[hour]) if np.isfinite(observed[hour]) else None
                row.update({
                    target: estimate,
                    f"{target}_lower": float(lower[hour]),
                    f"{target}_upper": float(upper[hour]),
                    f"{target}_actual": measurement,
                    f"{target}_diff": estimate - measurement if measurement is not None else None,
                })
        return {
            "station": station,
            "date": day.strftime("%Y-%m-%d"),
            "model": algorithm,
            "rows": results,
            "metrics": metrics,
            "seconds": perf_counter() - started,
        }


def csv_text(rows: list[dict]) -> str:
    output = StringIO(newline="")
    writer = csv.DictWriter(output, CSV_FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()
