import json
from pathlib import Path

from catboost import CatBoostRegressor
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from .config import ALGORITHMS, ANCHOR_HOURS, ARTIFACTS, CATBOOST, CONFIG, MODEL, RANDOM_FOREST, TARGETS
from .data import DataError
from .features import TELEMETRY_PREFIXES


Model = CatBoostRegressor | RandomForestRegressor


def fit_model(features: pd.DataFrame, changes: np.ndarray, algorithm: str = CATBOOST) -> Model:
    if algorithm == CATBOOST:
        model = CatBoostRegressor(
            loss_function="MultiRMSE",
            iterations=MODEL["iterations"],
            depth=MODEL["depth"],
            learning_rate=MODEL["learning_rate"],
            random_seed=MODEL["seed"],
            thread_count=MODEL["thread_count"],
            allow_writing_files=False,
            verbose=False,
        )
    elif algorithm == RANDOM_FOREST:
        model = RandomForestRegressor(
            **CONFIG[RANDOM_FOREST],
            random_state=MODEL["seed"],
            n_jobs=MODEL["thread_count"],
        )
    else:
        raise DataError("Выберите CatBoost или Random Forest.")
    model.fit(features, changes)
    return model


def pressure_columns(features: pd.DataFrame) -> list[str]:
    return [column for column in features if not column.startswith(TELEMETRY_PREFIXES)]


def predict_changes(
    model: Model, features: pd.DataFrame, reference: np.ndarray
) -> np.ndarray:
    options = {"thread_count": MODEL["thread_count"]} if isinstance(model, CatBoostRegressor) else {}
    changes = model.predict(features, **options)
    return np.asarray(changes) + np.asarray(reference).reshape(-1, 1)


def artifact_directory(algorithm: str) -> Path:
    if algorithm == CATBOOST:
        return ARTIFACTS
    if algorithm == RANDOM_FOREST:
        return ARTIFACTS / RANDOM_FOREST
    raise DataError("Выберите CatBoost или Random Forest.")


def load_metadata(algorithm: str = CATBOOST) -> dict:
    path = artifact_directory(algorithm) / "models.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise DataError(
            f"Модели {ALGORITHMS[algorithm]} не подготовлены. "
            f"Выполните python -m forecast.training validate --model {algorithm}."
        ) from exc


def save_model(model: Model, path: Path) -> None:
    if isinstance(model, CatBoostRegressor):
        model.save_model(str(path))
    else:
        joblib.dump(model, path, compress=3)


def load_station_models(station: str, metadata: dict, algorithm: str = CATBOOST) -> dict[str, Model]:
    models = {}
    directory = artifact_directory(algorithm)
    for target in TARGETS:
        path = directory / metadata[station][target]["file"]
        if algorithm == CATBOOST:
            model = CatBoostRegressor()
            model.load_model(str(path))
        else:
            model = joblib.load(path)
        models[target] = model
    return models


def hourly_values(anchors: np.ndarray) -> np.ndarray:
    return np.interp(np.arange(24), ANCHOR_HOURS, anchors)
