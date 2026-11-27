import argparse
from dataclasses import asdict, dataclass
import json
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import pandas as pd

from .calibration import IntervalPolicy, offsets_before
from .config import ALGORITHMS, ANCHOR_HOURS, ARTIFACTS, CATBOOST, CONFIG, MODEL, SPLITS, STATIONS, TARGETS
from .data import station_history
from .features import DailyWindows, daily_windows, seasonal_pressures
from .metrics import coverage, errors
from .model import (
    artifact_directory, fit_model, load_metadata, load_station_models, predict_changes,
    pressure_columns, save_model,
)


LOGGER = logging.getLogger(__name__)
BASELINES = ("yesterday", "last_week", "persistence")
VARIANTS = ("pressure", "pressure_telemetry")


@dataclass
class Examples(DailyWindows):
    baselines: dict[str, np.ndarray]


def examples_for(history: pd.DataFrame, start, end) -> Examples:
    windows = daily_windows(history, start, end)
    days = windows.features.index
    baselines = {
        "yesterday": np.stack([seasonal_pressures(history, day, 1) for day in days]),
        "last_week": np.stack([seasonal_pressures(history, day, 7) for day in days]),
        "persistence": np.repeat(windows.references[:, None, :], len(ANCHOR_HOURS), axis=1),
    }
    return Examples(windows.features, windows.references, windows.actual, baselines)


def complete_targets(examples: Examples, index: int) -> tuple[np.ndarray, np.ndarray]:
    actual = examples.actual[:, :, index]
    mask = np.isfinite(actual).all(axis=1)
    return mask, actual[mask] - examples.references[mask, index, None]


def metric_rows(examples: Examples, index: int, predicted: dict[str, np.ndarray]) -> list[dict]:
    actual = examples.actual[:, :-1, index]
    paired = np.logical_and.reduce([np.isfinite(values[:, :-1]) for values in predicted.values()])
    paired_actual = np.where(paired, actual, np.nan)
    return [{"method": method, **errors(paired_actual, values[:, :-1])}
            for method, values in predicted.items()]


def baseline_predictions(examples: Examples, index: int) -> dict:
    return {name: values[:, :, index] for name, values in examples.baselines.items()}


def export_split(examples: Examples, station: str) -> pd.DataFrame:
    result = examples.features.assign(station=station)
    for index, target in enumerate(TARGETS):
        result[f"{target}_reference"] = examples.references[:, index]
        for step, hour in enumerate(ANCHOR_HOURS):
            result[f"{target}_at_{hour:02d}h"] = examples.actual[:, step, index]
    return result.reset_index()


def write_split(name: str, frames: list[pd.DataFrame]) -> None:
    pd.concat(frames, ignore_index=True).to_csv(ARTIFACTS / f"{name}.csv", index=False, encoding="utf-8-sig")


def write_json(path: Path, content: dict) -> None:
    stream = NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}-",
                                encoding="utf-8", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump(content, stream, ensure_ascii=False, indent=2)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def validate(algorithm: str = CATBOOST) -> None:
    output = artifact_directory(algorithm)
    (output / "models").mkdir(parents=True, exist_ok=True)
    model_extension = ".cbm" if algorithm == CATBOOST else ".joblib"
    training_exports, validation_exports, records = [], [], []
    metadata = {}
    for station in STATIONS:
        LOGGER.info("%s: подготовка обучения и октябрьской валидации", station)
        history = station_history(station)
        train = examples_for(history, SPLITS["train_start"], SPLITS["validation_start"])
        validation = examples_for(history, SPLITS["validation_start"], SPLITS["calibration_start"])
        training_exports.append(export_split(train, station))
        validation_exports.append(export_split(validation, station))
        metadata[station] = {}
        pressure = pressure_columns(train.features)

        for index, target in enumerate(TARGETS):
            mask, changes = complete_targets(train, index)
            fitted = {}
            predictions = baseline_predictions(validation, index)
            for variant, columns in zip(VARIANTS, (pressure, list(train.features))):
                LOGGER.info("%s %s: %s, признаки %s, дней обучения %d",
                            station, target, ALGORITHMS[algorithm], variant, mask.sum())
                model = fit_model(train.features.loc[mask, columns], changes, algorithm)
                predictions[variant] = predict_changes(model, validation.features[columns],
                                                       validation.references[:, index])
                fitted[variant] = (model, columns)
            comparison = metric_rows(validation, index, predictions)
            scores = {row["method"]: row["mape"] for row in comparison}
            best = min(VARIANTS, key=lambda name: scores[name])
            model, columns = fitted[best]
            filename = f"models/{station.split('-')[-1]}_{target}{model_extension}"
            save_model(model, output / filename)
            metadata[station][target] = {"file": filename, "variant": best, "features": columns}
            for row in comparison:
                records.append({"station": station, "target": target,
                                "selected": row["method"] == best, **row})
            LOGGER.info("%s %s: выбран %s, MAPE %.3f%%", station, target, best, scores[best])

    write_split("train", training_exports)
    write_split("val", validation_exports)
    pd.DataFrame(records).to_csv(output / "october_comparison.csv", index=False, encoding="utf-8-sig")
    write_json(output / "models.json", metadata)


def predictions_for(examples: Examples, index: int, model, columns: list[str]) -> np.ndarray:
    return predict_changes(model, examples.features[columns], examples.references[:, index])


def interval_quality(actual: np.ndarray, predicted: np.ndarray, offsets: np.ndarray) -> tuple[float, float]:
    observed = actual[:, :-1]
    lower = (predicted + offsets[..., 0, :])[:, :-1]
    upper = (predicted + offsets[..., 1, :])[:, :-1]
    return coverage(observed, lower, upper), float((upper - lower)[np.isfinite(observed)].mean())


def offsets_for_days(
    known_days: pd.DatetimeIndex, residuals: np.ndarray, days: pd.DatetimeIndex,
    policy: IntervalPolicy, *, fixed_cutoff: pd.Timestamp,
) -> np.ndarray:
    if policy.window_days is None:
        return offsets_before(known_days, residuals, fixed_cutoff, policy)
    return np.stack([offsets_before(known_days, residuals, day, policy) for day in days])


def validate_intervals(algorithm: str, metadata: dict) -> IntervalPolicy:
    settings = CONFIG["interval_calibration"]
    validation_start = pd.Timestamp(SPLITS["validation_start"])
    test_start = pd.Timestamp(SPLITS["test_start"])
    first_fold = validation_start + pd.Timedelta(days=settings["initial_days"])
    fold_starts = pd.date_range(first_fold, test_start, freq=f"{settings['fold_days']}D", inclusive="left")
    folds = list(zip(fold_starts, [*fold_starts[1:], test_start]))
    candidates = {
        f"{'fixed' if window is None else f'rolling_{window}d'}_x{scale:g}": IntervalPolicy(window, scale)
        for window in (None, *settings["rolling_days"])
        for scale in settings["scales"]
    }
    records = []
    for station in STATIONS:
        models = load_station_models(station, metadata, algorithm)
        history = examples_for(station_history(station), validation_start, test_start)
        days = history.features.index
        for index, target in enumerate(TARGETS):
            actual = history.actual[:, :, index]
            predicted = predictions_for(history, index, models[target], metadata[station][target]["features"])
            residuals = np.abs(actual - predicted)
            for start, end in folds:
                selected = (days >= start) & (days < end)
                for name, policy in candidates.items():
                    offsets = offsets_for_days(days, residuals, days[selected], policy, fixed_cutoff=start)
                    observed_coverage, width = interval_quality(actual[selected], predicted[selected], offsets)
                    records.append({
                        "method": name, "fold_start": start.date(), "fold_end_exclusive": end.date(),
                        "station": station, "target": target, "coverage": observed_coverage, "width": width,
                    })
    results = pd.DataFrame(records)
    nominal = MODEL["interval_level"] * 100
    tolerance = CONFIG["quality"]["coverage_tolerance_pp"]
    fold_scores = results.groupby(["method", "fold_start"])[["coverage", "width"]].mean()
    fold_scores["distance"] = (fold_scores["coverage"] - nominal).abs()
    fold_scores["outside_tolerance"] = fold_scores["distance"] > tolerance
    rankings = fold_scores.groupby("method").agg(
        folds_outside_tolerance=("outside_tolerance", "sum"),
        mean_distance=("distance", "mean"),
        mean_coverage=("coverage", "mean"),
        mean_width=("width", "mean"),
    ).sort_values(["folds_outside_tolerance", "mean_distance", "mean_width"])
    chosen = rankings.index[0]
    rankings["selected"] = rankings.index == chosen
    output = artifact_directory(algorithm)
    rankings.to_csv(output / "interval_validation.csv", encoding="utf-8-sig")
    results.to_csv(output / "interval_validation_folds.csv", index=False, encoding="utf-8-sig")
    LOGGER.info("%s: по октябрю и ноябрю выбран %s, покрытие %.1f%%, ширина %.2f",
                ALGORITHMS[algorithm], chosen, rankings.iloc[0]["mean_coverage"], rankings.iloc[0]["mean_width"])
    return candidates[chosen]


def evaluate(algorithm: str = CATBOOST) -> None:
    output = artifact_directory(algorithm)
    metadata = load_metadata(algorithm)
    policy = validate_intervals(algorithm, metadata)
    test_start = pd.Timestamp(SPLITS["test_start"])
    calibration_start = pd.Timestamp(SPLITS["calibration_start"])
    intervals, comparisons, outputs = {}, [], []
    calibration_exports, test_exports = [], []
    for station in STATIONS:
        LOGGER.info("%s: проверка выбранных интервалов на декабре", station)
        history = station_history(station)
        models = load_station_models(station, metadata, algorithm)
        calibration = examples_for(history, SPLITS["calibration_start"], SPLITS["test_start"])
        test = examples_for(history, SPLITS["test_start"], SPLITS["test_end"])
        interval_history = examples_for(history, SPLITS["validation_start"], SPLITS["test_end"])
        known_days = interval_history.features.index
        november = known_days >= calibration_start
        calibration_exports.append(export_split(calibration, station))
        test_exports.append(export_split(test, station))
        intervals[station] = {}

        for index, target in enumerate(TARGETS):
            columns = metadata[station][target]["features"]
            past_predictions = predictions_for(interval_history, index, models[target], columns)
            residuals = np.abs(interval_history.actual[:, :, index] - past_predictions)
            fallback_offsets = offsets_before(known_days, residuals, test_start, policy)
            intervals[station][target] = fallback_offsets.tolist()
            predicted = predictions_for(test, index, models[target], columns)
            offsets = offsets_for_days(known_days, residuals, test.features.index, policy, fixed_cutoff=test_start)
            initial = offsets_before(known_days[november], residuals[november], test_start, IntervalPolicy())
            actual_anchors = test.actual[:, :, index]
            interval_coverage, interval_width = interval_quality(actual_anchors, predicted, offsets)
            initial_coverage, initial_width = interval_quality(actual_anchors, predicted, initial)
            baseline_scores = metric_rows(test, index, {
                algorithm: predicted, **baseline_predictions(test, index),
            })
            actual = test.actual[:, :-1, index]
            point_scores = errors(actual, predicted[:, :-1])
            matched_baselines = {row["method"]: row for row in baseline_scores[1:]}
            model_matched = baseline_scores[0]
            outputs.append({
                "station": station,
                "target": target,
                **point_scores,
                "coverage": interval_coverage,
                "interval_width": interval_width,
                "initial_coverage": initial_coverage,
                "initial_interval_width": initial_width,
                "beats_yesterday": all(model_matched[key] < matched_baselines["yesterday"][key]
                                       for key in ("mape", "mae")),
                "beats_last_week": all(model_matched[key] < matched_baselines["last_week"][key]
                                       for key in ("mape", "mae")),
            })
            comparisons.extend({"station": station, "target": target, **row} for row in baseline_scores)

    write_json(output / "intervals.json", {"_policy": asdict(policy), **intervals})
    write_split("calibration", calibration_exports)
    write_split("test", test_exports)
    pd.DataFrame(comparisons).to_csv(output / "december_comparison.csv", index=False, encoding="utf-8-sig")
    write_summary(outputs, algorithm, policy)


def write_summary(results: list[dict], algorithm: str, policy: IntervalPolicy) -> None:
    output = artifact_directory(algorithm)
    frame = pd.DataFrame(results)
    frame.to_csv(output / "december_metrics.csv", index=False, encoding="utf-8-sig")
    station_mape = frame.groupby("station")["mape"].mean()
    calibration = (
        f"скользящее окно за последние {policy.window_days} дней" if policy.window_days is not None
        else "фиксированная ширина по ошибкам октября и ноября"
    )
    lines = [
        "# Проверка декабрьского прогноза",
        "",
        f"{ALGORITHMS[algorithm]}. Декабрь 2023 года. Один прогноз на сутки по каждой станции.",
        "Модели обучены до октября. Набор признаков выбран на октябре.",
        f"Для 90%-х интервалов выбрано {calibration}. Множитель полуширины — {policy.scale:g}.",
        "Способ калибровки выбран на четырёх последовательных отрезках октября и ноября. "
        "При пересчёте учитываются замеры со временем до начала прогнозируемых суток.",
        "Декабрьское сравнение ретроспективное. Этот месяц уже использовали для оценки исходных моделей.",
        "В оценку входят фактические положительные измерения с 00:00 до 22:00.",
        "Для сравнения методов используются общие точки с доступными базовыми прогнозами.",
        "",
        "| КС | Ряд | Точек | MAPE, % | MAE | RMSE | Покрытие, % | Лучше «вчера» | Лучше «неделю назад» |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in results:
        lines.append(
            f"| {row['station']} | {row['target']} | {row['points']} | {row['mape']:.3f} | "
            f"{row['mae']:.3f} | {row['rmse']:.3f} | {row['coverage']:.1f} | "
            f"{'да' if row['beats_yesterday'] else 'нет'} | {'да' if row['beats_last_week'] else 'нет'} |"
        )
    overall_mape = frame["mape"].mean()
    worst_station = station_mape.max()
    observed_coverage = frame["coverage"].mean()
    initial_coverage = frame["initial_coverage"].mean()
    width = frame["interval_width"].mean()
    initial_width = frame["initial_interval_width"].mean()
    nominal_coverage = MODEL["interval_level"] * 100
    quality = CONFIG["quality"]
    min_coverage = nominal_coverage - quality["coverage_tolerance_pp"]
    max_coverage = nominal_coverage + quality["coverage_tolerance_pp"]
    mape_ok = overall_mape <= quality["max_mean_mape"] and worst_station <= quality["max_station_mape"]
    coverage_ok = min_coverage <= observed_coverage <= max_coverage
    lines.extend((
        "",
        f"Среднее MAPE по восьми рядам — {overall_mape:.3f}%.",
        f"Максимальное MAPE по КС — {worst_station:.3f}% (среднее по двум рядам КС).",
        f"Среднее покрытие 90%-х интервалов — {observed_coverage:.1f}%.",
        f"При исходной калибровке на ноябре покрытие составляло {initial_coverage:.1f}%.",
        f"Средняя полная ширина интервала — {width:.2f} единиц давления (исходная — {initial_width:.2f}).",
        "",
        f"Пороги MAPE — {'выполнены' if mape_ok else 'не выполнены'}.",
        f"Покрытие {min_coverage:.0f}–{max_coverage:.0f}% — "
        f"{'выполнено' if coverage_ok else 'не выполнено'}.",
    ))
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучение и оценка модели давления.")
    parser.add_argument("stage", choices=("validate", "evaluate"))
    parser.add_argument("--model", choices=ALGORITHMS, default=CATBOOST)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    edges = [SPLITS[key] for key in (
        "train_start", "validation_start", "calibration_start", "test_start", "test_end",
    )]
    if any(left >= right for left, right in zip(edges, edges[1:])):
        parser.exit(1, "Границы выборок должны идти строго по возрастанию.\n")
    started = perf_counter()
    if args.stage == "validate":
        validate(args.model)
    else:
        evaluate(args.model)
    LOGGER.info("Готово за %.1f с", perf_counter() - started)


if __name__ == "__main__":
    main()
