from io import BytesIO
from pathlib import Path

import pandas as pd

from .config import DATA, ROOT, STATIONS, TARGETS


SIGNALS = (*TARGETS, "Tnv", "GPAinwork")
DATE_FORMATS = (
    "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M",
    "%d.%m.%Y %H:%M:%S", "%d.%m.%Y %H:%M",
)


class DataError(ValueError):
    """A data problem that can be displayed to the user."""


def read_history(source: Path | BytesIO, *, filename: str | None = None) -> pd.DataFrame:
    name = filename if filename is not None else source.name
    suffix = Path(name).suffix.lower()
    if suffix not in {".csv", ".xlsx"}:
        raise DataError("Загрузите файл формата CSV или XLSX.")
    try:
        if suffix == ".xlsx":
            frame = pd.read_excel(source, dtype=str)
        else:
            frame = pd.read_csv(source, sep=None, engine="python", dtype=str, encoding="utf-8-sig")
    except Exception as exc:
        raise DataError("Файл не удалось прочитать. Проверьте формат и кодировку UTF-8 для CSV.") from exc

    frame.columns = frame.columns.str.strip()
    if frame.columns.duplicated().any():
        raise DataError("В файле обнаружены столбцы с одинаковыми названиями.")
    missing = set(("DateTime", *TARGETS)).difference(frame.columns)
    if missing:
        raise DataError(f"В файле отсутствуют столбцы: {', '.join(sorted(missing))}.")
    if frame.empty:
        raise DataError("В файле нет строк с измерениями.")

    raw_dates = frame["DateTime"].str.strip()
    dates = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns]")
    for date_format in DATE_FORMATS:
        dates = dates.fillna(pd.to_datetime(raw_dates, format=date_format, errors="coerce"))
    if dates.isna().any():
        raise DataError("В DateTime обнаружена некорректная дата или отсутствует время.")
    if dates.duplicated().any():
        raise DataError("В DateTime обнаружены повторяющиеся отметки времени.")
    if (dates.dt.hour.mod(2).ne(0) | dates.ne(dates.dt.floor("h"))).any():
        raise DataError("Ожидаются отметки на двухчасовой сетке: 00:00, 02:00, …, 22:00.")

    if "ObjectID" in frame and frame["ObjectID"].dropna().nunique() > 1:
        raise DataError("Один входной файл должен содержать измерения одной станции.")

    result = pd.DataFrame(index=pd.DatetimeIndex(dates, name="DateTime"))
    for column in SIGNALS:
        if column not in frame:
            result[column] = float("nan")
            continue
        raw_values = frame[column].str.strip()
        values = pd.to_numeric(raw_values.str.replace(",", ".", regex=False), errors="coerce")
        invalid = values.isna() & raw_values.notna() & raw_values.ne("")
        if invalid.any():
            raise DataError(f"В столбце {column} есть значения, которые нельзя прочитать как числа.")
        if column in TARGETS:
            values = values.where(values.gt(0))
            if values.isna().all():
                raise DataError(f"В столбце {column} нет положительных измерений.")
        result[column] = values.replace([float("inf"), -float("inf")], float("nan")).to_numpy()
    result.attrs["object_id"] = (
        str(frame["ObjectID"].dropna().iloc[0])
        if "ObjectID" in frame and frame["ObjectID"].notna().any()
        else None
    )
    return result.sort_index()


def station_history(station: str) -> pd.DataFrame:
    if station not in STATIONS:
        raise DataError("Выберите КС-15, КС-16, КС-17 или КС-19.")
    path = ROOT / DATA["directory"] / f"{station}P_in_out.csv"
    if not path.is_file():
        raise DataError(f"Файл измерений для {station} не найден.")
    return read_history(path)
