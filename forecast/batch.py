import argparse
import csv
import logging
from pathlib import Path

import pandas as pd

from .config import ALGORITHMS, CATBOOST, STATIONS
from .data import DataError
from .service import CSV_FIELDS, ForecastService, parse_day


LOGGER = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Пакетный прогноз давления по диапазону дат.")
    parser.add_argument("--station", choices=STATIONS, required=True)
    parser.add_argument("--model", choices=ALGORITHMS, default=CATBOOST)
    parser.add_argument("--from", dest="start", required=True)
    parser.add_argument("--to", dest="end", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--history", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    try:
        first, last = parse_day(args.start), parse_day(args.end)
        if first > last:
            raise DataError("Конечная дата должна быть не раньше начальной.")
        service = ForecastService()
        if args.model not in service.models:
            raise DataError("Для выбранной модели ещё нет обученных весов и интервалов.")
        payload = args.history.read_bytes() if args.history else None
        history = service.history_for(args.station, payload, args.history.name if args.history else None)
        with args.output.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, CSV_FIELDS)
            writer.writeheader()
            for day in pd.date_range(first, last, freq="D"):
                try:
                    result = service.forecast(args.station, day, history=history, algorithm=args.model)
                except DataError as exc:
                    LOGGER.warning("%s: %s", day.date(), exc)
                    continue
                writer.writerows(result["rows"])
                LOGGER.info("%s: 24 строки, %.3f с", day.date(), result["seconds"])
    except (DataError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
