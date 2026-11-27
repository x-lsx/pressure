import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from urllib.parse import parse_qs, urlsplit

from .config import ALGORITHMS, CATBOOST, CONFIG, ROOT, STATIONS
from .data import DataError
from .service import ForecastService, csv_text, parse_day


LOGGER = logging.getLogger(__name__)
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}


class RequestHandler(BaseHTTPRequestHandler):
    service: ForecastService

    def respond(self, status: int, content_type: str, body: bytes, filename: str | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(body)

    def respond_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.respond(status, "application/json; charset=utf-8", body)

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/api/stations":
            self.respond_json(HTTPStatus.OK, {
                "stations": STATIONS,
                "models": {name: ALGORITHMS[name] for name in self.service.models},
                "default_date": self.service.histories[STATIONS[0]].index[-1].date().isoformat(),
            })
        elif path in STATIC:
            name, content_type = STATIC[path]
            content = (ROOT / "forecast" / "static" / name).read_bytes()
            self.respond(HTTPStatus.OK, content_type, content)
        else:
            self.respond_json(HTTPStatus.NOT_FOUND, {"error": "Страница не найдена."})

    def do_POST(self) -> None:
        url = urlsplit(self.path)
        if url.path not in {"/api/forecast", "/api/export"}:
            self.respond_json(HTTPStatus.NOT_FOUND, {"error": "Страница не найдена."})
            return
        query = {key: values[0] for key, values in parse_qs(url.query).items()}
        try:
            if self.headers.get("Transfer-Encoding"):
                raise DataError("Загрузите файл с известным размером.")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 <= length <= CONFIG["web"]["max_upload_bytes"]:
                raise DataError("Допустимый размер файла — до 10 МБ.")
            day = parse_day(query.get("date", ""))
            station = query.get("station", "")
            algorithm = query.get("model", CATBOOST)
            filename = query.get("filename")
            body = self.rfile.read(length) if filename or length else None
            history = self.service.history_for(station, body, filename)
            result = self.service.forecast(station, day, history=history, algorithm=algorithm)
        except DataError as exc:
            self.respond_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        except ValueError:
            self.respond_json(HTTPStatus.BAD_REQUEST, {"error": "Некорректные параметры запроса."})
            return
        except Exception:
            LOGGER.exception("Ошибка запроса прогноза")
            self.respond_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Не удалось построить прогноз."})
            return

        if url.path == "/api/export":
            filename = f"pressure-{station.split('-')[-1]}-{result['date']}.csv"
            self.respond(HTTPStatus.OK, "text/csv; charset=utf-8",
                         csv_text(result["rows"]).encode("utf-8-sig"), filename)
        else:
            self.respond_json(HTTPStatus.OK, result)

    def log_message(self, format: str, *args) -> None:
        LOGGER.info(format, *args)


def main() -> None:
    parser = argparse.ArgumentParser(description="Локальное приложение прогноза давления.")
    parser.add_argument("--port", type=int, default=CONFIG["web"]["port"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    try:
        RequestHandler.service = ForecastService()
    except DataError as exc:
        parser.exit(1, f"{exc}\n")
    with ThreadingHTTPServer(("127.0.0.1", args.port), RequestHandler) as server:
        LOGGER.info("Приложение запущено: http://127.0.0.1:%d", args.port)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
