from pathlib import Path
import tomllib


ROOT = Path(__file__).resolve().parent.parent
with (ROOT / "config.toml").open("rb") as stream:
    CONFIG = tomllib.load(stream)

DATA = CONFIG["data"]
SPLITS = CONFIG["splits"]
MODEL = CONFIG["model"]
STATIONS = tuple(DATA["stations"])
ARTIFACTS = ROOT / MODEL["directory"]
CATBOOST = "catboost"
RANDOM_FOREST = "random_forest"
ALGORITHMS = {CATBOOST: "CatBoost", RANDOM_FOREST: "Random Forest"}
TARGETS = ("P_in", "P_out")
ANCHOR_HOURS = tuple(range(0, 25, 2))
