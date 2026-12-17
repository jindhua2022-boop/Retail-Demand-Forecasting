"""Central configuration. Keep experiment settings in one place."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw"
RESULTS_DIR = PROJECT_ROOT / "results"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
LOG_DIR = PROJECT_ROOT / "logs"

DATA_FILES = {
    "calendar": DATA_DIR / "calendar.csv",
    "sales_validation": DATA_DIR / "sales_train_validation.csv",
    "sales_evaluation": DATA_DIR / "sales_train_evaluation.csv",
    "sell_prices": DATA_DIR / "sell_prices.csv",
    "sample_submission": DATA_DIR / "sample_submission.csv",
}

# Canonical forecasting protocol from the reviewed notebook.
SEED = 42
INPUT_DAYS = 83
FORECAST_HORIZON = 7
TRAIN_END_DAY = 1857
VALIDATION_START_DAY = 1858
VALIDATION_END_DAY = 1885
HOLDOUT_START_DAY = 1886
HOLDOUT_END_DAY = 1913
GRAPH_TOP_K = 10

def ensure_directories() -> None:
    for path in (
        DATA_DIR, RESULTS_DIR / "dataset", RESULTS_DIR / "forecasting",
        RESULTS_DIR / "graph", RESULTS_DIR / "uncertainty",
        RESULTS_DIR / "inventory", RESULTS_DIR / "optimization",
        CHECKPOINT_DIR, LOG_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)
