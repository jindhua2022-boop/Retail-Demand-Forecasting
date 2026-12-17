"""Dataset validation and canonical M5 sales-matrix loading."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_FILES, RESULTS_DIR

META_COLUMNS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]

def _require_file(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {label}: {path}\n"
            "Place the original M5 CSV files in the project's data/raw/ folder."
        )

def load_sales_validation() -> pd.DataFrame:
    path = DATA_FILES["sales_validation"]
    _require_file(path, "sales_train_validation.csv")
    return pd.read_csv(path)

def validate_dataset(write_outputs: bool = True) -> dict:
    """Validate source files and summarize the sales validation table."""
    for key, path in DATA_FILES.items():
        _require_file(path, key)

    sales = load_sales_validation()
    calendar = pd.read_csv(DATA_FILES["calendar"])
    prices = pd.read_csv(DATA_FILES["sell_prices"])
    evaluation = pd.read_csv(DATA_FILES["sales_evaluation"])

    day_columns = [c for c in sales.columns if c.startswith("d_")]
    if len(day_columns) != 1913:
        raise ValueError(f"Expected 1913 validation day columns; found {len(day_columns)}.")
    if not set(META_COLUMNS).issubset(sales.columns):
        raise ValueError("Sales file is missing one or more required metadata columns.")

    values = sales[day_columns]
    summary = {
        "sales_train_validation_shape": list(sales.shape),
        "sales_train_evaluation_shape": list(evaluation.shape),
        "calendar_shape": list(calendar.shape),
        "sell_prices_shape": list(prices.shape),
        "series_count": int(len(sales)),
        "day_count": int(len(day_columns)),
        "metadata_columns": META_COLUMNS,
        "first_day_column": day_columns[0],
        "last_day_column": day_columns[-1],
        "missing_cells_in_sales": int(sales.isna().sum().sum()),
        "duplicate_series_ids": int(sales["id"].duplicated().sum()),
        "negative_sales_values": int((values.to_numpy() < 0).sum()),
        "zero_sales_fraction": float((values.to_numpy() == 0).mean()),
        "total_units": int(values.to_numpy(dtype=np.int64).sum()),
        "item_count": int(sales["item_id"].nunique()),
        "store_count": int(sales["store_id"].nunique()),
        "state_count": int(sales["state_id"].nunique()),
        "department_count": int(sales["dept_id"].nunique()),
        "category_count": int(sales["cat_id"].nunique()),
        "note": (
            "This validation stage reads the M5 validation sales table. "
            "It does not use official future test targets for model evaluation."
        ),
    }

    if write_outputs:
        out_dir = RESULTS_DIR / "dataset"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "dataset_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        pd.DataFrame([summary]).to_csv(out_dir / "dataset_summary.csv", index=False)

    return summary
