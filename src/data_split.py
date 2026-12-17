"""Create and validate the canonical chronological forecasting split."""

import json

import pandas as pd

from src.config import (
    DATA_FILES,
    INPUT_DAYS,
    FORECAST_HORIZON,
    TRAIN_END_DAY,
    VALIDATION_START_DAY,
    VALIDATION_END_DAY,
    HOLDOUT_START_DAY,
    HOLDOUT_END_DAY,
    RESULTS_DIR,
)


def create_split_summary():
    """Validate day columns and save the canonical split configuration."""

    sales = pd.read_csv(
        DATA_FILES["sales_validation"],
        nrows=1
    )

    day_columns = [
        col for col in sales.columns
        if col.startswith("d_")
    ]

    expected_days = [f"d_{i}" for i in range(1, 1914)]

    assert day_columns == expected_days, (
        "Sales day columns do not match the expected d_1 to d_1913 sequence."
    )

    assert TRAIN_END_DAY + 1 == VALIDATION_START_DAY
    assert VALIDATION_END_DAY + 1 == HOLDOUT_START_DAY

    assert (
        VALIDATION_END_DAY - VALIDATION_START_DAY + 1
    ) % FORECAST_HORIZON == 0

    assert (
        HOLDOUT_END_DAY - HOLDOUT_START_DAY + 1
    ) % FORECAST_HORIZON == 0

    summary = {
        "training": {
            "start": "d_1",
            "end": f"d_{TRAIN_END_DAY}",
            "number_of_days": TRAIN_END_DAY,
        },
        "validation": {
            "start": f"d_{VALIDATION_START_DAY}",
            "end": f"d_{VALIDATION_END_DAY}",
            "number_of_days": (
                VALIDATION_END_DAY - VALIDATION_START_DAY + 1
            ),
        },
        "internal_holdout": {
            "start": f"d_{HOLDOUT_START_DAY}",
            "end": f"d_{HOLDOUT_END_DAY}",
            "number_of_days": (
                HOLDOUT_END_DAY - HOLDOUT_START_DAY + 1
            ),
        },
        "input_history_days": INPUT_DAYS,
        "forecast_horizon_days": FORECAST_HORIZON,
        "validation_windows": (
            VALIDATION_END_DAY - VALIDATION_START_DAY + 1
        ) // FORECAST_HORIZON,
        "holdout_windows": (
            HOLDOUT_END_DAY - HOLDOUT_START_DAY + 1
        ) // FORECAST_HORIZON,
        "series_count": 30490,
        "day_column_count": len(day_columns),
        "note": (
            "Internal chronological holdout. "
            "Not the official M5 competition test set."
        ),
    }

    output_dir = RESULTS_DIR / "dataset"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "canonical_split.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print(json.dumps(summary, indent=4))
    print(f"\nSplit configuration saved to: {output_path}")

    return summary
