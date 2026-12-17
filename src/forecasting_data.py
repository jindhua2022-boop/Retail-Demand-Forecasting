"""Prepare and validate chronological forecasting windows for the M5 dataset."""

import json

import numpy as np

from .config import (
    INPUT_DAYS,
    FORECAST_HORIZON,
    TRAIN_END_DAY,
    VALIDATION_START_DAY,
    VALIDATION_END_DAY,
    HOLDOUT_START_DAY,
    HOLDOUT_END_DAY,
    RESULTS_DIR,
)

from .data_preprocessing import load_sales_validation


def prepare_forecasting_data():
    """Create and validate training, validation, and internal holdout metadata."""

    # ---------------------------------------------------------
    # 1. Validate forecasting configuration
    # ---------------------------------------------------------
    if INPUT_DAYS <= 0:
        raise ValueError("INPUT_DAYS must be positive.")

    if FORECAST_HORIZON <= 0:
        raise ValueError("FORECAST_HORIZON must be positive.")

    if TRAIN_END_DAY <= INPUT_DAYS:
        raise ValueError("Training period is too short.")

    if VALIDATION_START_DAY != TRAIN_END_DAY + 1:
        raise ValueError(
            "Validation must begin immediately after training."
        )

    if VALIDATION_END_DAY < VALIDATION_START_DAY:
        raise ValueError("Invalid validation day range.")

    if HOLDOUT_START_DAY != VALIDATION_END_DAY + 1:
        raise ValueError(
            "Internal holdout must begin immediately after validation."
        )

    if HOLDOUT_END_DAY < HOLDOUT_START_DAY:
        raise ValueError("Invalid internal holdout day range.")

    # ---------------------------------------------------------
    # 2. Load and validate sales data
    # ---------------------------------------------------------
    sales = load_sales_validation()

    day_columns = [
        f"d_{i}" for i in range(1, HOLDOUT_END_DAY + 1)
    ]

    missing_columns = [
        column for column in day_columns
        if column not in sales.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing sales day columns: {missing_columns[:10]}"
        )

    sales_matrix = sales[day_columns].to_numpy(
        dtype=np.float32
    )

    if sales_matrix.ndim != 2:
        raise ValueError("Sales matrix must be two-dimensional.")

    if sales_matrix.shape[0] != 30490:
        raise ValueError(
            f"Expected 30490 sales series, "
            f"found {sales_matrix.shape[0]}."
        )

    if not np.isfinite(sales_matrix).all():
        raise ValueError(
            "Sales matrix contains non-finite values."
        )

    if (sales_matrix < 0).any():
        raise ValueError(
            "Negative sales values found."
        )

    series_count = sales_matrix.shape[0]
    available_days = sales_matrix.shape[1]

    # ---------------------------------------------------------
    # 3. Generate validation and holdout window metadata
    # ---------------------------------------------------------
    def create_windows(target_start, target_end):
        windows = []

        for target_day in range(
            target_start,
            target_end + 1,
            FORECAST_HORIZON,
        ):
            target_end_day = (
                target_day + FORECAST_HORIZON - 1
            )

            if target_end_day > target_end:
                raise ValueError(
                    "Incomplete forecast target window."
                )

            history_start = target_day - INPUT_DAYS
            history_end = target_day - 1

            if history_start < 1:
                raise ValueError(
                    "Insufficient historical input days."
                )

            x = sales_matrix[
                :,
                history_start - 1:history_end,
            ]

            y = sales_matrix[
                :,
                target_day - 1:target_end_day,
            ]

            if x.shape != (series_count, INPUT_DAYS):
                raise ValueError(
                    f"Unexpected input shape: {x.shape}"
                )

            if y.shape != (
                series_count,
                FORECAST_HORIZON,
            ):
                raise ValueError(
                    f"Unexpected target shape: {y.shape}"
                )

            windows.append({
                "input_start_day": history_start,
                "input_end_day": history_end,
                "target_start_day": target_day,
                "target_end_day": target_end_day,
                "input_shape": list(x.shape),
                "target_shape": list(y.shape),
            })

        return windows

    validation_windows = create_windows(
        VALIDATION_START_DAY,
        VALIDATION_END_DAY,
    )

    holdout_windows = create_windows(
        HOLDOUT_START_DAY,
        HOLDOUT_END_DAY,
    )

    # ---------------------------------------------------------
    # 4. Generate canonical training-window schedule
    # ---------------------------------------------------------
    TRAIN_STRIDE = FORECAST_HORIZON

    training_window_count = (
        TRAIN_END_DAY - INPUT_DAYS
    ) // FORECAST_HORIZON

    if training_window_count <= 0:
        raise ValueError(
            "No complete training windows can be generated."
        )

    train_starts = list(
        range(
            0,
            available_days - INPUT_DAYS - FORECAST_HORIZON + 1,
            TRAIN_STRIDE,
        )
    )

    # Restrict training windows to the training period.
    train_starts = [
        start for start in train_starts
        if (
            start + INPUT_DAYS + FORECAST_HORIZON
            <= TRAIN_END_DAY
        )
    ]

    if len(train_starts) != training_window_count:
        raise AssertionError(
            f"Expected {training_window_count} training windows, "
            f"found {len(train_starts)}."
        )

    first_training_target_start = (
        train_starts[0] + INPUT_DAYS + 1
    )

    first_training_target_end = (
        train_starts[0] + INPUT_DAYS + FORECAST_HORIZON
    )

    last_training_target_start = (
        train_starts[-1] + INPUT_DAYS + 1
    )

    last_training_target_end = (
        train_starts[-1] + INPUT_DAYS + FORECAST_HORIZON
    )

    unused_training_days = (
        TRAIN_END_DAY - last_training_target_end
    )

    if first_training_target_start != INPUT_DAYS + 1:
        raise AssertionError(
            "Unexpected first training target day."
        )

    if last_training_target_end > TRAIN_END_DAY:
        raise AssertionError(
            "Training target extends beyond training period."
        )

    if unused_training_days < 0:
        raise AssertionError(
            "Invalid number of unused training days."
        )

    # Verify that consecutive target windows do not overlap.
    for previous_start, current_start in zip(
        train_starts[:-1],
        train_starts[1:],
    ):
        previous_target_end = (
            previous_start + INPUT_DAYS + FORECAST_HORIZON
        )

        current_target_start = (
            current_start + INPUT_DAYS + 1
        )

        if current_target_start != previous_target_end + 1:
            raise AssertionError(
                "Training target windows are not consecutive "
                "and non-overlapping."
            )

    # ---------------------------------------------------------
    # 5. Validate validation and holdout window counts
    # ---------------------------------------------------------
    expected_validation_windows = (
        (VALIDATION_END_DAY - VALIDATION_START_DAY + 1)
        // FORECAST_HORIZON
    )

    expected_holdout_windows = (
        (HOLDOUT_END_DAY - HOLDOUT_START_DAY + 1)
        // FORECAST_HORIZON
    )

    if len(validation_windows) != expected_validation_windows:
        raise AssertionError(
            "Unexpected validation window count."
        )

    if len(holdout_windows) != expected_holdout_windows:
        raise AssertionError(
            "Unexpected holdout window count."
        )

    # ---------------------------------------------------------
    # 6. Prepare experiment summary
    # ---------------------------------------------------------
    summary = {
        "series_count": int(series_count),
        "available_sales_days": int(available_days),
        "input_history_days": int(INPUT_DAYS),
        "forecast_horizon_days": int(FORECAST_HORIZON),

        "training": {
            "historical_days": int(TRAIN_END_DAY),
            "stride_days": int(TRAIN_STRIDE),
            "window_count": int(training_window_count),
            "first_input_start_day": (
                train_starts[0] + 1
            ),
            "first_input_end_day": (
                train_starts[0] + INPUT_DAYS
            ),
            "first_target_start_day": int(
                first_training_target_start
            ),
            "first_target_end_day": int(
                first_training_target_end
            ),
            "last_input_start_day": (
                train_starts[-1] + 1
            ),
            "last_input_end_day": (
                train_starts[-1] + INPUT_DAYS
            ),
            "last_target_start_day": int(
                last_training_target_start
            ),
            "last_complete_target_end_day": int(
                last_training_target_end
            ),
            "unused_trailing_days": int(
                unused_training_days
            ),
            "unused_trailing_day_range": (
                [
                    last_training_target_end + 1,
                    TRAIN_END_DAY,
                ]
                if unused_training_days > 0
                else None
            ),
            "target_windows_non_overlapping": True,
        },

        "validation": {
            "window_count": len(validation_windows),
            "windows": validation_windows,
        },

        "internal_holdout": {
            "window_count": len(holdout_windows),
            "windows": holdout_windows,
        },

        "note": (
            "Training uses chronological, non-overlapping "
            "weekly target windows. Validation and internal "
            "holdout inputs use actual historical observations. "
            "Later validation and holdout windows are not "
            "recursive forecast inputs."
        ),
    }

    # ---------------------------------------------------------
    # 7. Save summary
    # ---------------------------------------------------------
    output_dir = RESULTS_DIR / "forecasting"
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        output_dir / "forecasting_window_summary.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
        )

    print(json.dumps(summary, indent=4))

    print(
        f"\nForecasting window summary saved to: {output_path}"
    )

    return summary
