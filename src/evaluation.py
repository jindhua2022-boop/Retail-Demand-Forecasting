"""Independent internal holdout evaluation for the canonical ST-GNN."""

import json
import time

import numpy as np
import pandas as pd
import torch

from src.config import (
    DATA_FILES,
    INPUT_DAYS,
    FORECAST_HORIZON,
    HOLDOUT_START_DAY,
    HOLDOUT_END_DAY,
    CHECKPOINT_DIR,
    RESULTS_DIR,
    ensure_directories,
)

from src.stgnn_model import STGNN, load_and_validate_graph


# Zero-based positions corresponding to input periods:
# d1803-d1885, d1810-d1892, d1817-d1899, d1824-d1906.
HOLDOUT_STARTS = [1802, 1809, 1816, 1823]

EXPECTED_SERIES = 30490
EXPECTED_PARAMETERS = 11079

CHECKPOINT_PATH = CHECKPOINT_DIR / "canonical_stgnn_best.pt"

METRICS_PATH = (
    RESULTS_DIR / "forecasting" / "stgnn_holdout_metrics.csv"
)

SUMMARY_PATH = (
    RESULTS_DIR / "forecasting" / "stgnn_holdout_summary.json"
)

FORECAST_PATH = (
    RESULTS_DIR / "forecasting" / "stgnn_holdout_forecasts.npz"
)


def load_holdout_data():
    """Load actual sales through d_1913 for independent evaluation."""

    print("\nLoading internal holdout data...")

    day_columns = [
        f"d_{day}"
        for day in range(1, HOLDOUT_END_DAY + 1)
    ]

    required_columns = ["id"] + day_columns

    sales = pd.read_csv(
        DATA_FILES["sales_validation"],
        usecols=required_columns,
    )

    if len(sales) != EXPECTED_SERIES:
        raise ValueError(
            f"Expected {EXPECTED_SERIES} series; found {len(sales)}."
        )

    if sales["id"].astype(str).duplicated().any():
        raise ValueError("Duplicate series IDs found.")

    actual = sales[day_columns].to_numpy(dtype=np.float32)

    if actual.shape != (EXPECTED_SERIES, HOLDOUT_END_DAY):
        raise ValueError(
            f"Unexpected holdout data shape: {actual.shape}"
        )

    if not np.isfinite(actual).all():
        raise ValueError("Holdout actuals contain non-finite values.")

    if (actual < 0).any():
        raise ValueError("Holdout actuals contain negative sales.")

    print("Holdout data shape:", actual.shape)
    print(
        f"Available actual sales: d1-d{HOLDOUT_END_DAY}"
    )

    return sales["id"].astype(str).to_numpy(), actual


def load_trained_model(device, graph):
    """Load the best validation-selected checkpoint."""

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Training checkpoint not found: {CHECKPOINT_PATH}"
        )

    print("\nLoading best ST-GNN checkpoint...")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )

    required_keys = {
        "model_state_dict",
        "best_epoch",
        "best_validation_loss",
        "input_days",
        "forecast_horizon",
        "model_parameters",
        "graph_nodes",
        "graph_edges",
    }

    missing = required_keys.difference(checkpoint.keys())

    if missing:
        raise ValueError(
            f"Checkpoint missing required metadata: {missing}"
        )

    if checkpoint["input_days"] != INPUT_DAYS:
        raise ValueError("Checkpoint input length mismatch.")

    if checkpoint["forecast_horizon"] != FORECAST_HORIZON:
        raise ValueError("Checkpoint forecast horizon mismatch.")

    if checkpoint["graph_nodes"] != graph["num_nodes"]:
        raise ValueError("Checkpoint graph node count mismatch.")

    if checkpoint["graph_edges"] != graph["num_edges"]:
        raise ValueError("Checkpoint graph edge count mismatch.")

    model = STGNN(
        input_days=INPUT_DAYS,
        forecast_horizon=FORECAST_HORIZON,
        hidden_dim=32,
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    if parameter_count != EXPECTED_PARAMETERS:
        raise ValueError(
            f"Expected {EXPECTED_PARAMETERS} parameters; "
            f"found {parameter_count}."
        )

    model = model.to(device)
    model.eval()

    print("Checkpoint loaded successfully.")
    print("Best training epoch:", checkpoint["best_epoch"])
    print(
        "Best validation loss:",
        checkpoint["best_validation_loss"],
    )
    print("Model parameters:", parameter_count)

    return model, checkpoint


def calculate_metrics(actual, predicted):
    """Calculate regression and aggregate demand metrics."""

    actual = np.asarray(actual, dtype=np.float64).reshape(-1)
    predicted = np.asarray(predicted, dtype=np.float64).reshape(-1)

    if actual.shape != predicted.shape:
        raise ValueError("Actual and predicted shapes do not match.")

    errors = predicted - actual
    absolute_errors = np.abs(errors)

    mae = np.mean(absolute_errors)
    rmse = np.sqrt(np.mean(errors ** 2))

    actual_total = np.sum(actual)
    predicted_total = np.sum(predicted)

    if actual_total <= 0:
        raise ValueError(
            "Cannot calculate demand-relative metrics: "
            "total actual demand is zero."
        )

    wape = (
        np.sum(absolute_errors) / actual_total
    ) * 100.0

    smape_denominator = np.abs(actual) + np.abs(predicted)

    smape_terms = np.divide(
        2.0 * absolute_errors,
        smape_denominator,
        out=np.zeros_like(absolute_errors),
        where=smape_denominator != 0,
    )

    smape = np.mean(smape_terms) * 100.0

    mean_bias = np.mean(errors)

    bias_percentage = (
        np.sum(errors) / actual_total
    ) * 100.0

    aggregate_demand_error = (
        (predicted_total - actual_total) / actual_total
    ) * 100.0

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "WAPE_percent": float(wape),
        "sMAPE_percent": float(smape),
        "mean_bias": float(mean_bias),
        "bias_percentage": float(bias_percentage),
        "actual_total": float(actual_total),
        "predicted_total": float(predicted_total),
        "aggregate_demand_error_percent": float(
            aggregate_demand_error
        ),
        "negative_prediction_count": int(
            np.sum(predicted < 0)
        ),
        "negative_prediction_fraction_percent": float(
            np.mean(predicted < 0) * 100.0
        ),
    }


def evaluate_holdout():

    ensure_directories()

    start_time = time.time()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\n" + "=" * 65)
    print("INDEPENDENT ST-GNN INTERNAL HOLDOUT EVALUATION")
    print("=" * 65)

    print("Device:", device)
    print("Holdout period:", f"d{HOLDOUT_START_DAY}-d{HOLDOUT_END_DAY}")
    print("Holdout windows:", len(HOLDOUT_STARTS))

    # --------------------------------------------------------
    # 1. Load holdout actuals
    # --------------------------------------------------------

    series_ids, actual_data = load_holdout_data()

    # --------------------------------------------------------
    # 2. Load and validate graph
    # --------------------------------------------------------

    print("\nLoading historical graph...")

    graph, edge_index, edge_weight = load_and_validate_graph()

    if graph["num_nodes"] != EXPECTED_SERIES:
        raise ValueError("Unexpected graph node count.")

    edge_index = edge_index.to(device)
    edge_weight = edge_weight.to(device)

    # --------------------------------------------------------
    # 3. Load best validation-selected model
    # --------------------------------------------------------

    model, checkpoint = load_trained_model(
        device,
        graph,
    )

    # --------------------------------------------------------
    # 4. Generate holdout forecasts
    # --------------------------------------------------------

    all_actuals = []
    all_predictions = []
    window_records = []

    print("\nGenerating holdout forecasts...")

    with torch.inference_mode():

        for window_number, start in enumerate(
            HOLDOUT_STARTS,
            start=1,
        ):

            input_start = start
            input_end = start + INPUT_DAYS

            target_start = input_end
            target_end = target_start + FORECAST_HORIZON

            if target_end > HOLDOUT_END_DAY:
                raise ValueError(
                    "Holdout target exceeds configured boundary."
                )

            x = torch.as_tensor(
                actual_data[:, input_start:input_end],
                dtype=torch.float32,
                device=device,
            )

            y = actual_data[:, target_start:target_end]

            predictions = model(
                x,
                edge_index,
                edge_weight,
            )

            predictions = predictions.cpu().numpy()

            if predictions.shape != (
                EXPECTED_SERIES,
                FORECAST_HORIZON,
            ):
                raise ValueError(
                    f"Unexpected forecast shape: {predictions.shape}"
                )

            if not np.isfinite(predictions).all():
                raise ValueError(
                    f"Non-finite predictions in window {window_number}."
                )

            all_actuals.append(y.copy())
            all_predictions.append(predictions.copy())

            metrics = calculate_metrics(y, predictions)

            record = {
                "window": window_number,
                "input_start_day": input_start + 1,
                "input_end_day": input_end,
                "target_start_day": target_start + 1,
                "target_end_day": target_end,
                **metrics,
            }

            window_records.append(record)

            print(
                f"\nWindow {window_number}/{len(HOLDOUT_STARTS)}"
            )
            print(
                f"Input: d{input_start + 1}-d{input_end}"
            )
            print(
                f"Target: d{target_start + 1}-d{target_end}"
            )
            print(f"MAE: {metrics['MAE']:.6f}")
            print(f"RMSE: {metrics['RMSE']:.6f}")
            print(f"WAPE: {metrics['WAPE_percent']:.4f}%")
            print(f"sMAPE: {metrics['sMAPE_percent']:.4f}%")

    # --------------------------------------------------------
    # 5. Calculate pooled holdout metrics
    # --------------------------------------------------------

    actual_array = np.stack(all_actuals, axis=0)
    prediction_array = np.stack(all_predictions, axis=0)

    pooled_metrics = calculate_metrics(
        actual_array,
        prediction_array,
    )

    # --------------------------------------------------------
    # 6. Save metrics and forecasts
    # --------------------------------------------------------

    metrics_df = pd.DataFrame(window_records)

    metrics_df.to_csv(
        METRICS_PATH,
        index=False,
    )

    np.savez_compressed(
        FORECAST_PATH,
        series_ids=series_ids.astype("U"),
        actual=actual_array,
        predictions=prediction_array,
        window_starts=np.asarray(HOLDOUT_STARTS),
    )

    total_duration = time.time() - start_time

    summary = {
        "experiment": "Canonical ST-GNN internal holdout evaluation",
        "status": "completed",
        "evaluation_type": "independent_internal_holdout",
        "device": str(device),
        "series_count": EXPECTED_SERIES,
        "input_days": INPUT_DAYS,
        "forecast_horizon": FORECAST_HORIZON,
        "holdout_start_day": HOLDOUT_START_DAY,
        "holdout_end_day": HOLDOUT_END_DAY,
        "holdout_window_count": len(HOLDOUT_STARTS),
        "holdout_window_starts": HOLDOUT_STARTS,
        "best_checkpoint_epoch": int(checkpoint["best_epoch"]),
        "best_validation_loss": float(
            checkpoint["best_validation_loss"]
        ),
        "model_parameters": EXPECTED_PARAMETERS,
        "prediction_clipping_applied": False,
        "pooled_metrics": pooled_metrics,
        "evaluation_duration_seconds": total_duration,
        "metrics_path": str(METRICS_PATH),
        "forecast_path": str(FORECAST_PATH),
        "checkpoint_path": str(CHECKPOINT_PATH),
        "training_performed": False,
        "holdout_used_for_model_selection": False,
    }

    with open(
        SUMMARY_PATH,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # 7. Final report
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("POOLED INTERNAL HOLDOUT RESULTS")
    print("=" * 65)

    for metric_name, metric_value in pooled_metrics.items():
        if isinstance(metric_value, float):
            print(f"{metric_name}: {metric_value:.6f}")
        else:
            print(f"{metric_name}: {metric_value}")

    print("\n" + "=" * 65)
    print("HOLDOUT EVALUATION COMPLETED")
    print("=" * 65)

    print("Window metrics:", METRICS_PATH)
    print("Forecast arrays:", FORECAST_PATH)
    print("Evaluation summary:", SUMMARY_PATH)
    print(f"Duration: {total_duration:.2f} seconds")

    print("\nNo training or model selection was performed.")
    print("Raw predictions were evaluated without clipping.")

    return summary
