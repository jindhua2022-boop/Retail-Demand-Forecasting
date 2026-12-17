"""Validation-derived uncertainty scoring and holdout risk-group assessment.

Uncertainty scores and risk thresholds are derived exclusively from
validation residuals. Frozen validation risk labels are then assessed
against the independent internal holdout forecasts.
"""

import json
import time

import numpy as np
import pandas as pd
import torch

from src.config import (
    DATA_FILES,
    INPUT_DAYS,
    FORECAST_HORIZON,
    CHECKPOINT_DIR,
    RESULTS_DIR,
    ensure_directories,
)

from src.stgnn_model import STGNN, load_and_validate_graph


# ------------------------------------------------------------
# Canonical experiment settings
# ------------------------------------------------------------

EXPECTED_SERIES = 30490
EXPECTED_PARAMETERS = 11079

VALIDATION_END_DAY = 1885
VALIDATION_STARTS = [1774, 1781, 1788, 1795]
HOLDOUT_STARTS = [1802, 1809, 1816, 1823]

MEAN_RESIDUAL_WEIGHT = 0.7
STD_RESIDUAL_WEIGHT = 0.3

CHECKPOINT_PATH = CHECKPOINT_DIR / "canonical_stgnn_best.pt"

HOLDOUT_FORECAST_PATH = (
    RESULTS_DIR / "forecasting" / "stgnn_holdout_forecasts.npz"
)

VALIDATION_FORECAST_PATH = (
    RESULTS_DIR / "uncertainty" / "stgnn_validation_forecasts.npz"
)

RISK_PATH = (
    RESULTS_DIR / "uncertainty" / "stgnn_uncertainty_risk.csv"
)

GROUP_METRICS_PATH = (
    RESULTS_DIR / "uncertainty" / "stgnn_holdout_risk_metrics.csv"
)

SUMMARY_PATH = (
    RESULTS_DIR / "uncertainty" / "stgnn_uncertainty_summary.json"
)


# ------------------------------------------------------------
# Load validation data
# ------------------------------------------------------------

def load_validation_data():
    """Load sales through d_1885 for validation forecasting."""

    print("\nLoading validation data...")

    day_columns = [
        f"d_{day}"
        for day in range(1, VALIDATION_END_DAY + 1)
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

    series_ids = sales["id"].astype(str).to_numpy()

    if pd.Series(series_ids).duplicated().any():
        raise ValueError("Duplicate series IDs found.")

    actual = sales[day_columns].to_numpy(dtype=np.float32)

    if actual.shape != (EXPECTED_SERIES, VALIDATION_END_DAY):
        raise ValueError(
            f"Unexpected validation data shape: {actual.shape}"
        )

    if not np.isfinite(actual).all():
        raise ValueError("Validation data contains non-finite values.")

    if (actual < 0).any():
        raise ValueError("Validation data contains negative sales.")

    print("Validation data shape:", actual.shape)
    print("Validation period: d1-d1885")

    return series_ids, actual


# ------------------------------------------------------------
# Load selected checkpoint
# ------------------------------------------------------------

def load_selected_model(device, graph):
    """Load the best checkpoint selected using validation loss."""

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Training checkpoint not found: {CHECKPOINT_PATH}"
        )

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
            f"Checkpoint missing required keys: {missing}"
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

    print("\nSelected checkpoint loaded.")
    print("Best epoch:", checkpoint["best_epoch"])
    print(
        "Best validation loss:",
        checkpoint["best_validation_loss"],
    )
    print("Model parameters:", parameter_count)

    return model, checkpoint


# ------------------------------------------------------------
# Generate validation forecasts
# ------------------------------------------------------------

def generate_validation_forecasts(
    model,
    validation_data,
    edge_index,
    edge_weight,
    device,
):
    """Generate forecasts for all four canonical validation windows."""

    actual_windows = []
    prediction_windows = []

    print("\nGenerating validation forecasts...")

    with torch.inference_mode():

        for window_number, start in enumerate(
            VALIDATION_STARTS,
            start=1,
        ):

            input_start = start
            input_end = start + INPUT_DAYS

            target_start = input_end
            target_end = target_start + FORECAST_HORIZON

            if target_end > VALIDATION_END_DAY:
                raise ValueError(
                    "Validation target exceeds d_1885."
                )

            x = torch.as_tensor(
                validation_data[:, input_start:input_end],
                dtype=torch.float32,
                device=device,
            )

            actual = validation_data[:, target_start:target_end]

            predictions = model(
                x,
                edge_index,
                edge_weight,
            ).cpu().numpy()

            expected_shape = (
                EXPECTED_SERIES,
                FORECAST_HORIZON,
            )

            if predictions.shape != expected_shape:
                raise ValueError(
                    f"Unexpected validation forecast shape: "
                    f"{predictions.shape}"
                )

            if not np.isfinite(predictions).all():
                raise ValueError(
                    f"Non-finite predictions in validation "
                    f"window {window_number}."
                )

            actual_windows.append(actual.copy())
            prediction_windows.append(predictions.copy())

            print(
                f"Validation window {window_number}/"
                f"{len(VALIDATION_STARTS)}: "
                f"d{target_start + 1}-d{target_end}"
            )

    actual_array = np.stack(actual_windows, axis=0)
    prediction_array = np.stack(prediction_windows, axis=0)

    expected_full_shape = (
        len(VALIDATION_STARTS),
        EXPECTED_SERIES,
        FORECAST_HORIZON,
    )

    if actual_array.shape != expected_full_shape:
        raise ValueError("Unexpected validation actual array shape.")

    if prediction_array.shape != expected_full_shape:
        raise ValueError("Unexpected validation prediction array shape.")

    return actual_array, prediction_array


# ------------------------------------------------------------
# Load and validate saved holdout forecasts
# ------------------------------------------------------------

def load_holdout_forecasts(validation_series_ids):
    """Load holdout forecasts without using them for calibration."""

    if not HOLDOUT_FORECAST_PATH.exists():
        raise FileNotFoundError(
            "Holdout forecasts not found. Run "
            "'python main.py --stage evaluate' first."
        )

    print("\nLoading previously generated holdout forecasts...")

    with np.load(
        HOLDOUT_FORECAST_PATH,
        allow_pickle=False,
    ) as archive:

        required_keys = {
            "series_ids",
            "actual",
            "predictions",
            "window_starts",
        }

        missing = required_keys.difference(archive.files)

        if missing:
            raise ValueError(
                f"Holdout archive missing keys: {missing}"
            )

        holdout_ids = archive["series_ids"].astype(str)
        actual = archive["actual"].astype(np.float32)
        predictions = archive["predictions"].astype(np.float32)
        starts = archive["window_starts"].astype(int)

    expected_shape = (
        len(HOLDOUT_STARTS),
        EXPECTED_SERIES,
        FORECAST_HORIZON,
    )

    if actual.shape != expected_shape:
        raise ValueError(
            f"Unexpected holdout actual shape: {actual.shape}"
        )

    if predictions.shape != expected_shape:
        raise ValueError(
            f"Unexpected holdout prediction shape: "
            f"{predictions.shape}"
        )

    if not np.array_equal(holdout_ids, validation_series_ids):
        raise ValueError(
            "Validation and holdout series ordering does not match."
        )

    if not np.array_equal(starts, np.asarray(HOLDOUT_STARTS)):
        raise ValueError("Unexpected holdout window schedule.")

    if not np.isfinite(actual).all():
        raise ValueError("Holdout actuals contain non-finite values.")

    if not np.isfinite(predictions).all():
        raise ValueError(
            "Holdout predictions contain non-finite values."
        )

    if (actual < 0).any():
        raise ValueError("Holdout actuals contain negative sales.")

    print("Holdout forecasts loaded:", predictions.shape)

    return actual, predictions


# ------------------------------------------------------------
# Calculate validation-derived uncertainty
# ------------------------------------------------------------

def calculate_uncertainty_scores(actual, predictions):
    """Calculate one residual-based uncertainty score per series."""

    absolute_residuals = np.abs(
        predictions.astype(np.float64)
        - actual.astype(np.float64)
    )

    # Array shape: windows x series x forecast days.
    # Reduce over windows and forecast days, retaining each series.
    mean_absolute_residual = np.mean(
        absolute_residuals,
        axis=(0, 2),
    )

    std_absolute_residual = np.std(
        absolute_residuals,
        axis=(0, 2),
        ddof=0,
    )

    uncertainty_score = (
        MEAN_RESIDUAL_WEIGHT * mean_absolute_residual
        + STD_RESIDUAL_WEIGHT * std_absolute_residual
    )

    if not np.isfinite(uncertainty_score).all():
        raise ValueError("Uncertainty scores contain non-finite values.")

    return (
        mean_absolute_residual,
        std_absolute_residual,
        uncertainty_score,
    )


# ------------------------------------------------------------
# Assign risk labels using frozen validation thresholds
# ------------------------------------------------------------

def assign_risk_groups(validation_scores):
    """Fit percentile thresholds on validation scores only."""

    q33 = float(np.quantile(validation_scores, 0.33))
    q66 = float(np.quantile(validation_scores, 0.66))

    labels = np.where(
        validation_scores <= q33,
        "low",
        np.where(
            validation_scores <= q66,
            "medium",
            "high",
        ),
    )

    thresholds = {
        "validation_q33": q33,
        "validation_q66": q66,
        "threshold_method": "numpy_quantile_linear",
        "low_definition": "score <= validation_q33",
        "medium_definition": (
            "validation_q33 < score <= validation_q66"
        ),
        "high_definition": "score > validation_q66",
    }

    return labels, thresholds


# ------------------------------------------------------------
# Holdout metrics by validation-assigned risk group
# ------------------------------------------------------------

def calculate_group_metrics(actual, predictions):
    """Calculate pooled metrics for a selected group of series."""

    actual = np.asarray(actual, dtype=np.float64).reshape(-1)
    predictions = np.asarray(
        predictions,
        dtype=np.float64,
    ).reshape(-1)

    errors = predictions - actual
    absolute_errors = np.abs(errors)

    actual_total = float(np.sum(actual))
    predicted_total = float(np.sum(predictions))

    if actual_total <= 0:
        wape = None
        bias_percentage = None
    else:
        wape = float(
            np.sum(absolute_errors) / actual_total * 100.0
        )
        bias_percentage = float(
            np.sum(errors) / actual_total * 100.0
        )

    denominator = np.abs(actual) + np.abs(predictions)

    smape_terms = np.divide(
        2.0 * absolute_errors,
        denominator,
        out=np.zeros_like(absolute_errors),
        where=denominator != 0,
    )

    return {
        "series_count": int(
            actual.size // (
                len(HOLDOUT_STARTS) * FORECAST_HORIZON
            )
        ),
        "MAE": float(np.mean(absolute_errors)),
        "RMSE": float(np.sqrt(np.mean(errors ** 2))),
        "WAPE_percent": wape,
        "sMAPE_percent": float(np.mean(smape_terms) * 100.0),
        "mean_bias": float(np.mean(errors)),
        "bias_percentage": bias_percentage,
        "actual_total": actual_total,
        "predicted_total": predicted_total,
        "negative_prediction_count": int(
            np.sum(predictions < 0)
        ),
    }


# ------------------------------------------------------------
# Main uncertainty estimation stage
# ------------------------------------------------------------

def estimate_uncertainty():

    ensure_directories()

    start_time = time.time()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\n" + "=" * 65)
    print("VALIDATION-DERIVED UNCERTAINTY ESTIMATION")
    print("=" * 65)

    print("Device:", device)

    # --------------------------------------------------------
    # 1. Load validation actuals
    # --------------------------------------------------------

    series_ids, validation_data = load_validation_data()

    # --------------------------------------------------------
    # 2. Load historical graph
    # --------------------------------------------------------

    print("\nLoading historical graph...")

    graph, edge_index, edge_weight = load_and_validate_graph()

    if graph["num_nodes"] != EXPECTED_SERIES:
        raise ValueError("Unexpected graph node count.")

    edge_index = edge_index.to(device)
    edge_weight = edge_weight.to(device)

    # --------------------------------------------------------
    # 3. Load validation-selected checkpoint
    # --------------------------------------------------------

    model, checkpoint = load_selected_model(
        device,
        graph,
    )

    # --------------------------------------------------------
    # 4. Generate validation forecasts
    # --------------------------------------------------------

    validation_actual, validation_predictions = (
        generate_validation_forecasts(
            model=model,
            validation_data=validation_data,
            edge_index=edge_index,
            edge_weight=edge_weight,
            device=device,
        )
    )

    # Save validation forecasts for reproducibility.
    np.savez_compressed(
        VALIDATION_FORECAST_PATH,
        series_ids=series_ids,
        actual=validation_actual,
        predictions=validation_predictions,
        window_starts=np.asarray(VALIDATION_STARTS),
    )

    # --------------------------------------------------------
    # 5. Calculate validation uncertainty scores
    # --------------------------------------------------------

    (
        mean_absolute_residual,
        std_absolute_residual,
        uncertainty_scores,
    ) = calculate_uncertainty_scores(
        validation_actual,
        validation_predictions,
    )

    # --------------------------------------------------------
    # 6. Fit risk thresholds on validation only
    # --------------------------------------------------------

    risk_labels, thresholds = assign_risk_groups(
        uncertainty_scores
    )

    risk_counts = {
        group: int(np.sum(risk_labels == group))
        for group in ["low", "medium", "high"]
    }

    # --------------------------------------------------------
    # 7. Load independent holdout forecasts
    # --------------------------------------------------------

    holdout_actual, holdout_predictions = (
        load_holdout_forecasts(series_ids)
    )

    # --------------------------------------------------------
    # 8. Calculate holdout errors by series
    # --------------------------------------------------------

    holdout_errors = (
        holdout_predictions.astype(np.float64)
        - holdout_actual.astype(np.float64)
    )

    holdout_absolute_errors = np.abs(holdout_errors)

    per_series_holdout_mae = np.mean(
        holdout_absolute_errors,
        axis=(0, 2),
    )

    per_series_holdout_rmse = np.sqrt(
        np.mean(holdout_errors ** 2, axis=(0, 2))
    )

    # --------------------------------------------------------
    # 9. Assess frozen validation risk groups on holdout
    # --------------------------------------------------------

    group_records = []

    print("\nHoldout performance by validation-assigned risk group")

    for group in ["low", "medium", "high"]:

        mask = risk_labels == group
        series_count = int(np.sum(mask))

        if series_count == 0:
            print(
                f"{group.upper()}: no series assigned "
                "to this group."
            )
            continue

        group_actual = holdout_actual[:, mask, :]
        group_predictions = holdout_predictions[:, mask, :]

        metrics = calculate_group_metrics(
            group_actual,
            group_predictions,
        )

        record = {
            "risk_group": group,
            **metrics,
            "mean_validation_uncertainty": float(
                np.mean(uncertainty_scores[mask])
            ),
            "mean_holdout_series_MAE": float(
                np.mean(per_series_holdout_mae[mask])
            ),
            "median_holdout_series_MAE": float(
                np.median(per_series_holdout_mae[mask])
            ),
            "mean_holdout_series_RMSE": float(
                np.mean(per_series_holdout_rmse[mask])
            ),
        }

        group_records.append(record)

        print(
            f"\n{group.upper()} risk "
            f"({series_count} series)"
        )
        print(f"Holdout MAE: {metrics['MAE']:.6f}")
        print(f"Holdout RMSE: {metrics['RMSE']:.6f}")
        print(f"Holdout WAPE: {metrics['WAPE_percent']}")

    # --------------------------------------------------------
    # 10. Save series-level risk assignments
    # --------------------------------------------------------

    risk_df = pd.DataFrame({
        "series_id": series_ids,
        "validation_mean_absolute_residual": (
            mean_absolute_residual
        ),
        "validation_std_absolute_residual": (
            std_absolute_residual
        ),
        "validation_uncertainty_score": uncertainty_scores,
        "validation_risk_group": risk_labels,
        "holdout_MAE": per_series_holdout_mae,
        "holdout_RMSE": per_series_holdout_rmse,
    })

    risk_df.to_csv(
        RISK_PATH,
        index=False,
    )

    # --------------------------------------------------------
    # 11. Save group-level holdout metrics
    # --------------------------------------------------------

    group_df = pd.DataFrame(group_records)

    group_df.to_csv(
        GROUP_METRICS_PATH,
        index=False,
    )

    # --------------------------------------------------------
    # 12. Save experiment summary
    # --------------------------------------------------------

    total_duration = time.time() - start_time

    summary = {
        "experiment": (
            "Validation-derived ST-GNN uncertainty "
            "and internal holdout risk assessment"
        ),
        "status": "completed",
        "device": str(device),
        "series_count": EXPECTED_SERIES,
        "input_days": INPUT_DAYS,
        "forecast_horizon": FORECAST_HORIZON,
        "validation_period": "d1858-d1885",
        "validation_window_starts": VALIDATION_STARTS,
        "validation_window_count": len(VALIDATION_STARTS),
        "validation_residual_observations_per_series": (
            len(VALIDATION_STARTS) * FORECAST_HORIZON
        ),
        "holdout_period": "d1886-d1913",
        "holdout_window_starts": HOLDOUT_STARTS,
        "holdout_window_count": len(HOLDOUT_STARTS),
        "best_checkpoint_epoch": int(checkpoint["best_epoch"]),
        "best_validation_loss": float(
            checkpoint["best_validation_loss"]
        ),
        "model_parameters": EXPECTED_PARAMETERS,
        "uncertainty_formula": (
            "0.7 * mean_absolute_validation_residual "
            "+ 0.3 * population_std_absolute_validation_residual"
        ),
        "mean_residual_weight": MEAN_RESIDUAL_WEIGHT,
        "std_residual_weight": STD_RESIDUAL_WEIGHT,
        "standard_deviation_ddof": 0,
        "thresholds": thresholds,
        "risk_group_counts": risk_counts,
        "validation_uncertainty_statistics": {
            "mean": float(np.mean(uncertainty_scores)),
            "std": float(np.std(uncertainty_scores, ddof=0)),
            "minimum": float(np.min(uncertainty_scores)),
            "median": float(np.median(uncertainty_scores)),
            "maximum": float(np.max(uncertainty_scores)),
        },
        "holdout_used_for_threshold_selection": False,
        "holdout_used_for_uncertainty_score_calculation": False,
        "holdout_used_for_risk_group_assignment": False,
        "validation_used_for_checkpoint_selection": True,
        "calibration_limitation": (
            "The validation windows were also used for checkpoint "
            "selection. Risk scores are validation-derived indicators "
            "and should not be interpreted as independently calibrated "
            "probabilities or prediction intervals."
        ),
        "prediction_clipping_applied": False,
        "validation_forecast_path": str(
            VALIDATION_FORECAST_PATH
        ),
        "risk_assignment_path": str(RISK_PATH),
        "group_metrics_path": str(GROUP_METRICS_PATH),
        "evaluation_duration_seconds": total_duration,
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
    # 13. Final report
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("UNCERTAINTY ESTIMATION COMPLETED")
    print("=" * 65)

    print("\nValidation-derived thresholds:")
    print(f"33rd percentile: {thresholds['validation_q33']:.6f}")
    print(f"66th percentile: {thresholds['validation_q66']:.6f}")

    print("\nRisk group counts:")
    for group, count in risk_counts.items():
        print(f"{group.capitalize()}: {count}")

    print("\nSaved artifacts:")
    print("Validation forecasts:", VALIDATION_FORECAST_PATH)
    print("Series risk assignments:", RISK_PATH)
    print("Holdout group metrics:", GROUP_METRICS_PATH)
    print("Summary:", SUMMARY_PATH)

    print(f"\nDuration: {total_duration:.2f} seconds")

    print(
        "\nHoldout forecasts were used only to assess "
        "the frozen validation-derived risk groups."
    )

    return summary
