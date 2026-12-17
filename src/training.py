"""Canonical ST-GNN training with validation-based checkpoint selection."""

import json
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils import clip_grad_norm_

from src.config import (
    DATA_FILES,
    INPUT_DAYS,
    FORECAST_HORIZON,
    TRAIN_END_DAY,
    SEED,
    CHECKPOINT_DIR,
    RESULTS_DIR,
    ensure_directories,
)

from src.stgnn_model import STGNN, load_and_validate_graph


# ------------------------------------------------------------
# Canonical experiment settings
# ------------------------------------------------------------

EPOCHS = 5
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-5
HUBER_DELTA = 1.0
GRADIENT_CLIP = 1.0

EXPECTED_SERIES = 30490
EXPECTED_TRAIN_WINDOWS = 253

VALIDATION_STARTS = [1774, 1781, 1788, 1795]

CHECKPOINT_PATH = CHECKPOINT_DIR / "canonical_stgnn_best.pt"
HISTORY_PATH = RESULTS_DIR / "forecasting" / "stgnn_training_history.csv"
SUMMARY_PATH = RESULTS_DIR / "forecasting" / "stgnn_training_summary.json"


# ------------------------------------------------------------
# Reproducibility
# ------------------------------------------------------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ------------------------------------------------------------
# Load and validate sales data
# ------------------------------------------------------------

def load_training_data():
    """Load daily sales and construct chronological data arrays."""

    print("\nLoading M5 sales data...")

    sales = pd.read_csv(DATA_FILES["sales_validation"])

    day_columns = [
        f"d_{day}" for day in range(1, TRAIN_END_DAY + 1)
    ]

    validation_columns = [
        f"d_{day}" for day in range(1, 1886)
    ]

    missing = set(validation_columns).difference(sales.columns)

    if missing:
        raise ValueError(
            f"Missing required sales columns: {sorted(missing)[:5]}"
        )

    if len(sales) != EXPECTED_SERIES:
        raise ValueError(
            f"Expected {EXPECTED_SERIES} series; found {len(sales)}."
        )

    if sales["id"].astype(str).duplicated().any():
        raise ValueError("Duplicate series IDs found.")

    train_data = sales[day_columns].to_numpy(dtype=np.float32)

    validation_source = sales[validation_columns].to_numpy(
        dtype=np.float32
    )

    if not np.isfinite(train_data).all():
        raise ValueError("Training data contains non-finite values.")

    if not np.isfinite(validation_source).all():
        raise ValueError("Validation source contains non-finite values.")

    if (train_data < 0).any() or (validation_source < 0).any():
        raise ValueError("Sales data contains negative values.")

    print("Training data shape:", train_data.shape)
    print("Validation source shape:", validation_source.shape)

    return train_data, validation_source


# ------------------------------------------------------------
# Chronological window schedules
# ------------------------------------------------------------

def build_window_schedules(train_data, validation_source):
    """Build and verify the canonical chronological windows."""

    train_starts = list(
        range(
            0,
            TRAIN_END_DAY - INPUT_DAYS - FORECAST_HORIZON + 1,
            7,
        )
    )

    if len(train_starts) != EXPECTED_TRAIN_WINDOWS:
        raise AssertionError(
            f"Expected {EXPECTED_TRAIN_WINDOWS} training windows; "
            f"found {len(train_starts)}."
        )

    if train_starts[-1] != 1764:
        raise AssertionError("Unexpected final training window start.")

    for start in train_starts:
        target_start = start + INPUT_DAYS
        target_end = target_start + FORECAST_HORIZON

        if target_end > TRAIN_END_DAY:
            raise AssertionError(
                "Training target crosses training boundary."
            )

    if validation_source.shape[1] != 1885:
        raise AssertionError(
            "Validation source must end at d_1885."
        )

    for start in VALIDATION_STARTS:
        input_end = start + INPUT_DAYS
        target_end = input_end + FORECAST_HORIZON

        if target_end > validation_source.shape[1]:
            raise AssertionError(
                "Validation window exceeds its data boundary."
            )

    print("\nWindow schedule verified")
    print("Training windows:", len(train_starts))
    print("First training start:", train_starts[0])
    print("Last training start:", train_starts[-1])
    print("Validation windows:", len(VALIDATION_STARTS))

    return train_starts


# ------------------------------------------------------------
# Validation
# ------------------------------------------------------------

def evaluate_validation(
    model,
    validation_source,
    validation_starts,
    edge_index,
    edge_weight,
    criterion,
    device,
):
    """Calculate mean Huber loss over the four validation windows."""

    model.eval()
    validation_losses = []

    with torch.no_grad():

        for start in validation_starts:

            input_start = start
            input_end = start + INPUT_DAYS

            target_start = input_end
            target_end = target_start + FORECAST_HORIZON

            x = torch.tensor(
                validation_source[:, input_start:input_end],
                dtype=torch.float32,
                device=device,
            )

            y = torch.tensor(
                validation_source[:, target_start:target_end],
                dtype=torch.float32,
                device=device,
            )

            predictions = model(
                x,
                edge_index,
                edge_weight,
            )

            loss = criterion(predictions, y)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Non-finite validation loss encountered."
                )

            validation_losses.append(loss.item())

    return float(np.mean(validation_losses))


# ------------------------------------------------------------
# Main training function
# ------------------------------------------------------------

def train_model():

    ensure_directories()
    set_seed(SEED)

    start_time = time.time()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\n" + "=" * 60)
    print("CANONICAL ST-GNN TRAINING")
    print("=" * 60)

    print("Device:", device)
    print("Random seed:", SEED)
    print("Epochs:", EPOCHS)

    # --------------------------------------------------------
    # 1. Load sales data
    # --------------------------------------------------------

    train_data, validation_source = load_training_data()

    train_starts = build_window_schedules(
        train_data,
        validation_source,
    )

    # --------------------------------------------------------
    # 2. Load and validate historical graph
    # --------------------------------------------------------

    print("\nLoading historical similarity graph...")

    graph, edge_index, edge_weight = load_and_validate_graph()

    edge_index = edge_index.to(device)
    edge_weight = edge_weight.to(device)

    print("Graph nodes:", graph["num_nodes"])
    print("Graph edges:", edge_index.shape[1])

    # --------------------------------------------------------
    # 3. Initialize model
    # --------------------------------------------------------

    model = STGNN(
        input_days=INPUT_DAYS,
        forecast_horizon=FORECAST_HORIZON,
        hidden_dim=32,
    ).to(device)

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    if parameter_count != 11079:
        raise AssertionError(
            f"Expected 11079 trainable parameters; "
            f"found {parameter_count}."
        )

    print("\nModel parameters:", parameter_count)

    # --------------------------------------------------------
    # 4. Loss and optimizer
    # --------------------------------------------------------

    criterion = nn.HuberLoss(delta=HUBER_DELTA)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # --------------------------------------------------------
    # 5. Training loop
    # --------------------------------------------------------

    history = []

    best_validation_loss = float("inf")
    best_epoch = None
    best_model_state = None

    print("\nStarting training...")

    for epoch in range(1, EPOCHS + 1):

        epoch_start = time.time()

        model.train()

        training_losses = []

        for window_number, start in enumerate(
            train_starts,
            start=1,
        ):

            input_start = start
            input_end = start + INPUT_DAYS

            target_start = input_end
            target_end = target_start + FORECAST_HORIZON

            x = torch.tensor(
                train_data[:, input_start:input_end],
                dtype=torch.float32,
                device=device,
            )

            y = torch.tensor(
                train_data[:, target_start:target_end],
                dtype=torch.float32,
                device=device,
            )

            optimizer.zero_grad(set_to_none=True)

            predictions = model(
                x,
                edge_index,
                edge_weight,
            )

            loss = criterion(predictions, y)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite training loss at epoch {epoch}, "
                    f"window {window_number}."
                )

            loss.backward()

            clip_grad_norm_(
                model.parameters(),
                max_norm=GRADIENT_CLIP,
            )

            optimizer.step()

            training_losses.append(loss.item())

        mean_training_loss = float(
            np.mean(training_losses)
        )

        # ----------------------------------------------------
        # 6. Validation-based model selection
        # ----------------------------------------------------

        mean_validation_loss = evaluate_validation(
            model=model,
            validation_source=validation_source,
            validation_starts=VALIDATION_STARTS,
            edge_index=edge_index,
            edge_weight=edge_weight,
            criterion=criterion,
            device=device,
        )

        epoch_duration = time.time() - epoch_start

        epoch_record = {
            "epoch": epoch,
            "training_loss": mean_training_loss,
            "validation_loss": mean_validation_loss,
            "epoch_duration_seconds": epoch_duration,
        }

        history.append(epoch_record)

        print(
            f"\nEpoch {epoch}/{EPOCHS}"
            f"\nTraining loss:   {mean_training_loss:.6f}"
            f"\nValidation loss: {mean_validation_loss:.6f}"
            f"\nDuration:        {epoch_duration:.2f} seconds"
        )

        # ----------------------------------------------------
        # 7. Save best validation checkpoint
        # ----------------------------------------------------

        if mean_validation_loss < best_validation_loss:

            best_validation_loss = mean_validation_loss
            best_epoch = epoch

            best_model_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

            checkpoint = {
                "model_state_dict": best_model_state,
                "best_epoch": best_epoch,
                "best_validation_loss": best_validation_loss,
                "model_parameters": parameter_count,
                "input_days": INPUT_DAYS,
                "forecast_horizon": FORECAST_HORIZON,
                "graph_nodes": int(graph["num_nodes"]),
                "graph_edges": int(edge_index.shape[1]),
                "graph_top_k": int(graph["top_k"]),
                "training_window_starts": train_starts,
                "validation_window_starts": VALIDATION_STARTS,
                "seed": SEED,
                "epochs_configured": EPOCHS,
                "learning_rate": LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
                "huber_delta": HUBER_DELTA,
                "gradient_clip": GRADIENT_CLIP,
            }

            torch.save(
                checkpoint,
                CHECKPOINT_PATH,
            )

            print("Best validation checkpoint saved.")

    # --------------------------------------------------------
    # 8. Save training history
    # --------------------------------------------------------

    history_df = pd.DataFrame(history)

    history_df.to_csv(
        HISTORY_PATH,
        index=False,
    )

    # --------------------------------------------------------
    # 9. Save training summary
    # --------------------------------------------------------

    total_duration = time.time() - start_time

    summary = {
        "experiment": "Canonical ST-GNN training",
        "status": "completed",
        "device": str(device),
        "seed": SEED,
        "series_count": EXPECTED_SERIES,
        "input_days": INPUT_DAYS,
        "forecast_horizon": FORECAST_HORIZON,
        "training_windows": len(train_starts),
        "validation_windows": len(VALIDATION_STARTS),
        "training_window_first_start": train_starts[0],
        "training_window_last_start": train_starts[-1],
        "validation_window_starts": VALIDATION_STARTS,
        "epochs_configured": EPOCHS,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_validation_loss": best_validation_loss,
        "model_parameters": parameter_count,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "huber_delta": HUBER_DELTA,
        "gradient_clip": GRADIENT_CLIP,
        "total_duration_seconds": total_duration,
        "checkpoint_path": str(CHECKPOINT_PATH),
        "history_path": str(HISTORY_PATH),
        "holdout_evaluated": False,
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

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED")
    print("=" * 60)

    print("Best epoch:", best_epoch)
    print(
        "Best validation loss:",
        f"{best_validation_loss:.6f}",
    )
    print("Checkpoint:", CHECKPOINT_PATH)
    print("Training history:", HISTORY_PATH)
    print("Training summary:", SUMMARY_PATH)
    print(
        "Total duration:",
        f"{total_duration:.2f} seconds",
    )
    print("\nInternal holdout has NOT been evaluated.")
