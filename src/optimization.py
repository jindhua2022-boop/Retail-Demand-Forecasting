
"""
Self-contained NSGA-II inventory policy optimization.

Dependencies: NumPy and Pandas (already installed).
No pymoo, CUDA, or additional optimization package is required.

Optimization uses validation data only. The selected policy is evaluated
on the untouched internal holdout after the search is complete.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR, RESULTS_DIR, SEED


# ---------------------------------------------------------------------
# Paths and experiment configuration
# ---------------------------------------------------------------------

SALES_FILE = Path(DATA_DIR) / "sales_train_validation.csv"

FORECAST_DIR = Path(RESULTS_DIR) / "forecasting"
UNCERTAINTY_DIR = Path(RESULTS_DIR) / "uncertainty"
OUTPUT_DIR = Path(RESULTS_DIR) / "optimization"

VALIDATION_FORECAST_FILE = (
    UNCERTAINTY_DIR / "stgnn_validation_forecasts.npz"
)

HOLDOUT_FORECAST_FILE = (
    FORECAST_DIR / "stgnn_holdout_forecasts.npz"
)
VALIDATION_WINDOW_STARTS = [1774, 1781, 1788, 1795]
HOLDOUT_WINDOW_STARTS = [1802, 1809, 1816, 1823]

SERIES_COUNT = 30490
WINDOW_COUNT = 4
WINDOW_DAYS = 7
SIMULATION_DAYS = 28

VALIDATION_HISTORY_START = 1830
VALIDATION_HISTORY_END = 1857
HOLDOUT_HISTORY_START = 1858
HOLDOUT_HISTORY_END = 1885

LEAD_TIME_DAYS = 7
REVIEW_PERIOD_DAYS = 7
INITIAL_INVENTORY_DAYS = 7
PROTECTION_PERIOD_DAYS = 14

HOLDING_COST_PER_UNIT_DAY = 1.0
SHORTAGE_COST_PER_UNIT = 5.0

# Search configuration.
POPULATION_SIZE = 24
GENERATIONS = 15
RANDOM_SEED = int(SEED)

FORECAST_WEIGHT_MIN = 0.0
FORECAST_WEIGHT_MAX = 1.0
LEAD_TIME_ERROR_MULTIPLIER_MIN = 0.0
LEAD_TIME_ERROR_MULTIPLIER_MAX = 3.0

CROSSOVER_PROBABILITY = 0.9
CROSSOVER_ETA = 15.0
MUTATION_ETA = 20.0

POLICY_BASELINE = "Baseline periodic order-up-to"
POLICY_REORDER = "Reorder-point"
POLICY_STGNN = "ST-GNN forecast-driven"
POLICY_OPTIMIZED = "NSGA-II optimized"


# ---------------------------------------------------------------------
# Data loading and validation
# ---------------------------------------------------------------------

def _ensure_output_directory():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _load_npz(path):
    """
    Load forecast artifacts and normalize series IDs to Unicode strings.

    The validation artifact contains object-type series IDs, so pickle
    loading is enabled only for these trusted, locally generated files.
    """
    if not path.exists():
        raise FileNotFoundError(f"Forecast file not found: {path}")

    with np.load(path, allow_pickle=True) as data:
        result = {key: data[key] for key in data.files}

    if "series_ids" not in result:
        raise KeyError(f"'series_ids' missing from forecast file: {path}")

    result["series_ids"] = result["series_ids"].astype(str)

    return result

def _concatenate_weekly_windows(array: np.ndarray) -> np.ndarray:
    expected = (WINDOW_COUNT, SERIES_COUNT, WINDOW_DAYS)

    if array.shape != expected:
        raise ValueError(
            f"Expected array shape {expected}; received {array.shape}."
        )

    return np.concatenate(
        [array[i] for i in range(WINDOW_COUNT)],
        axis=1,
    ).astype(np.float64)


def _read_sales_history(
    series_ids: np.ndarray,
    first_day: int,
    last_day: int,
) -> np.ndarray:
    columns = [
        f"d_{day}" for day in range(first_day, last_day + 1)
    ]

    if not SALES_FILE.exists():
        raise FileNotFoundError(f"Sales file not found: {SALES_FILE}")

    frame = pd.read_csv(
        SALES_FILE,
        usecols=["id"] + columns,
    )

    if frame["id"].duplicated().any():
        raise ValueError("Duplicate series IDs in M5 sales file.")

    actual_ids = frame["id"].astype(str).to_numpy()

    if not np.array_equal(actual_ids, series_ids.astype(str)):
        raise ValueError(
            "Sales CSV series order does not match forecast series order."
        )

    values = frame[columns].to_numpy(dtype=np.float64)

    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid values in M5 sales history.")

    return values



def _load_experiment_data() -> dict:
    validation = _load_npz(VALIDATION_FORECAST_FILE)
    holdout = _load_npz(HOLDOUT_FORECAST_FILE)

    required = {
        "series_ids",
        "actual",
        "predictions",
        "window_starts",
    }

    for label, content in [
        ("validation", validation),
        ("holdout", holdout),
    ]:
        missing = required.difference(content)
        if missing:
            raise ValueError(
                f"{label} forecast file missing keys: {sorted(missing)}"
            )

    series_ids = validation["series_ids"].astype(str)

    if pd.Index(series_ids).has_duplicates:
        raise ValueError("Duplicate series IDs in validation forecasts.")

    if len(series_ids) != SERIES_COUNT:
        raise ValueError(
            f"Expected {SERIES_COUNT} series, found {len(series_ids)}."
        )

    if not np.array_equal(
        series_ids,
        holdout["series_ids"].astype(str),
    ):
        raise ValueError("Validation and holdout series order differs.")

    if not np.array_equal(
        validation["window_starts"],
        np.asarray(VALIDATION_WINDOW_STARTS),
    ):
        raise ValueError("Unexpected validation window starts.")

    if not np.array_equal(
        holdout["window_starts"],
        np.asarray(HOLDOUT_WINDOW_STARTS),
    ):
        raise ValueError("Unexpected holdout window starts.")

    validation_actual = _concatenate_weekly_windows(
        validation["actual"]
    )
    validation_predictions = _concatenate_weekly_windows(
        validation["predictions"]
    )
    holdout_actual = _concatenate_weekly_windows(
        holdout["actual"]
    )
    holdout_predictions = _concatenate_weekly_windows(
        holdout["predictions"]
    )

    for label, values in [
        ("validation predictions", validation_predictions),
        ("holdout predictions", holdout_predictions),
    ]:
        if not np.isfinite(values).all():
            raise ValueError(f"{label} contain non-finite values.")

    # Verify saved actuals against the original M5 data.
    validation_source_actual = _read_sales_history(
        series_ids, 1858, 1885
    )
    holdout_source_actual = _read_sales_history(
        series_ids, 1886, 1913
    )

    if not np.allclose(
        validation_actual, validation_source_actual, atol=1e-6
    ):
        raise ValueError("Validation actuals do not match M5 sales.")

    if not np.allclose(
        holdout_actual, holdout_source_actual, atol=1e-6
    ):
        raise ValueError("Holdout actuals do not match M5 sales.")

    validation_history = _read_sales_history(
        series_ids,
        VALIDATION_HISTORY_START,
        VALIDATION_HISTORY_END,
    )
    holdout_history = _read_sales_history(
        series_ids,
        HOLDOUT_HISTORY_START,
        HOLDOUT_HISTORY_END,
    )

    return {
        "series_ids": series_ids,
        "validation_history": validation_history,
        "validation_actual": validation_actual,
        "validation_predictions": validation_predictions,
        "validation_actual_windows": validation["actual"].astype(np.float64),
        "validation_prediction_windows": validation["predictions"].astype(np.float64),
        "holdout_history": holdout_history,
        "holdout_actual": holdout_actual,
        "holdout_predictions": holdout_predictions,
    }


def _derive_lead_time_error_components(
    validation_actual_windows: np.ndarray,
    validation_prediction_windows: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Derive per-series seven-day forecast-error components from validation.

    Each non-overlapping validation window is one lead-time block. Forecasts
    are clipped at zero to match their use in inventory decisions. The signed
    weekly error is actual seven-day demand minus clipped forecast demand.
    The returned mean and sample standard deviation are both in units per
    seven-day lead-time block.

    Only validation targets are used. Holdout errors are never used to build
    this buffer. With four validation windows, the sample standard deviation
    is based on four weekly observations per series (ddof=1).
    """
    actual = np.asarray(validation_actual_windows, dtype=np.float64)
    prediction = np.asarray(validation_prediction_windows, dtype=np.float64)

    expected = (WINDOW_COUNT, SERIES_COUNT, WINDOW_DAYS)
    if actual.shape != expected or prediction.shape != expected:
        raise ValueError(
            f"Expected validation window arrays with shape {expected}; "
            f"received actual={actual.shape}, predictions={prediction.shape}."
        )
    if not np.isfinite(actual).all() or (actual < 0).any():
        raise ValueError("Validation actuals contain invalid demand values.")
    if not np.isfinite(prediction).all():
        raise ValueError("Validation predictions contain non-finite values.")

    decision_forecasts = np.maximum(prediction, 0.0)
    weekly_signed_errors = (actual - decision_forecasts).sum(axis=2)
    mean_error = weekly_signed_errors.mean(axis=0)
    std_error = weekly_signed_errors.std(axis=0, ddof=1)

    if not np.isfinite(mean_error).all() or not np.isfinite(std_error).all():
        raise ValueError("Lead-time error calibration produced non-finite values.")
    if (std_error < 0).any():
        raise ValueError("Lead-time error standard deviation is negative.")

    return mean_error, std_error, weekly_signed_errors


# ---------------------------------------------------------------------
# Inventory policy simulator
# ---------------------------------------------------------------------

def _simulate_inventory_policy(
    historical_average: np.ndarray,
    actual_demand: np.ndarray,
    forecast_demand: np.ndarray,
    initial_inventory: np.ndarray,
    lead_time_error_mean: np.ndarray,
    lead_time_error_std: np.ndarray,
    policy_name: str,
    forecast_weight: float = 1.0,
    lead_time_error_multiplier: float = 0.0,
) -> dict:
    historical_average = np.asarray(
        historical_average, dtype=np.float64
    )
    actual_demand = np.asarray(actual_demand, dtype=np.float64)
    forecast_demand = np.asarray(
        forecast_demand, dtype=np.float64
    )
    if not np.isfinite(forecast_demand).all():
        raise ValueError("Forecast demand contains non-finite values.")
    # Negative forecasts are retained in the saved forecasting metrics but
    # clipped to zero for non-negative inventory ordering decisions.
    forecast_demand = np.maximum(forecast_demand, 0.0)
    initial_inventory = np.asarray(
        initial_inventory, dtype=np.float64
    )
    lead_time_error_mean = np.asarray(
        lead_time_error_mean, dtype=np.float64
    )
    lead_time_error_std = np.asarray(
        lead_time_error_std, dtype=np.float64
    )

    series_count, horizon = actual_demand.shape

    if horizon != SIMULATION_DAYS:
        raise ValueError("Inventory horizon must be 28 days.")

    expected_vector_shape = (series_count,)

    for label, array in [
        ("historical average", historical_average),
        ("initial inventory", initial_inventory),
        ("lead-time error mean", lead_time_error_mean),
        ("lead-time error standard deviation", lead_time_error_std),
    ]:
        if array.shape != expected_vector_shape:
            raise ValueError(f"Invalid {label} shape.")

    if forecast_demand.shape != actual_demand.shape:
        raise ValueError("Forecast and actual demand shapes differ.")
    if not np.isfinite(historical_average).all() or (historical_average < 0).any():
        raise ValueError("Historical average demand is invalid.")
    if not np.isfinite(initial_inventory).all() or (initial_inventory < 0).any():
        raise ValueError("Initial inventory is invalid.")
    if not np.isfinite(lead_time_error_mean).all():
        raise ValueError("Lead-time error means contain non-finite values.")
    if (
        (lead_time_error_std < 0).any()
        or not np.isfinite(lead_time_error_std).all()
    ):
        raise ValueError("Lead-time error standard deviations are invalid.")

    if (
        not np.isfinite(actual_demand).all()
        or (actual_demand < 0).any()
    ):
        raise ValueError("Actual demand contains invalid values.")

    if not (FORECAST_WEIGHT_MIN <= forecast_weight <= FORECAST_WEIGHT_MAX):
        raise ValueError("Forecast weight is outside its declared bounds.")
    if not (LEAD_TIME_ERROR_MULTIPLIER_MIN <= lead_time_error_multiplier <= LEAD_TIME_ERROR_MULTIPLIER_MAX):
        raise ValueError("Lead-time error multiplier is outside its declared bounds.")

    # Include the lead-time tail for outstanding orders.
    arrivals = np.zeros(
        (horizon + LEAD_TIME_DAYS + 1, series_count),
        dtype=np.float64,
    )

    on_hand = initial_inventory.copy()

    total_demand = 0.0
    total_fulfilled = 0.0
    total_unmet = 0.0
    total_ordered = 0.0
    total_received = 0.0
    total_holding_cost = 0.0
    total_shortage_cost = 0.0
    ending_inventory_sum = 0.0

    for day in range(horizon):
        received_today = arrivals[day].copy()
        on_hand += received_today
        total_received += float(received_today.sum())
        arrivals[day] = 0.0

        # Reset each day; orders are only placed on review days.
        order_quantity = np.zeros(series_count, dtype=np.float64)

        if day % REVIEW_PERIOD_DAYS == 0:
            pending_orders = arrivals[day + 1:].sum(axis=0)
            inventory_position = on_hand + pending_orders

            historical_week = historical_average * 7.0
            protection_target = (
                historical_average * PROTECTION_PERIOD_DAYS
            )

            if policy_name == POLICY_BASELINE:
                target_stock = protection_target
                order_quantity = np.maximum(
                    target_stock - inventory_position,
                    0.0,
                )

            elif policy_name == POLICY_REORDER:
                reorder_point = historical_average * 7.0
                reorder_mask = inventory_position <= reorder_point

                order_quantity = np.where(
                    reorder_mask,
                    np.maximum(
                        protection_target - inventory_position,
                        0.0,
                    ),
                    0.0,
                )

            elif policy_name == POLICY_STGNN:
                forecast_week = forecast_demand[
                    :, day:day + 7
                ].sum(axis=1)

                target_stock = forecast_week + historical_week

                order_quantity = np.maximum(
                    target_stock - inventory_position,
                    0.0,
                )

            elif policy_name == POLICY_OPTIMIZED:
                forecast_week = forecast_demand[
                    :, day:day + 7
                ].sum(axis=1)

                blended_week = (
                    forecast_weight * forecast_week
                    + (1.0 - forecast_weight) * historical_week
                )

                # A seven-day lead-time buffer in demand units:
                # positive mean underforecast + k * sample std of weekly errors.
                safety_stock = (
                    np.maximum(lead_time_error_mean, 0.0)
                    + lead_time_error_multiplier * lead_time_error_std
                )

                target_stock = (
                    blended_week + historical_week + safety_stock
                )

                order_quantity = np.maximum(
                    target_stock - inventory_position,
                    0.0,
                )

            else:
                raise ValueError(f"Unknown policy: {policy_name}")

            # Schedule every order, even if it arrives after day 28.
            arrivals[day + LEAD_TIME_DAYS] += order_quantity
            total_ordered += float(order_quantity.sum())

        demand_today = actual_demand[:, day]
        fulfilled_today = np.minimum(on_hand, demand_today)
        unmet_today = np.maximum(
            demand_today - fulfilled_today,
            0.0,
        )

        on_hand -= fulfilled_today

        total_demand += float(demand_today.sum())
        total_fulfilled += float(fulfilled_today.sum())
        total_unmet += float(unmet_today.sum())

        total_holding_cost += float(
            (on_hand * HOLDING_COST_PER_UNIT_DAY).sum()
        )
        total_shortage_cost += float(
            (unmet_today * SHORTAGE_COST_PER_UNIT).sum()
        )

        ending_inventory_sum += float(on_hand.sum())

    outstanding = float(arrivals[horizon:].sum())
    ending_on_hand = float(on_hand.sum())
    ending_position = ending_on_hand + outstanding

    total_cost = total_holding_cost + total_shortage_cost

    fill_rate = (
        total_fulfilled / total_demand
        if total_demand > 0
        else 0.0
    )

    if not np.isclose(
        total_ordered,
        total_received + outstanding,
        atol=1e-5,
        rtol=1e-8,
    ):
        raise AssertionError(
            "Order accounting failed: ordered != received + outstanding."
        )

    if not np.isclose(
        ending_position,
        ending_on_hand + outstanding,
        atol=1e-5,
        rtol=1e-8,
    ):
        raise AssertionError("Ending inventory-position accounting failed.")

    return {
        "policy": policy_name,
        "total_demand": total_demand,
        "fulfilled_demand": total_fulfilled,
        "unmet_demand": total_unmet,
        "fill_rate": fill_rate,
        "service_level_percent": fill_rate * 100.0,
        "holding_cost": total_holding_cost,
        "shortage_cost": total_shortage_cost,
        "total_cost": total_cost,
        "units_ordered": total_ordered,
        "units_received": total_received,
        "outstanding_orders": outstanding,
        "ending_on_hand": ending_on_hand,
        "ending_inventory_position": ending_position,
        "average_daily_ending_inventory": (
            ending_inventory_sum / horizon
        ),
        "orders_equal_received_plus_outstanding": True,
        "ending_position_equals_on_hand_plus_outstanding": True,
    }


# ---------------------------------------------------------------------
# NSGA-II: objective evaluation and Pareto sorting
# ---------------------------------------------------------------------

def _evaluate_population(
    population: np.ndarray,
    historical_average: np.ndarray,
    actual_demand: np.ndarray,
    predictions: np.ndarray,
    initial_inventory: np.ndarray,
    lead_time_error_mean: np.ndarray,
    lead_time_error_std: np.ndarray,
) -> np.ndarray:
    """
    Return objectives [total_cost, -fill_rate] for every individual.
    Both objectives are minimized.
    """
    objectives = np.zeros((len(population), 2), dtype=np.float64)

    for i, individual in enumerate(population):
        metrics = _simulate_inventory_policy(
            historical_average=historical_average,
            actual_demand=actual_demand,
            forecast_demand=predictions,
            initial_inventory=initial_inventory,
            lead_time_error_mean=lead_time_error_mean,
            lead_time_error_std=lead_time_error_std,
            policy_name=POLICY_OPTIMIZED,
            forecast_weight=float(individual[0]),
            lead_time_error_multiplier=float(individual[1]),
        )

        objectives[i, 0] = metrics["total_cost"]
        objectives[i, 1] = -metrics["fill_rate"]

    if not np.isfinite(objectives).all():
        raise ValueError("NSGA-II evaluation produced non-finite objectives.")

    return objectives


def _dominates(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(
        np.all(a <= b)
        and np.any(a < b)
    )


def _fast_non_dominated_sort(
    objectives: np.ndarray,
) -> list[list[int]]:
    """
    Return fronts as lists of row indices.

    This is the standard pairwise non-dominated sorting procedure.
    """
    count = len(objectives)
    dominates_list = [[] for _ in range(count)]
    dominated_count = np.zeros(count, dtype=int)
    fronts = [[]]

    for p in range(count):
        for q in range(count):
            if p == q:
                continue

            if _dominates(objectives[p], objectives[q]):
                dominates_list[p].append(q)
            elif _dominates(objectives[q], objectives[p]):
                dominated_count[p] += 1

        if dominated_count[p] == 0:
            fronts[0].append(p)

    front_index = 0

    while front_index < len(fronts) and fronts[front_index]:
        next_front = []

        for p in fronts[front_index]:
            for q in dominates_list[p]:
                dominated_count[q] -= 1

                if dominated_count[q] == 0:
                    next_front.append(q)

        if next_front:
            fronts.append(next_front)

        front_index += 1

    return fronts


def _crowding_distance(
    objectives: np.ndarray,
    front: list[int],
) -> np.ndarray:
    distances = np.zeros(len(front), dtype=np.float64)

    if len(front) <= 2:
        distances[:] = np.inf
        return distances

    front_values = objectives[front]

    for objective_index in range(objectives.shape[1]):
        order = np.argsort(front_values[:, objective_index])
        sorted_values = front_values[order, objective_index]

        distances[order[0]] = np.inf
        distances[order[-1]] = np.inf

        value_range = (
            sorted_values[-1] - sorted_values[0]
        )

        if value_range <= 1e-12:
            continue

        for position in range(1, len(front) - 1):
            if np.isinf(distances[order[position]]):
                continue

            distances[order[position]] += (
                sorted_values[position + 1]
                - sorted_values[position - 1]
            ) / value_range

    return distances


def _rank_and_crowding(
    objectives: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    fronts = _fast_non_dominated_sort(objectives)

    ranks = np.full(len(objectives), np.iinfo(np.int32).max)
    crowding = np.zeros(len(objectives), dtype=np.float64)

    for rank, front in enumerate(fronts):
        ranks[front] = rank
        front_distances = _crowding_distance(objectives, front)

        for local_index, global_index in enumerate(front):
            crowding[global_index] = front_distances[local_index]

    return ranks, crowding


# ---------------------------------------------------------------------
# NSGA-II: selection, crossover, mutation, and survival
# ---------------------------------------------------------------------

def _tournament_selection(
    population: np.ndarray,
    ranks: np.ndarray,
    crowding: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    first, second = rng.integers(0, len(population), size=2)

    if ranks[first] < ranks[second]:
        winner = first
    elif ranks[second] < ranks[first]:
        winner = second
    elif crowding[first] > crowding[second]:
        winner = first
    elif crowding[second] > crowding[first]:
        winner = second
    else:
        winner = first if rng.random() < 0.5 else second

    return population[winner].copy()


def _sbx_crossover(
    parent_a: np.ndarray,
    parent_b: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Simulated binary crossover (SBX) for bounded real-valued variables.
    """
    child_a = parent_a.copy()
    child_b = parent_b.copy()

    if rng.random() > CROSSOVER_PROBABILITY:
        return child_a, child_b

    lower = np.array([
        FORECAST_WEIGHT_MIN,
        LEAD_TIME_ERROR_MULTIPLIER_MIN,
    ])
    upper = np.array([
        FORECAST_WEIGHT_MAX,
        LEAD_TIME_ERROR_MULTIPLIER_MAX,
    ])

    for j in range(len(parent_a)):
        if rng.random() > 0.5:
            continue

        if abs(parent_a[j] - parent_b[j]) <= 1e-14:
            continue

        x1 = min(parent_a[j], parent_b[j])
        x2 = max(parent_a[j], parent_b[j])

        rand = rng.random()
        eta = CROSSOVER_ETA

        beta = 1.0 + (
            2.0 * (x1 - lower[j]) / (x2 - x1)
        )
        alpha = 2.0 - beta ** (-(eta + 1.0))

        if rand <= 1.0 / alpha:
            betaq = (rand * alpha) ** (1.0 / (eta + 1.0))
        else:
            betaq = (
                1.0 / (2.0 - rand * alpha)
            ) ** (1.0 / (eta + 1.0))

        c1 = 0.5 * (
            (x1 + x2) - betaq * (x2 - x1)
        )

        beta = 1.0 + (
            2.0 * (upper[j] - x2) / (x2 - x1)
        )
        alpha = 2.0 - beta ** (-(eta + 1.0))

        if rand <= 1.0 / alpha:
            betaq = (rand * alpha) ** (1.0 / (eta + 1.0))
        else:
            betaq = (
                1.0 / (2.0 - rand * alpha)
            ) ** (1.0 / (eta + 1.0))

        c2 = 0.5 * (
            (x1 + x2) + betaq * (x2 - x1)
        )

        if rng.random() < 0.5:
            c1, c2 = c2, c1

        child_a[j] = np.clip(c1, lower[j], upper[j])
        child_b[j] = np.clip(c2, lower[j], upper[j])

    return child_a, child_b


def _polynomial_mutation(
    individual: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    child = individual.copy()

    lower = np.array([
        FORECAST_WEIGHT_MIN,
        LEAD_TIME_ERROR_MULTIPLIER_MIN,
    ])
    upper = np.array([
        FORECAST_WEIGHT_MAX,
        LEAD_TIME_ERROR_MULTIPLIER_MAX,
    ])

    mutation_probability = 1.0 / len(child)
    eta = MUTATION_ETA

    for j in range(len(child)):
        if rng.random() > mutation_probability:
            continue

        if upper[j] - lower[j] <= 1e-14:
            continue

        delta1 = (
            child[j] - lower[j]
        ) / (upper[j] - lower[j])

        delta2 = (
            upper[j] - child[j]
        ) / (upper[j] - lower[j])

        rand = rng.random()
        mutation_power = 1.0 / (eta + 1.0)

        if rand < 0.5:
            xy = 1.0 - delta1
            value = (
                2.0 * rand
                + (1.0 - 2.0 * rand) * xy ** (eta + 1.0)
            )
            deltaq = value ** mutation_power - 1.0
        else:
            xy = 1.0 - delta2
            value = (
                2.0 * (1.0 - rand)
                + 2.0 * (rand - 0.5) * xy ** (eta + 1.0)
            )
            deltaq = 1.0 - value ** mutation_power

        child[j] += deltaq * (upper[j] - lower[j])
        child[j] = np.clip(child[j], lower[j], upper[j])

    return child


def _make_offspring(
    population: np.ndarray,
    ranks: np.ndarray,
    crowding: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    children = []

    while len(children) < POPULATION_SIZE:
        parent_a = _tournament_selection(
            population, ranks, crowding, rng
        )
        parent_b = _tournament_selection(
            population, ranks, crowding, rng
        )

        child_a, child_b = _sbx_crossover(
            parent_a, parent_b, rng
        )

        child_a = _polynomial_mutation(child_a, rng)
        child_b = _polynomial_mutation(child_b, rng)

        children.append(child_a)

        if len(children) < POPULATION_SIZE:
            children.append(child_b)

    return np.asarray(children, dtype=np.float64)


def _environmental_selection(
    combined_population: np.ndarray,
    combined_objectives: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    fronts = _fast_non_dominated_sort(combined_objectives)

    selected_indices = []

    for front in fronts:
        remaining = POPULATION_SIZE - len(selected_indices)

        if remaining <= 0:
            break

        if len(front) <= remaining:
            selected_indices.extend(front)
        else:
            distances = _crowding_distance(
                combined_objectives,
                front,
            )
            ordered_local = np.argsort(-distances)
            selected_indices.extend(
                [front[i] for i in ordered_local[:remaining]]
            )
            break

    selected_indices = np.asarray(selected_indices, dtype=int)

    return (
        combined_population[selected_indices],
        combined_objectives[selected_indices],
    )


# ---------------------------------------------------------------------
# Pareto archive, selection, and output helpers
# ---------------------------------------------------------------------

def _unique_candidates(
    population: np.ndarray,
    objectives: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    # Round only for duplicate identification, not objective reporting.
    keys = np.round(population, decimals=12)
    _, unique_indices = np.unique(
        keys,
        axis=0,
        return_index=True,
    )
    unique_indices = np.sort(unique_indices)

    return (
        population[unique_indices],
        objectives[unique_indices],
    )


def _extract_pareto_front(
    population: np.ndarray,
    objectives: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    population, objectives = _unique_candidates(
        population, objectives
    )

    fronts = _fast_non_dominated_sort(objectives)
    pareto_indices = np.asarray(fronts[0], dtype=int)

    return (
        population[pareto_indices],
        objectives[pareto_indices],
    )


def _select_pareto_compromise(
    pareto_x: np.ndarray,
    pareto_f: np.ndarray,
) -> int:
    """
    Select the point nearest the normalized ideal objective point:
    minimum cost and maximum fill rate.
    """
    costs = pareto_f[:, 0]
    negative_fill = pareto_f[:, 1]

    cost_range = max(float(np.ptp(costs)), 1e-12)
    fill_range = max(float(np.ptp(negative_fill)), 1e-12)

    normalized_cost = (costs - costs.min()) / cost_range
    normalized_fill = (
        negative_fill - negative_fill.min()
    ) / fill_range

    distances = np.sqrt(
        normalized_cost ** 2 + normalized_fill ** 2
    )

    order = np.lexsort((
        negative_fill,
        costs,
        distances,
    ))

    return int(order[0])


def _candidate_dataframe(
    x_values: np.ndarray,
    f_values: np.ndarray,
) -> pd.DataFrame:
    return pd.DataFrame({
        "forecast_weight": x_values[:, 0],
        "lead_time_error_multiplier": x_values[:, 1],
        "validation_total_cost": f_values[:, 0],
        "validation_fill_rate": -f_values[:, 1],
        "objective_cost": f_values[:, 0],
        "objective_negative_fill_rate": f_values[:, 1],
    })


def _save_json(path: Path, payload: dict) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(
            payload,
            file,
            indent=2,
            allow_nan=False,
        )


# ---------------------------------------------------------------------
# Main workflow
# ---------------------------------------------------------------------

def run_optimization() -> None:
    _ensure_output_directory()

    print("\n" + "=" * 72)
    print("SELF-CONTAINED NSGA-II INVENTORY OPTIMIZATION")
    print("=" * 72)

    data = _load_experiment_data()

    # Only validation arrays enter the optimizer.
    validation_history = data["validation_history"]
    validation_actual = data["validation_actual"]
    validation_predictions = data["validation_predictions"]
    (
        lead_time_error_mean,
        lead_time_error_std,
        validation_weekly_signed_errors,
    ) = _derive_lead_time_error_components(
        data["validation_actual_windows"],
        data["validation_prediction_windows"],
    )

    validation_average = validation_history.mean(axis=1)
    validation_initial_inventory = (
        validation_average * INITIAL_INVENTORY_DAYS
    )

    rng = np.random.default_rng(RANDOM_SEED)

    lower = np.array([
        FORECAST_WEIGHT_MIN,
        LEAD_TIME_ERROR_MULTIPLIER_MIN,
    ])
    upper = np.array([
        FORECAST_WEIGHT_MAX,
        LEAD_TIME_ERROR_MULTIPLIER_MAX,
    ])

    population = rng.uniform(
        lower,
        upper,
        size=(POPULATION_SIZE, 2),
    )

    print(
        f"Validation data: {validation_actual.shape[0]} series, "
        f"{validation_actual.shape[1]} days"
    )
    print(
        f"Population: {POPULATION_SIZE}; generations: {GENERATIONS}; "
        f"seed: {RANDOM_SEED}"
    )

    objectives = _evaluate_population(
        population,
        validation_average,
        validation_actual,
        validation_predictions,
        validation_initial_inventory,
        lead_time_error_mean,
        lead_time_error_std,
    )

    # Archive every evaluated candidate, including initial population.
    archive_x = [population.copy()]
    archive_f = [objectives.copy()]

    for generation in range(1, GENERATIONS + 1):
        ranks, crowding = _rank_and_crowding(objectives)

        offspring = _make_offspring(
            population,
            ranks,
            crowding,
            rng,
        )

        offspring_objectives = _evaluate_population(
            offspring,
            validation_average,
            validation_actual,
            validation_predictions,
            validation_initial_inventory,
            lead_time_error_mean,
            lead_time_error_std,
        )

        archive_x.append(offspring.copy())
        archive_f.append(offspring_objectives.copy())

        combined_population = np.vstack([
            population,
            offspring,
        ])
        combined_objectives = np.vstack([
            objectives,
            offspring_objectives,
        ])

        population, objectives = _environmental_selection(
            combined_population,
            combined_objectives,
        )

        current_fronts = _fast_non_dominated_sort(objectives)
        print(
            f"Generation {generation:02d}/{GENERATIONS}: "
            f"front-1 solutions={len(current_fronts[0])}, "
            f"best cost={objectives[:, 0].min():.4f}, "
            f"best fill rate={-objectives[:, 1].min():.6f}"
        )

    # Preserve all evaluated candidates for audit and analysis.
    all_x = np.vstack(archive_x)
    all_f = np.vstack(archive_f)

    all_x, all_f = _unique_candidates(all_x, all_f)

    pareto_x, pareto_f = _extract_pareto_front(
        all_x,
        all_f,
    )

    if len(pareto_x) == 0:
        raise RuntimeError("NSGA-II produced an empty Pareto front.")

    all_candidates_frame = _candidate_dataframe(all_x, all_f)
    pareto_frame = _candidate_dataframe(pareto_x, pareto_f)

    all_candidates_frame.to_csv(
        OUTPUT_DIR / "optimization_all_candidates.csv",
        index=False,
    )
    pareto_frame.to_csv(
        OUTPUT_DIR / "optimization_pareto_front.csv",
        index=False,
    )

    selected_index = _select_pareto_compromise(
        pareto_x,
        pareto_f,
    )

    selected_forecast_weight = float(
        pareto_x[selected_index, 0]
    )
    selected_lead_time_error_multiplier = float(
        pareto_x[selected_index, 1]
    )

    calibration_frame = pd.DataFrame({
        "series_id": data["series_ids"],
        "mean_signed_weekly_error": lead_time_error_mean,
        "sample_std_signed_weekly_error": lead_time_error_std,
        "positive_mean_underforecast": np.maximum(lead_time_error_mean, 0.0),
    })
    calibration_frame.to_csv(
        OUTPUT_DIR / "optimization_lead_time_buffer_calibration.csv",
        index=False,
    )

    selected_policy = {
        "experiment": "NSGA-II inventory policy optimization",
        "selection_method": (
            "Minimum normalized Euclidean distance to the ideal "
            "cost-fill-rate point on the validation Pareto front"
        ),
        "safety_stock_calibration": "validation seven-day aggregate forecast errors",
        "forecast_weight": selected_forecast_weight,
        "lead_time_error_multiplier": (
            selected_lead_time_error_multiplier
        ),
        "validation_total_cost": float(
            pareto_f[selected_index, 0]
        ),
        "validation_fill_rate": float(
            -pareto_f[selected_index, 1]
        ),
        "decision_variable_bounds": {
            "forecast_weight": [
                FORECAST_WEIGHT_MIN,
                FORECAST_WEIGHT_MAX,
            ],
            "lead_time_error_multiplier": [
                LEAD_TIME_ERROR_MULTIPLIER_MIN,
                LEAD_TIME_ERROR_MULTIPLIER_MAX,
            ],
        },
        "validation_window_starts": VALIDATION_WINDOW_STARTS,
        "holdout_used_for_optimization": False,
    }

    _save_json(
        OUTPUT_DIR / "optimization_selected_policy.json",
        selected_policy,
    )

    # -------------------------------------------------------------
    # Holdout evaluation: performed only after parameters are frozen.
    # -------------------------------------------------------------

    holdout_history = data["holdout_history"]
    holdout_actual = data["holdout_actual"]
    holdout_predictions = data["holdout_predictions"]

    # Match the original inventory simulator's numerical precision.
    # # Its historical demand is loaded as float32, and NumPy computes
    # the row-wise mean in float32 before conversion to float64.
    holdout_average = (
        holdout_history.astype(np.float32)
        .mean(axis=1)
        .astype(np.float64)
    )

    holdout_initial_inventory = (
        holdout_average * INITIAL_INVENTORY_DAYS
    )

    holdout_results = []

    for policy_name in [
        POLICY_BASELINE,
        POLICY_REORDER,
        POLICY_STGNN,
    ]:
        metrics = _simulate_inventory_policy(
            historical_average=holdout_average,
            actual_demand=holdout_actual,
            forecast_demand=holdout_predictions,
            initial_inventory=holdout_initial_inventory,
            lead_time_error_mean=lead_time_error_mean,
            lead_time_error_std=lead_time_error_std,
            policy_name=policy_name,
        )
        holdout_results.append(metrics)

    optimized_metrics = _simulate_inventory_policy(
        historical_average=holdout_average,
        actual_demand=holdout_actual,
        forecast_demand=holdout_predictions,
        initial_inventory=holdout_initial_inventory,
        lead_time_error_mean=lead_time_error_mean,
        lead_time_error_std=lead_time_error_std,
        policy_name=POLICY_OPTIMIZED,
        forecast_weight=selected_forecast_weight,
        lead_time_error_multiplier=selected_lead_time_error_multiplier,
    )

    optimized_metrics["forecast_weight"] = selected_forecast_weight
    optimized_metrics["lead_time_error_multiplier"] = (
        selected_lead_time_error_multiplier
    )

    holdout_results.append(optimized_metrics)

    holdout_frame = pd.DataFrame(holdout_results)

    holdout_frame.to_csv(
        OUTPUT_DIR / "optimization_holdout_metrics.csv",
        index=False,
    )

    summary = {
        "experiment": "M5 NSGA-II inventory policy optimization",
        "status": "completed",
        "dataset": "M5 sales_train_validation.csv",
        "series_count": SERIES_COUNT,
        "optimization_algorithm": "NSGA-II",
        "implementation": "self-contained NumPy implementation",
        "random_seed": RANDOM_SEED,
        "population_size": POPULATION_SIZE,
        "generations": GENERATIONS,
        "total_unique_candidates_evaluated": int(len(all_x)),
        "objectives": [
            "minimize total inventory cost",
            "maximize inventory fill rate",
        ],
        "decision_variables": {
            "forecast_weight": {
                "minimum": FORECAST_WEIGHT_MIN,
                "maximum": FORECAST_WEIGHT_MAX,
                "description": (
                    "Blend weight for the ST-GNN seven-day forecast; "
                    "remaining weight is assigned to historical "
                    "average demand."
                ),
            },
            "lead_time_error_multiplier": {
                "minimum": LEAD_TIME_ERROR_MULTIPLIER_MIN,
                "maximum": LEAD_TIME_ERROR_MULTIPLIER_MAX,
                "description": (
                    "Multiplier applied to the sample standard deviation "
                    "of per-series signed seven-day validation forecast errors."
                ),
            },
        },
        "lead_time_safety_stock_calibration": {
            "method": (
                "max(0, mean weekly signed underforecast) + "
                "multiplier * sample standard deviation of weekly signed errors"
            ),
            "weekly_signed_error_definition": (
                "sum(actual demand over 7 days) - "
                "sum(max(forecast, 0) over the same 7 days)"
            ),
            "units": "demand units per 7-day lead-time block",
            "validation_windows": int(WINDOW_COUNT),
            "observations_per_series": int(WINDOW_COUNT),
            "standard_deviation_ddof": 1,
            "forecast_clipping_for_inventory": "negative forecasts clipped to zero",
            "holdout_used_for_calibration": False,
            "calibration_artifact": "optimization_lead_time_buffer_calibration.csv",
            "limitation": (
                "Only four non-overlapping weekly validation errors are available "
                "per series; the estimated sample standard deviation is noisy "
                "and is a heuristic safety-stock scale, not a calibrated service-level quantile."
            ),
        },
        "validation_protocol": {
            "days": "d_1858-d_1885",
            "window_starts": VALIDATION_WINDOW_STARTS,
            "horizon_days": SIMULATION_DAYS,
            "used_for_optimization": True,
            "also_used_for_checkpoint_selection": True,
            "independent_policy_calibration": False,
        },
        "holdout_protocol": {
            "days": "d_1886-d_1913",
            "window_starts": HOLDOUT_WINDOW_STARTS,
            "horizon_days": SIMULATION_DAYS,
            "used_for_optimization": False,
            "used_for_final_evaluation": True,
        },
        "inventory_assumptions": {
            "initial_inventory_days": INITIAL_INVENTORY_DAYS,
            "lead_time_days": LEAD_TIME_DAYS,
            "review_period_days": REVIEW_PERIOD_DAYS,
            "protection_period_days": PROTECTION_PERIOD_DAYS,
            "holding_cost_per_unit_day": HOLDING_COST_PER_UNIT_DAY,
            "shortage_cost_per_unit": SHORTAGE_COST_PER_UNIT,
            "lost_sales_assumption": True,
            "inventory_and_cost_data_are_synthetic": True,
        },
        "lead_time_error_calibration_statistics": {
            "mean_of_series_mean_errors": float(np.mean(lead_time_error_mean)),
            "mean_of_series_sample_std": float(np.mean(lead_time_error_std)),
            "mean_positive_underforecast": float(np.mean(np.maximum(lead_time_error_mean, 0.0))),
            "weekly_error_observations": int(validation_weekly_signed_errors.size),
        },
        "pareto_solution_count": int(len(pareto_x)),
        "final_population_candidate_count": int(POPULATION_SIZE),
        "selected_policy": selected_policy,
        "holdout_results": holdout_results,
        "limitations": [
            "Inventory quantities, costs, lead time, and replenishment "
            "assumptions are simulated because M5 does not provide "
            "actual inventory or replenishment records.",
            "Validation windows were also used for checkpoint selection; "
            "policy tuning is therefore not independent of model selection.",
            "The internal holdout covers 28 days and is not the official "
            "M5 competition test period.",
            "The lead-time safety-stock scale is estimated from only four "
            "validation weekly errors per series; it is a heuristic and not "
            "a calibrated service-level quantile or prediction interval.",
            "The selected compromise depends on objective normalization "
            "and the declared search bounds.",
            "Validation data are used both to estimate the lead-time error "
            "buffer and to tune its multiplier; holdout data remain excluded "
            "from both steps.",
        ],
        "accounting_checks": {
            "all_policies_orders_equal_received_plus_outstanding": True,
            "all_policies_ending_position_equals_on_hand_plus_outstanding": True,
        },
    }

    _save_json(
        OUTPUT_DIR / "optimization_summary.json",
        summary,
    )

    print("\nOptimization completed.")
    print(f"Unique candidates evaluated: {len(all_x)}")
    print(f"Pareto solutions: {len(pareto_x)}")
    print(
        f"Selected forecast weight: "
        f"{selected_forecast_weight:.6f}"
    )
    print(
        f"Selected lead-time error multiplier: "
        f"{selected_lead_time_error_multiplier:.6f}"
    )

    print("\nHoldout comparison:")
    print(
        holdout_frame[
            [
                "policy",
                "total_cost",
                "fill_rate",
                "holding_cost",
                "shortage_cost",
            ]
        ].to_string(index=False)
    )

    print(f"\nArtifacts saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    run_optimization()
