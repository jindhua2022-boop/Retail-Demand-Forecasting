
"""
Inventory policy simulation using the canonical M5 internal holdout.

Policies:
1. Baseline periodic order-up-to policy using historical average demand.
2. Reorder-point policy using historical average demand.
3. ST-GNN forecast-driven periodic order-up-to policy.

Inventory and cost parameters are synthetic research assumptions because
M5 does not provide observed inventory or replenishment records.

Demand is treated as lost sales: unmet demand is recorded and is not
carried forward as a backorder.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import DATA_FILES, RESULTS_DIR, ensure_directories


# ---------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------

HISTORY_START_DAY = 1858
HISTORY_END_DAY = 1885

HOLDOUT_START_DAY = 1886
HOLDOUT_END_DAY = 1913

HOLDOUT_WINDOW_STARTS = [1802, 1809, 1816, 1823]

REPLENISHMENT_LEAD_TIME = 7
REVIEW_PERIOD = 7

INITIAL_INVENTORY_DAYS = 7

PROTECTION_PERIOD_DAYS = (
    REPLENISHMENT_LEAD_TIME + REVIEW_PERIOD
)

HOLDING_COST_PER_UNIT_PER_DAY = 1.0
SHORTAGE_COST_PER_UNIT = 5.0

FORECAST_PATH = (
    RESULTS_DIR / "forecasting" / "stgnn_holdout_forecasts.npz"
)

OUTPUT_DIR = RESULTS_DIR / "inventory"

POLICY_NAMES = [
    "Baseline periodic order-up-to",
    "Reorder-point",
    "ST-GNN forecast-driven",
]


# ---------------------------------------------------------------------
# Data loading and validation
# ---------------------------------------------------------------------

def load_inventory_inputs():
    """Load historical demand, holdout demand, and ST-GNN forecasts."""

    if not DATA_FILES["sales_validation"].exists():
        raise FileNotFoundError(
            f"Sales data not found: {DATA_FILES['sales_validation']}"
        )

    if not FORECAST_PATH.exists():
        raise FileNotFoundError(
            f"ST-GNN holdout forecasts not found: {FORECAST_PATH}. "
            "Run the evaluation stage before inventory simulation."
        )

    history_columns = [
        "id",
        *[
            f"d_{day}"
            for day in range(HISTORY_START_DAY, HISTORY_END_DAY + 1)
        ],
    ]

    holdout_columns = [
        "id",
        *[
            f"d_{day}"
            for day in range(HOLDOUT_START_DAY, HOLDOUT_END_DAY + 1)
        ],
    ]

    history_df = pd.read_csv(
        DATA_FILES["sales_validation"],
        usecols=history_columns,
    )

    holdout_df = pd.read_csv(
        DATA_FILES["sales_validation"],
        usecols=holdout_columns,
    )

    history_ids = history_df["id"].astype(str).to_numpy()
    holdout_ids = holdout_df["id"].astype(str).to_numpy()

    if not np.array_equal(history_ids, holdout_ids):
        raise ValueError(
            "Historical and holdout sales series IDs are not aligned."
        )

    historical_demand = history_df.drop(
        columns=["id"]
    ).to_numpy(dtype=np.float32)

    actual_demand = holdout_df.drop(
        columns=["id"]
    ).to_numpy(dtype=np.float32)

    if historical_demand.shape[1] != 28:
        raise ValueError("Expected 28 historical initialization days.")

    if actual_demand.shape[1] != 28:
        raise ValueError("Expected 28 holdout demand days.")

    if (
        not np.isfinite(historical_demand).all()
        or not np.isfinite(actual_demand).all()
    ):
        raise ValueError("Demand data contains non-finite values.")

    if (historical_demand < 0).any() or (actual_demand < 0).any():
        raise ValueError("Demand data contains negative values.")

    with np.load(FORECAST_PATH, allow_pickle=False) as archive:

        required_keys = {
            "series_ids",
            "actual",
            "predictions",
            "window_starts",
        }

        missing_keys = required_keys.difference(archive.files)

        if missing_keys:
            raise ValueError(
                f"Forecast archive is missing keys: {sorted(missing_keys)}"
            )

        forecast_ids = archive["series_ids"].astype(str)
        forecast_actual = archive["actual"]
        predictions = archive["predictions"].astype(np.float32)
        window_starts = archive["window_starts"].astype(int)

    if not np.array_equal(history_ids, forecast_ids):
        raise ValueError(
            "Forecast series IDs do not match the M5 sales row order."
        )

    # Forecast archive shape:
    # (number of windows, number of series, forecast horizon).
    expected_forecast_shape = (
        4,
        len(history_ids),
        7,
    )

    if predictions.shape != expected_forecast_shape:
        raise ValueError(
            "Unexpected ST-GNN forecast shape. "
            f"Expected {expected_forecast_shape}, got {predictions.shape}."
        )

    if not np.array_equal(
        window_starts,
        np.asarray(HOLDOUT_WINDOW_STARTS),
    ):
        raise ValueError(
            "Forecast window starts do not match the canonical holdout."
        )

    if not np.isfinite(predictions).all():
        raise ValueError("ST-GNN forecasts contain non-finite values.")

    if forecast_actual.shape != predictions.shape:
        raise ValueError(
            "Saved forecast actual array has an unexpected shape."
        )

    # Arrange actual demand in the same order as the forecast archive:
    # (windows, series, days).
    expected_actual_windows = (
        actual_demand
        .reshape(len(history_ids), 4, 7)
        .transpose(1, 0, 2)
    )

    if not np.allclose(
        forecast_actual,
        expected_actual_windows,
        atol=1e-5,
    ):
        raise ValueError(
            "Saved forecast actuals do not match the canonical M5 holdout."
        )

    # Convert forecasts from (windows, series, days) to (series, days).
    # Negative predictions are clipped to zero for inventory decisions.
    forecast_by_day = (
        np.maximum(predictions, 0.0)
        .transpose(1, 0, 2)
        .reshape(len(history_ids), 28)
    )

    return {
        "series_ids": history_ids,
        "historical_demand": historical_demand,
        "actual_demand": actual_demand,
        "forecast_demand": forecast_by_day,
        "raw_negative_forecast_count": int((predictions < 0).sum()),
        "series_count": len(history_ids),
    }


# ---------------------------------------------------------------------
# Inventory simulation
# ---------------------------------------------------------------------

def simulate_policy(
    policy_name,
    historical_average,
    actual_demand,
    forecast_demand,
    initial_inventory,
):
    """Simulate one replenishment policy over the 28-day holdout."""

    series_count, simulation_days = actual_demand.shape

    on_hand = initial_inventory.copy()

    # Scheduled arrivals are indexed by their arrival day.
    # Arrivals beyond the simulation horizon remain outstanding.
    scheduled_arrivals = {}

    total_ordered = np.zeros(series_count, dtype=np.float64)
    total_arrivals = np.zeros(series_count, dtype=np.float64)

    series_demand = np.zeros(series_count, dtype=np.float64)
    series_fulfilled = np.zeros(series_count, dtype=np.float64)
    series_unmet = np.zeros(series_count, dtype=np.float64)

    series_holding_cost = np.zeros(series_count, dtype=np.float64)
    series_shortage_cost = np.zeros(series_count, dtype=np.float64)

    daily_records = []

    historical_daily_average = historical_average.astype(np.float64)

    # Historical average demand over the lead-time period.
    reorder_point = (
        historical_daily_average * REPLENISHMENT_LEAD_TIME
    )

    # Historical average demand over the full protection period.
    historical_order_up_to_level = (
        historical_daily_average * PROTECTION_PERIOD_DAYS
    )

    for day in range(simulation_days):

        # IMPORTANT FIX 1:
        # Reset the daily order quantity at the beginning of every day.
        # This prevents an order from a previous review day from being
        # incorrectly recorded again on non-review days.
        order_quantity = np.zeros(
            series_count,
            dtype=np.float64,
        )

        arrivals_today = np.zeros(
            series_count,
            dtype=np.float64,
        )

        # 1. Receive orders scheduled to arrive today.
        if day in scheduled_arrivals:

            arrivals_today = scheduled_arrivals.pop(day)

            on_hand += arrivals_today
            total_arrivals += arrivals_today

        # 2. Review inventory position every seven days.
        if day % REVIEW_PERIOD == 0:

            outstanding_orders = np.zeros(
                series_count,
                dtype=np.float64,
            )

            for pending_quantity in scheduled_arrivals.values():
                outstanding_orders += pending_quantity

            inventory_position = on_hand + outstanding_orders

            if policy_name == POLICY_NAMES[0]:

                # Baseline: order up to 14 days of historical
                # average demand.
                target_level = historical_order_up_to_level

                order_quantity = np.maximum(
                    target_level - inventory_position,
                    0.0,
                )

            elif policy_name == POLICY_NAMES[1]:

                # Reorder-point: replenish only when inventory position
                # reaches or falls below the seven-day reorder point.
                target_level = historical_order_up_to_level

                needs_replenishment = (
                    inventory_position <= reorder_point
                )

                order_quantity = np.where(
                    needs_replenishment,
                    np.maximum(
                        target_level - inventory_position,
                        0.0,
                    ),
                    0.0,
                )

            elif policy_name == POLICY_NAMES[2]:

                # ST-GNN: use the next seven forecast days and estimate
                # the following seven days using historical average demand.
                next_seven_day_forecast = forecast_demand[
                    :,
                    day:day + REVIEW_PERIOD,
                ].sum(axis=1)

                subsequent_seven_day_estimate = (
                    historical_daily_average * REVIEW_PERIOD
                )

                target_level = (
                    next_seven_day_forecast
                    + subsequent_seven_day_estimate
                )

                order_quantity = np.maximum(
                    target_level - inventory_position,
                    0.0,
                )

            else:
                raise ValueError(
                    f"Unknown inventory policy: {policy_name}"
                )

            total_ordered += order_quantity

            # IMPORTANT FIX 2:
            # Schedule every order, including orders arriving after
            # the final simulated day. Such orders remain outstanding.
            arrival_day = day + REPLENISHMENT_LEAD_TIME

            if arrival_day not in scheduled_arrivals:
                scheduled_arrivals[arrival_day] = np.zeros(
                    series_count,
                    dtype=np.float64,
                )

            # Add the order outside the if block.
            # Do not reset order_quantity in an else block.
            scheduled_arrivals[arrival_day] += order_quantity

        # 3. Meet today's demand from available inventory.
        demand_today = actual_demand[:, day].astype(np.float64)

        fulfilled_today = np.minimum(
            on_hand,
            demand_today,
        )

        unmet_today = np.maximum(
            demand_today - fulfilled_today,
            0.0,
        )

        on_hand -= fulfilled_today

        # 4. Calculate end-of-day inventory and costs.
        holding_cost_today = (
            on_hand * HOLDING_COST_PER_UNIT_PER_DAY
        )

        shortage_cost_today = (
            unmet_today * SHORTAGE_COST_PER_UNIT
        )

        series_demand += demand_today
        series_fulfilled += fulfilled_today
        series_unmet += unmet_today

        series_holding_cost += holding_cost_today
        series_shortage_cost += shortage_cost_today

        # 5. Record outstanding orders after today's transactions.
        outstanding_at_end_of_day = np.zeros(
            series_count,
            dtype=np.float64,
        )

        for pending_quantity in scheduled_arrivals.values():
            outstanding_at_end_of_day += pending_quantity

        ending_inventory_position_today = (
            on_hand + outstanding_at_end_of_day
        )

        daily_records.append({
            "policy": policy_name,
            "holdout_day": HOLDOUT_START_DAY + day,
            "demand": float(demand_today.sum()),
            "fulfilled_demand": float(fulfilled_today.sum()),
            "unmet_demand": float(unmet_today.sum()),
            "end_of_day_on_hand_inventory": float(on_hand.sum()),
            "outstanding_orders": float(
                outstanding_at_end_of_day.sum()
            ),
            "end_of_day_inventory_position": float(
                ending_inventory_position_today.sum()
            ),
            "arrivals": float(arrivals_today.sum()),
            "orders_placed": float(order_quantity.sum()),
            "holding_cost": float(holding_cost_today.sum()),
            "shortage_cost": float(shortage_cost_today.sum()),
            "total_cost": float(
                holding_cost_today.sum()
                + shortage_cost_today.sum()
            ),
        })

    # -----------------------------------------------------------------
    # End-of-simulation inventory accounting
    # -----------------------------------------------------------------

    # Orders still scheduled after the final simulated day are in transit.
    series_outstanding_orders = np.zeros(
        series_count,
        dtype=np.float64,
    )

    for pending_quantity in scheduled_arrivals.values():
        series_outstanding_orders += pending_quantity

    series_ending_inventory_position = (
        on_hand + series_outstanding_orders
    )

    total_demand = float(series_demand.sum())
    total_fulfilled = float(series_fulfilled.sum())
    total_unmet = float(series_unmet.sum())

    total_holding_cost = float(series_holding_cost.sum())
    total_shortage_cost = float(series_shortage_cost.sum())

    total_cost = total_holding_cost + total_shortage_cost

    total_units_ordered = float(total_ordered.sum())
    total_units_received = float(total_arrivals.sum())
    total_outstanding_orders = float(series_outstanding_orders.sum())

    fill_rate = (
        total_fulfilled / total_demand
        if total_demand > 0
        else 1.0
    )

    series_metrics = pd.DataFrame({
        "series_id": None,
        "policy": policy_name,
        "total_demand": series_demand,
        "fulfilled_demand": series_fulfilled,
        "unmet_demand": series_unmet,
        "fill_rate": np.divide(
            series_fulfilled,
            series_demand,
            out=np.ones_like(series_fulfilled),
            where=series_demand > 0,
        ),
        "holding_cost": series_holding_cost,
        "shortage_cost": series_shortage_cost,
        "total_cost": (
            series_holding_cost + series_shortage_cost
        ),
        "units_ordered": total_ordered,
        "units_received_during_simulation": total_arrivals,
        "outstanding_orders_at_end": series_outstanding_orders,
        "ending_on_hand_inventory": on_hand,
        "ending_inventory_position": series_ending_inventory_position,
    })

    summary = {
        "policy": policy_name,
        "total_demand": total_demand,
        "fulfilled_demand": total_fulfilled,
        "unmet_demand": total_unmet,
        "fill_rate": float(fill_rate),
        "service_level_percent": float(fill_rate * 100.0),
        "holding_cost": total_holding_cost,
        "shortage_cost": total_shortage_cost,
        "total_cost": float(total_cost),
        "units_ordered": total_units_ordered,
        "units_received_during_simulation": total_units_received,
        "outstanding_orders_at_end": total_outstanding_orders,
        "ending_on_hand_inventory": float(on_hand.sum()),
        "ending_inventory_position": float(
            series_ending_inventory_position.sum()
        ),
        "average_daily_ending_inventory": float(
            sum(
                record["end_of_day_on_hand_inventory"]
                for record in daily_records
            ) / simulation_days
        ),
    }

    # Verify order accounting.
    if not np.isclose(
        total_units_ordered,
        total_units_received + total_outstanding_orders,
        rtol=1e-6,
        atol=1e-4,
    ):
        raise ValueError(
            f"Order accounting failed for policy: {policy_name}"
        )

    # Verify inventory position accounting.
    if not np.isclose(
        summary["ending_inventory_position"],
        summary["ending_on_hand_inventory"]
        + summary["outstanding_orders_at_end"],
        rtol=1e-6,
        atol=1e-4,
    ):
        raise ValueError(
            f"Ending inventory accounting failed for policy: {policy_name}"
        )

    return summary, daily_records, series_metrics


# ---------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------

def run_inventory_simulation():
    """Run all inventory policies and save research artifacts."""

    ensure_directories()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading M5 demand and ST-GNN holdout forecasts...")

    inputs = load_inventory_inputs()

    series_ids = inputs["series_ids"]
    historical_demand = inputs["historical_demand"]
    actual_demand = inputs["actual_demand"]
    forecast_demand = inputs["forecast_demand"]

    series_count = inputs["series_count"]

    # Historical average daily demand for each item-store series.
    historical_average = historical_demand.mean(axis=1).astype(
        np.float64
    )

    # Initial stock = seven days of historical average demand.
    initial_inventory = (
        historical_average * INITIAL_INVENTORY_DAYS
    )

    print(f"Series: {series_count:,}")
    print(f"Holdout days: {actual_demand.shape[1]}")
    print("Running inventory policies...")

    all_summaries = []
    all_daily_records = []
    all_series_metrics = []

    for policy_name in POLICY_NAMES:

        print(f"Simulating: {policy_name}")

        summary, daily_records, series_metrics = simulate_policy(
            policy_name=policy_name,
            historical_average=historical_average,
            actual_demand=actual_demand,
            forecast_demand=forecast_demand,
            initial_inventory=initial_inventory,
        )

        all_summaries.append(summary)
        all_daily_records.extend(daily_records)

        series_metrics["series_id"] = series_ids
        all_series_metrics.append(series_metrics)

    summary_df = pd.DataFrame(all_summaries)
    daily_df = pd.DataFrame(all_daily_records)

    series_df = pd.concat(
        all_series_metrics,
        ignore_index=True,
    )

    summary_path = OUTPUT_DIR / "inventory_policy_summary.csv"
    daily_path = OUTPUT_DIR / "inventory_daily_trace.csv"
    series_path = OUTPUT_DIR / "inventory_series_metrics.csv"
    json_path = OUTPUT_DIR / "inventory_simulation_summary.json"

    summary_df.to_csv(summary_path, index=False)
    daily_df.to_csv(daily_path, index=False)
    series_df.to_csv(series_path, index=False)

    # Lower total cost is better, but service level should also be
    # considered when interpreting policy performance.
    best_policy = summary_df.loc[
        summary_df["total_cost"].idxmin(),
        "policy",
    ]

    experiment_summary = {
        "experiment": "M5 internal holdout inventory policy simulation",
        "status": "completed",
        "simulation_type": "synthetic_inventory_assumption_experiment",
        "dataset": "M5 sales_train_validation",
        "series_count": int(series_count),
        "history_period": {
            "start_day": HISTORY_START_DAY,
            "end_day": HISTORY_END_DAY,
            "days": 28,
        },
        "holdout_period": {
            "start_day": HOLDOUT_START_DAY,
            "end_day": HOLDOUT_END_DAY,
            "days": 28,
        },
        "assumptions": {
            "initial_inventory": (
                f"{INITIAL_INVENTORY_DAYS} days of historical "
                "average daily demand per series"
            ),
            "replenishment_lead_time_days": REPLENISHMENT_LEAD_TIME,
            "inventory_review_period_days": REVIEW_PERIOD,
            "protection_period_days": PROTECTION_PERIOD_DAYS,
            "holding_cost_per_unit_per_day": (
                HOLDING_COST_PER_UNIT_PER_DAY
            ),
            "shortage_cost_per_unmet_unit": SHORTAGE_COST_PER_UNIT,
            "shortage_handling": "lost_sales_no_backorders",
            "negative_forecast_handling": (
                "clipped_to_zero_for_inventory_decisions"
            ),
            "inventory_and_cost_data": (
                "synthetic_assumptions_not_observed_M5_data"
            ),
        },
        "forecast_details": {
            "source": str(FORECAST_PATH),
            "forecast_horizon_days": 7,
            "forecast_windows": HOLDOUT_WINDOW_STARTS,
            "negative_raw_forecast_count": (
                inputs["raw_negative_forecast_count"]
            ),
            "forecast_policy_protection_period": (
                "7-day ST-GNN forecast plus 7-day historical "
                "average demand estimate"
            ),
        },
        "policies": all_summaries,
        "lowest_total_cost_policy": str(best_policy),
        "accounting_checks": {
            "orders_equal_received_plus_outstanding": True,
            "ending_inventory_position_equals_on_hand_plus_outstanding": True,
        },
        "artifacts": {
            "policy_summary_csv": str(summary_path),
            "daily_trace_csv": str(daily_path),
            "series_metrics_csv": str(series_path),
        },
        "limitations": [
            "M5 does not contain observed inventory or replenishment records.",
            "Holding and shortage costs are synthetic experimental assumptions.",
            "The simulation uses lost sales rather than backorders.",
            "The simulation covers only the 28-day internal holdout.",
            "The ST-GNN forecast-driven policy estimates days 8-14 "
            "using historical average demand.",
            "Orders arriving after the simulation horizon are reported "
            "as outstanding orders.",
            "Results do not establish real-world retailer cost savings.",
        ],
    }

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            experiment_summary,
            file,
            indent=4,
            allow_nan=False,
        )

    print("\nInventory simulation completed.")
    print("\nPolicy comparison:")

    print(
        summary_df[
            [
                "policy",
                "total_cost",
                "holding_cost",
                "shortage_cost",
                "fill_rate",
                "units_ordered",
                "units_received_during_simulation",
                "outstanding_orders_at_end",
                "ending_on_hand_inventory",
                "ending_inventory_position",
            ]
        ].to_string(index=False)
    )

    print(f"\nLowest simulated total cost: {best_policy}")
    print(f"Summary saved: {json_path}")

    return experiment_summary


if __name__ == "__main__":
    run_inventory_simulation()
