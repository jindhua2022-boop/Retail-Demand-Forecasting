
"""
Verification checks for NSGA-II optimization artifacts.

Run from the project root:
    python src/verify_optimization_outputs.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import RESULTS_DIR


OUTPUT_DIR = Path(RESULTS_DIR) / "optimization"

ALL_CANDIDATES_FILE = (
    OUTPUT_DIR / "optimization_all_candidates.csv"
)
PARETO_FILE = (
    OUTPUT_DIR / "optimization_pareto_front.csv"
)
SELECTED_FILE = (
    OUTPUT_DIR / "optimization_selected_policy.json"
)
HOLDOUT_FILE = (
    OUTPUT_DIR / "optimization_holdout_metrics.csv"
)
SUMMARY_FILE = (
    OUTPUT_DIR / "optimization_summary.json"
)
CALIBRATION_FILE = (
    OUTPUT_DIR / "optimization_lead_time_buffer_calibration.csv"
)

EXPECTED_POLICIES = {
    "Baseline periodic order-up-to",
    "Reorder-point",
    "ST-GNN forecast-driven",
    "NSGA-II optimized",
}

TOLERANCE = 1e-5


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def load_json(path):
    require(path.exists(), f"Missing file: {path}")
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def check_required_files():
    print("1. Checking required optimization artifacts...")

    for path in [
        ALL_CANDIDATES_FILE,
        PARETO_FILE,
        SELECTED_FILE,
        HOLDOUT_FILE,
        SUMMARY_FILE,
        CALIBRATION_FILE,
    ]:
        require(path.exists(), f"Missing artifact: {path.name}")
        require(path.stat().st_size > 0, f"Empty artifact: {path.name}")
        print(f"   Passed: {path.name}")


def check_candidate_bounds(all_candidates, pareto):
    print("\n2. Checking decision-variable bounds...")

    required_columns = {
        "forecast_weight",
        "lead_time_error_multiplier",
        "validation_total_cost",
        "validation_fill_rate",
        "objective_cost",
        "objective_negative_fill_rate",
    }

    for label, frame in [
        ("all candidates", all_candidates),
        ("Pareto front", pareto),
    ]:
        missing = required_columns.difference(frame.columns)
        require(
            not missing,
            f"{label} missing columns: {sorted(missing)}",
        )

        require(len(frame) > 0, f"{label} is empty.")

        numeric = frame[list(required_columns)].to_numpy(
            dtype=np.float64
        )
        require(
            np.isfinite(numeric).all(),
            f"{label} contains non-finite values.",
        )

        require(
            frame["forecast_weight"].between(
                0.0 - TOLERANCE,
                1.0 + TOLERANCE,
            ).all(),
            f"{label} contains forecast weights outside [0, 1].",
        )

        require(
            frame["lead_time_error_multiplier"].between(
                0.0 - TOLERANCE,
                3.0 + TOLERANCE,
            ).all(),
            f"{label} contains lead-time error multipliers outside [0, 3].",
        )

        require(
            (frame["validation_total_cost"] >= 0).all(),
            f"{label} contains negative inventory costs.",
        )

        require(
            frame["validation_fill_rate"].between(
                0.0 - TOLERANCE,
                1.0 + TOLERANCE,
            ).all(),
            f"{label} contains invalid fill rates.",
        )

        require(
            np.allclose(
                frame["validation_total_cost"],
                frame["objective_cost"],
                atol=TOLERANCE,
                rtol=1e-8,
            ),
            f"{label}: cost objective does not match validation cost.",
        )

        require(
            np.allclose(
                frame["validation_fill_rate"],
                -frame["objective_negative_fill_rate"],
                atol=TOLERANCE,
                rtol=1e-8,
            ),
            f"{label}: fill-rate objective does not match validation fill rate.",
        )

    print("   Passed: all candidate and Pareto decision variables.")
    print("   Passed: objective columns and value ranges.")


def check_pareto_non_dominance(pareto):
    print("\n3. Checking Pareto-front non-dominance...")

    objectives = pareto[
        ["objective_cost", "objective_negative_fill_rate"]
    ].to_numpy(dtype=np.float64)

    count = len(objectives)

    for i in range(count):
        for j in range(count):
            if i == j:
                continue

            # j dominates i if it is no worse on both objectives
            # and strictly better on at least one.
            no_worse = np.all(
                objectives[j] <= objectives[i] + 1e-10
            )
            strictly_better = np.any(
                objectives[j] < objectives[i] - 1e-10
            )

            require(
                not (no_worse and strictly_better),
                f"Pareto solution {i} is dominated by solution {j}.",
            )

    print(f"   Passed: {count} non-dominated Pareto solutions.")


def check_selected_policy(selected, pareto, summary):
    print("\n4. Checking selected policy and validation-only selection...")

    require(
        selected.get("holdout_used_for_optimization") is False,
        "Selected policy indicates that holdout was used for optimization.",
    )

    require(
        summary["holdout_protocol"]["used_for_optimization"] is False,
        "Summary indicates that holdout was used for optimization.",
    )

    require(
        summary["validation_protocol"]["used_for_optimization"] is True,
        "Summary does not identify validation as the optimization data.",
    )

    require(
        summary["validation_protocol"][
            "also_used_for_checkpoint_selection"
        ] is True,
        "Summary does not disclose validation reuse for checkpoint selection.",
    )

    alpha = float(selected["forecast_weight"])
    multiplier = float(
        selected["lead_time_error_multiplier"]
    )

    require(
        0.0 <= alpha <= 1.0,
        "Selected forecast weight is outside [0, 1].",
    )
    require(
        0.0 <= multiplier <= 3.0,
        "Selected lead-time error multiplier is outside [0, 3].",
    )

    # The selected parameters must correspond to a point on the
    # saved validation Pareto front.
    matches = np.isclose(
        pareto["forecast_weight"].to_numpy(),
        alpha,
        atol=1e-7,
    ) & np.isclose(
        pareto["lead_time_error_multiplier"].to_numpy(),
        multiplier,
        atol=1e-7,
    )

    require(
        matches.any(),
        "Selected policy parameters are not present on the Pareto front.",
    )

    matched = pareto.loc[matches].iloc[0]

    summary_selected = summary.get("selected_policy", {})
    require(
        np.isclose(float(summary_selected.get("forecast_weight", np.nan)), alpha, atol=1e-7),
        "Summary selected forecast weight does not match selected-policy JSON.",
    )
    require(
        np.isclose(float(summary_selected.get("lead_time_error_multiplier", np.nan)), multiplier, atol=1e-7),
        "Summary selected lead-time error multiplier does not match selected-policy JSON.",
    )

    require(
        np.isclose(
            matched["validation_total_cost"],
            selected["validation_total_cost"],
            atol=TOLERANCE,
            rtol=1e-8,
        ),
        "Selected validation cost does not match Pareto front.",
    )

    require(
        np.isclose(
            matched["validation_fill_rate"],
            selected["validation_fill_rate"],
            atol=TOLERANCE,
            rtol=1e-8,
        ),
        "Selected validation fill rate does not match Pareto front.",
    )

    print("   Passed: holdout excluded from optimization.")
    print("   Passed: validation/checkpoint-selection limitation disclosed.")
    print("   Passed: selected parameters match the Pareto front.")


def check_holdout_metrics(holdout, summary, selected):
    print("\n5. Checking holdout policy metrics...")

    required_columns = {
        "policy",
        "total_demand",
        "fulfilled_demand",
        "unmet_demand",
        "fill_rate",
        "holding_cost",
        "shortage_cost",
        "total_cost",
        "units_ordered",
        "units_received",
        "outstanding_orders",
        "ending_on_hand",
        "ending_inventory_position",
        "orders_equal_received_plus_outstanding",
        "ending_position_equals_on_hand_plus_outstanding",
    }

    missing = required_columns.difference(holdout.columns)
    require(
        not missing,
        f"Holdout metrics missing columns: {sorted(missing)}",
    )

    require(
        len(holdout) == 4,
        f"Expected 4 holdout policy rows; found {len(holdout)}.",
    )

    require(
        set(holdout["policy"]) == EXPECTED_POLICIES,
        "Holdout results do not contain exactly the four expected policies.",
    )

    numeric_columns = [
        "total_demand",
        "fulfilled_demand",
        "unmet_demand",
        "fill_rate",
        "holding_cost",
        "shortage_cost",
        "total_cost",
        "units_ordered",
        "units_received",
        "outstanding_orders",
        "ending_on_hand",
        "ending_inventory_position",
    ]

    numeric = holdout[numeric_columns].to_numpy(dtype=np.float64)
    require(
        np.isfinite(numeric).all(),
        "Holdout metrics contain non-finite numeric values.",
    )

    require(
        (holdout[numeric_columns] >= -TOLERANCE).all().all(),
        "Holdout metrics contain negative values.",
    )

    # Cost reconciliation.
    require(
        np.allclose(
            holdout["total_cost"],
            holdout["holding_cost"] + holdout["shortage_cost"],
            atol=TOLERANCE,
            rtol=1e-8,
        ),
        "Total cost does not equal holding cost plus shortage cost.",
    )

    # Demand reconciliation.
    require(
        np.allclose(
            holdout["total_demand"],
            holdout["fulfilled_demand"] + holdout["unmet_demand"],
            atol=TOLERANCE,
            rtol=1e-8,
        ),
        "Demand does not equal fulfilled plus unmet demand.",
    )

    # Fill-rate reconciliation.
    calculated_fill = (
        holdout["fulfilled_demand"] / holdout["total_demand"]
    )

    require(
        np.allclose(
            holdout["fill_rate"],
            calculated_fill,
            atol=TOLERANCE,
            rtol=1e-8,
        ),
        "Reported fill rates do not reconcile with demand totals.",
    )

    # Order accounting.
    require(
        np.allclose(
            holdout["units_ordered"],
            holdout["units_received"] + holdout["outstanding_orders"],
            atol=TOLERANCE,
            rtol=1e-8,
        ),
        "Orders do not equal received plus outstanding orders.",
    )

    # Ending inventory position.
    require(
        np.allclose(
            holdout["ending_inventory_position"],
            holdout["ending_on_hand"] + holdout["outstanding_orders"],
            atol=TOLERANCE,
            rtol=1e-8,
        ),
        "Ending inventory position does not reconcile.",
    )

    optimized = holdout.loc[
        holdout["policy"] == "NSGA-II optimized"
    ].iloc[0]

    require(
        np.isclose(
            optimized["forecast_weight"],
            selected["forecast_weight"],
            atol=1e-7,
        ),
        "Holdout forecast weight does not match selected policy.",
    )

    require(
        np.isclose(
            optimized["lead_time_error_multiplier"],
            selected["lead_time_error_multiplier"],
            atol=1e-7,
        ),
        "Holdout uncertainty multiplier does not match selected policy.",
    )

    # Cross-check holdout CSV rows against the JSON summary.
    summary_results = {
        row["policy"]: row
        for row in summary["holdout_results"]
    }

    require(
        set(summary_results) == EXPECTED_POLICIES,
        "Summary JSON does not contain all four holdout policies.",
    )

    for _, row in holdout.iterrows():
        json_row = summary_results[row["policy"]]

        for column in [
            "total_demand",
            "fulfilled_demand",
            "unmet_demand",
            "fill_rate",
            "holding_cost",
            "shortage_cost",
            "total_cost",
            "units_ordered",
            "units_received",
            "outstanding_orders",
            "ending_on_hand",
            "ending_inventory_position",
        ]:
            require(
                np.isclose(
                    float(row[column]),
                    float(json_row[column]),
                    atol=TOLERANCE,
                    rtol=1e-8,
                ),
                f"CSV/JSON mismatch for {row['policy']}: {column}.",
            )

    print("   Passed: four expected policies.")
    print("   Passed: demand, cost, fill-rate, and inventory accounting.")
    print("   Passed: selected parameters match optimized holdout row.")
    print("   Passed: holdout CSV and JSON values reconcile.")


def check_lead_time_calibration(calibration, summary):
    print("\n6. Checking validation-derived seven-day safety-stock calibration...")

    required = {
        "series_id",
        "mean_signed_weekly_error",
        "sample_std_signed_weekly_error",
        "positive_mean_underforecast",
    }
    missing = required.difference(calibration.columns)
    require(not missing, f"Calibration file missing columns: {sorted(missing)}")
    require(len(calibration) == 30490, f"Expected 30,490 calibration rows; found {len(calibration)}.")
    require(not calibration["series_id"].astype(str).duplicated().any(), "Duplicate series IDs in calibration file.")

    numeric_columns = [
        "mean_signed_weekly_error",
        "sample_std_signed_weekly_error",
        "positive_mean_underforecast",
    ]
    values = calibration[numeric_columns].to_numpy(dtype=np.float64)
    require(np.isfinite(values).all(), "Calibration contains non-finite values.")
    require((calibration["sample_std_signed_weekly_error"] >= -TOLERANCE).all(), "Calibration contains negative standard deviations.")
    require((calibration["positive_mean_underforecast"] >= -TOLERANCE).all(), "Calibration contains negative positive-underforecast terms.")
    expected_positive = np.maximum(calibration["mean_signed_weekly_error"].to_numpy(dtype=np.float64), 0.0)
    require(
        np.allclose(calibration["positive_mean_underforecast"], expected_positive, atol=TOLERANCE, rtol=1e-8),
        "Positive mean underforecast does not match max(mean signed error, 0).",
    )

    protocol = summary.get("lead_time_safety_stock_calibration", {})
    require(protocol.get("validation_windows") == 4, "Calibration must use four validation windows.")
    require(protocol.get("observations_per_series") == 4, "Unexpected weekly error observations per series.")
    require(protocol.get("standard_deviation_ddof") == 1, "Calibration must use sample standard deviation (ddof=1).")
    require(protocol.get("holdout_used_for_calibration") is False, "Holdout was used for safety-stock calibration.")
    require(protocol.get("units") == "demand units per 7-day lead-time block", "Unexpected calibration units.")
    require("max(0, mean weekly signed underforecast)" in protocol.get("method", ""), "Safety-stock formula is not recorded correctly.")

    stats = summary.get("lead_time_error_calibration_statistics", {})
    require(np.isclose(stats.get("mean_of_series_mean_errors", np.nan), calibration["mean_signed_weekly_error"].mean(), atol=TOLERANCE, rtol=1e-8), "Calibration mean summary does not match CSV.")
    require(np.isclose(stats.get("mean_of_series_sample_std", np.nan), calibration["sample_std_signed_weekly_error"].mean(), atol=TOLERANCE, rtol=1e-8), "Calibration standard-deviation summary does not match CSV.")

    print("   Passed: 30,490 unique series with finite weekly error components.")
    print("   Passed: seven-day units, sample standard deviation, and holdout exclusion.")


def check_experiment_protocol(summary):
    print("\n7. Checking experiment protocol and assumptions...")

    require(
        summary.get("status") == "completed",
        "Optimization summary status is not completed.",
    )

    require(
        summary.get("optimization_algorithm") == "NSGA-II",
        "Optimization algorithm is not recorded as NSGA-II.",
    )

    require(
        summary.get("random_seed") is not None,
        "Random seed is not recorded.",
    )

    require(
        summary["holdout_protocol"]["days"] == "d_1886-d_1913",
        "Unexpected holdout date range.",
    )

    require(
        summary["validation_protocol"]["days"] == "d_1858-d_1885",
        "Unexpected validation date range.",
    )

    calibration = summary["lead_time_safety_stock_calibration"]
    require(calibration["holdout_used_for_calibration"] is False, "Holdout calibration exclusion is not recorded.")
    require(calibration["standard_deviation_ddof"] == 1, "Unexpected lead-time error standard deviation convention.")

    assumptions = summary["inventory_assumptions"]

    require(
        assumptions["inventory_and_cost_data_are_synthetic"] is True,
        "Synthetic inventory/cost assumption is not disclosed.",
    )

    require(
        assumptions["lead_time_days"] == 7,
        "Unexpected lead-time assumption.",
    )

    require(
        assumptions["review_period_days"] == 7,
        "Unexpected review-period assumption.",
    )

    require(
        assumptions["protection_period_days"] == 14,
        "Unexpected protection-period assumption.",
    )

    print("   Passed: optimization protocol and limitations.")


def main():
    print("\n" + "=" * 68)
    print("OPTIMIZATION OUTPUT VERIFICATION")
    print("=" * 68)

    check_required_files()

    all_candidates = pd.read_csv(ALL_CANDIDATES_FILE)
    pareto = pd.read_csv(PARETO_FILE)
    selected = load_json(SELECTED_FILE)
    holdout = pd.read_csv(HOLDOUT_FILE)
    summary = load_json(SUMMARY_FILE)
    calibration = pd.read_csv(CALIBRATION_FILE)

    check_candidate_bounds(all_candidates, pareto)
    check_pareto_non_dominance(pareto)
    check_selected_policy(selected, pareto, summary)
    check_holdout_metrics(holdout, summary, selected)
    check_lead_time_calibration(calibration, summary)
    check_experiment_protocol(summary)

    require(
        summary.get("total_unique_candidates_evaluated") == len(all_candidates),
        "Summary candidate count does not match the candidate CSV.",
    )
    require(
        summary.get("pareto_solution_count") == len(pareto),
        "Summary Pareto count does not match the Pareto CSV.",
    )

    print("\n" + "=" * 68)
    print("ALL OPTIMIZATION OUTPUT CHECKS PASSED")
    print("=" * 68)


if __name__ == "__main__":
    main()
