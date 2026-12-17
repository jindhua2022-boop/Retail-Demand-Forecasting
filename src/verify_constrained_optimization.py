"""Verification for results/optimization_balanced.

Run from project root:
    python -m src.verify_constrained_optimization
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .config import RESULTS_DIR

OUT = Path(RESULTS_DIR) / "optimization_balanced"
TOL = 1e-5
TARGETS = (0.85, 0.90, 0.95)

def req(ok, msg):
    if not ok:
        raise AssertionError(msg)

def main():
    required = [
        "balanced_all_candidates.csv",
        "balanced_feasible_pareto_fronts.csv",
        "balanced_lead_time_buffer_calibration.csv",
        "balanced_holdout_metrics.csv",
        "balanced_optimization_summary.json",
    ]
    for name in required:
        p = OUT / name
        req(p.exists() and p.stat().st_size > 0, f"Missing/empty: {name}")
    candidates = pd.read_csv(OUT / required[0])
    pareto = pd.read_csv(OUT / required[1])
    calibration = pd.read_csv(OUT / required[2])
    hold = pd.read_csv(OUT / required[3])
    summary = json.loads((OUT / required[4]).read_text(encoding="utf-8"))

    cols = ["forecast_weight", "lead_time_error_multiplier",
            "validation_total_cost", "validation_fill_rate",
            "service_shortfall", "objective_cost",
            "objective_negative_fill_rate"]
    req(set(cols).issubset(candidates.columns), "Candidate columns missing.")
    req(np.isfinite(candidates[cols].to_numpy(float)).all(), "Non-finite candidates.")
    req(candidates.forecast_weight.between(0, 1).all(), "Forecast weight out of bounds.")
    req(candidates.lead_time_error_multiplier.between(0, 3).all(), "Multiplier out of bounds.")
    req((candidates.validation_total_cost >= 0).all(), "Negative costs.")
    req(candidates.validation_fill_rate.between(0, 1).all(), "Invalid fill rates.")
    req(np.allclose(candidates.service_shortfall,
                    np.maximum(candidates.minimum_fill_rate_target-candidates.validation_fill_rate, 0),
                    atol=1e-8), "Service shortfall mismatch.")
    req((candidates.feasible == (candidates.service_shortfall <= 1e-12)).all(),
        "Feasibility flags inconsistent.")

    req(len(calibration) == 30490, "Expected 30,490 calibration series.")
    cal_cols = ["mean_signed_weekly_error", "sample_std_signed_weekly_error",
                "positive_mean_underforecast"]
    req(np.isfinite(calibration[cal_cols].to_numpy(float)).all(), "Invalid calibration values.")
    req((calibration.sample_std_signed_weekly_error >= 0).all(), "Negative sample std.")

    req(summary["validation_protocol"]["holdout_used_for_search"] is False,
        "Holdout must not be used for search.")
    req(summary["holdout_protocol"]["days"] == "d_1886-d_1913", "Unexpected holdout.")
    req(summary["validation_protocol"]["days"] == "d_1858-d_1885", "Unexpected validation.")
    req(summary["safety_stock_calibration"]["holdout_used"] is False,
        "Holdout used for calibration.")
    req(summary["safety_stock_calibration"]["observations_per_series"] == 4,
        "Unexpected calibration sample count.")

    for t in TARGETS:
        key = str(int(round(t*100)))
        result = summary["target_results"][key]
        subset = candidates[candidates.minimum_fill_rate_target == t]
        req(len(subset) > 0, f"No candidate records for {key}% target.")
        if result["status"] == "feasible":
            selected = result["selected_policy"]
            req(selected["validation_fill_rate"] + 1e-10 >= t,
                f"Selected policy violates {key}% validation target.")
            req(0 <= selected["forecast_weight"] <= 1, "Selected alpha out of bounds.")
            req(0 <= selected["lead_time_error_multiplier"] <= 3, "Selected k out of bounds.")
            row = hold[hold.policy == f"Constrained NSGA-II ({key}% target)"]
            req(len(row) == 1, f"Missing unique holdout row for {key}% target.")
            req(np.isclose(row.iloc[0].forecast_weight, selected["forecast_weight"], atol=1e-7),
                "Holdout alpha mismatch.")
            req(np.isclose(row.iloc[0].lead_time_error_multiplier,
                           selected["lead_time_error_multiplier"], atol=1e-7),
                "Holdout multiplier mismatch.")
        else:
            req(result["selected_policy"] is None, "Infeasible target must not have selected policy.")
            req(not (hold.policy == f"Constrained NSGA-II ({key}% target)").any(),
                "Infeasible target unexpectedly has holdout policy.")

    numeric = ["total_demand", "fulfilled_demand", "unmet_demand", "fill_rate",
               "holding_cost", "shortage_cost", "total_cost", "units_ordered",
               "units_received", "outstanding_orders", "ending_on_hand",
               "ending_inventory_position"]
    req(np.isfinite(hold[numeric].to_numpy(float)).all(), "Non-finite holdout metrics.")
    req((hold[numeric] >= -TOL).all().all(), "Negative holdout metric.")
    req(np.allclose(hold.total_cost, hold.holding_cost+hold.shortage_cost, atol=TOL, rtol=1e-8),
        "Cost accounting mismatch.")
    req(np.allclose(hold.total_demand, hold.fulfilled_demand+hold.unmet_demand, atol=TOL, rtol=1e-8),
        "Demand accounting mismatch.")
    req(np.allclose(hold.fill_rate, hold.fulfilled_demand/hold.total_demand, atol=TOL, rtol=1e-8),
        "Fill-rate mismatch.")
    req(np.allclose(hold.units_ordered, hold.units_received+hold.outstanding_orders, atol=TOL, rtol=1e-8),
        "Order accounting mismatch.")
    req(np.allclose(hold.ending_inventory_position, hold.ending_on_hand+hold.outstanding_orders, atol=TOL, rtol=1e-8),
        "Ending inventory accounting mismatch.")

    # Check non-dominance within each feasible target-specific front.
    for t in TARGETS:
        front = pareto[pareto.minimum_fill_rate_target == t]
        if len(front) > 1:
            obj = front[["objective_cost", "objective_negative_fill_rate"]].to_numpy(float)
            for i in range(len(obj)):
                for j in range(len(obj)):
                    if i != j:
                        no_worse = np.all(obj[j] <= obj[i] + 1e-10)
                        better = np.any(obj[j] < obj[i] - 1e-10)
                        req(not (no_worse and better), f"Dominated Pareto row at target {t}.")
    print("ALL CONSTRAINED OPTIMIZATION CHECKS PASSED")

if __name__ == "__main__":
    main()
