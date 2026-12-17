"""
Balanced, service-constrained NSGA-II inventory optimization.

Run from project root:
    python -m src.constrained_optimization

This module reuses the verified data loading, inventory simulation, and
variation operators from src.optimization, but uses constraint-domination:
feasible candidates dominate infeasible candidates; among infeasible
candidates, lower service shortfall is preferred; among feasible
candidates, ordinary cost/fill-rate Pareto dominance applies.

Original optimization artifacts are not overwritten.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from . import optimization as base

TARGETS = (0.85, 0.90, 0.95)
OUTPUT_DIR = Path(base.RESULTS_DIR) / "optimization_balanced"
POPULATION_SIZE = base.POPULATION_SIZE
GENERATIONS = base.GENERATIONS
RANDOM_SEED = base.RANDOM_SEED
TOL = 1e-12

def _dominates_constrained(i, j, objectives, violation):
    vi, vj = violation[i], violation[j]
    fi, fj = vi <= TOL, vj <= TOL
    if fi and not fj:
        return True
    if fj and not fi:
        return False
    if not fi and not fj:
        return vi < vj - TOL
    return bool(np.all(objectives[i] <= objectives[j] + TOL)
                and np.any(objectives[i] < objectives[j] - TOL))

def _fronts(objectives, violation):
    n = len(objectives)
    dominates = [[] for _ in range(n)]
    dominated_by = np.zeros(n, dtype=int)
    fronts = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if _dominates_constrained(p, q, objectives, violation):
                dominates[p].append(q)
            elif _dominates_constrained(q, p, objectives, violation):
                dominated_by[p] += 1
        if dominated_by[p] == 0:
            fronts[0].append(p)
    k = 0
    while k < len(fronts) and fronts[k]:
        nxt = []
        for p in fronts[k]:
            for q in dominates[p]:
                dominated_by[q] -= 1
                if dominated_by[q] == 0:
                    nxt.append(q)
        if nxt:
            fronts.append(nxt)
        k += 1
    return fronts

def _crowding(objectives, front):
    distances = np.zeros(len(front), dtype=np.float64)
    if len(front) <= 2:
        distances[:] = np.inf
        return distances
    vals = objectives[front]
    for j in range(vals.shape[1]):
        order = np.argsort(vals[:, j])
        sorted_vals = vals[order, j]
        distances[order[0]] = np.inf
        distances[order[-1]] = np.inf
        span = sorted_vals[-1] - sorted_vals[0]
        if span <= TOL:
            continue
        for p in range(1, len(front)-1):
            if not np.isinf(distances[order[p]]):
                distances[order[p]] += (
                    sorted_vals[p+1] - sorted_vals[p-1]
                ) / span
    return distances

def _rank_crowding(objectives, violation):
    fronts = _fronts(objectives, violation)
    ranks = np.full(len(objectives), np.iinfo(np.int32).max, dtype=int)
    crowd = np.zeros(len(objectives), dtype=np.float64)
    for rank, front in enumerate(fronts):
        ranks[front] = rank
        cd = _crowding(objectives, front)
        for local, global_i in enumerate(front):
            crowd[global_i] = cd[local]
    return ranks, crowd

def _environmental(pop, obj, violation):
    fronts = _fronts(obj, violation)
    chosen = []
    for front in fronts:
        remaining = POPULATION_SIZE - len(chosen)
        if remaining <= 0:
            break
        if len(front) <= remaining:
            chosen.extend(front)
        else:
            cd = _crowding(obj, front)
            order = np.argsort(-cd)
            chosen.extend([front[i] for i in order[:remaining]])
            break
    ix = np.asarray(chosen, dtype=int)
    return pop[ix], obj[ix], violation[ix]

def _evaluate(pop, data, val_avg, initial, err_mean, err_std):
    obj = base._evaluate_population(
        pop, val_avg, data["validation_actual"],
        data["validation_predictions"], initial, err_mean, err_std
    )
    fill = -obj[:, 1]
    return obj, fill

def _candidate_frame(x, f, target, violation):
    return pd.DataFrame({
        "minimum_fill_rate_target": target,
        "forecast_weight": x[:, 0],
        "lead_time_error_multiplier": x[:, 1],
        "validation_total_cost": f[:, 0],
        "validation_fill_rate": -f[:, 1],
        "service_shortfall": violation,
        "objective_cost": f[:, 0],
        "objective_negative_fill_rate": f[:, 1],
        "feasible": violation <= TOL,
    })

def _choose_balanced(pareto_x, pareto_f):
    # Same normalized ideal-point compromise rule as the original experiment,
    # now applied only to the feasible Pareto set.
    return base._select_pareto_compromise(pareto_x, pareto_f)

def _run_target(target, data, val_avg, val_initial, err_mean, err_std):
    rng = np.random.default_rng(RANDOM_SEED + int(round(target * 1000)))
    lower = np.array([base.FORECAST_WEIGHT_MIN,
                      base.LEAD_TIME_ERROR_MULTIPLIER_MIN])
    upper = np.array([base.FORECAST_WEIGHT_MAX,
                      base.LEAD_TIME_ERROR_MULTIPLIER_MAX])
    pop = rng.uniform(lower, upper, size=(POPULATION_SIZE, 2))
    obj, fill = _evaluate(pop, data, val_avg, val_initial, err_mean, err_std)
    violation = np.maximum(target - fill, 0.0)
    archive_x, archive_f, archive_v = [pop.copy()], [obj.copy()], [violation.copy()]

    for gen in range(1, GENERATIONS + 1):
        ranks, crowd = _rank_crowding(obj, violation)
        offspring = base._make_offspring(pop, ranks, crowd, rng)
        off_obj, off_fill = _evaluate(
            offspring, data, val_avg, val_initial, err_mean, err_std
        )
        off_v = np.maximum(target - off_fill, 0.0)
        archive_x.append(offspring.copy())
        archive_f.append(off_obj.copy())
        archive_v.append(off_v.copy())
        pop, obj, violation = _environmental(
            np.vstack([pop, offspring]),
            np.vstack([obj, off_obj]),
            np.concatenate([violation, off_v]),
        )
        best_feasible = np.any(violation <= TOL)
        best_fill = float(np.max(-obj[:, 1]))
        best_cost = float(np.min(obj[violation <= TOL, 0])) if best_feasible else float("nan")
        print(f"Target {target:.0%} | generation {gen:02d}/{GENERATIONS} | "
              f"feasible={best_feasible} | best feasible cost={best_cost:.2f} | "
              f"best fill={best_fill:.6f}")

    ax = np.vstack(archive_x)
    af = np.vstack(archive_f)
    av = np.concatenate(archive_v)
    ax, af = base._unique_candidates(ax, af)
    # Recompute violations after de-duplication to avoid any alignment ambiguity.
    av = np.maximum(target - (-af[:, 1]), 0.0)
    feasible = av <= TOL
    if not feasible.any():
        return {
            "target": target, "status": "infeasible",
            "all_x": ax, "all_f": af, "all_v": av,
            "pareto_x": np.empty((0, 2)), "pareto_f": np.empty((0, 2)),
            "selected": None, "lowest_cost": None,
        }
    fx, ff = ax[feasible], af[feasible]
    px, pf = base._extract_pareto_front(fx, ff)
    selected_i = _choose_balanced(px, pf)
    selected = {
        "forecast_weight": float(px[selected_i, 0]),
        "lead_time_error_multiplier": float(px[selected_i, 1]),
        "validation_total_cost": float(pf[selected_i, 0]),
        "validation_fill_rate": float(-pf[selected_i, 1]),
        "selection_method": "minimum normalized Euclidean distance to ideal cost-fill-rate point on feasible validation Pareto front",
    }
    min_i = int(np.argmin(ff[:, 0]))
    lowest = {
        "forecast_weight": float(fx[min_i, 0]),
        "lead_time_error_multiplier": float(fx[min_i, 1]),
        "validation_total_cost": float(ff[min_i, 0]),
        "validation_fill_rate": float(-ff[min_i, 1]),
    }
    return {
        "target": target, "status": "feasible",
        "all_x": ax, "all_f": af, "all_v": av,
        "pareto_x": px, "pareto_f": pf,
        "selected": selected, "lowest_cost": lowest,
    }

def run_constrained_optimization():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 72)
    print("BALANCED SERVICE-CONSTRAINED NSGA-II INVENTORY OPTIMIZATION")
    print("=" * 72)
    data = base._load_experiment_data()
    val_avg = data["validation_history"].mean(axis=1)
    val_initial = val_avg * base.INITIAL_INVENTORY_DAYS
    err_mean, err_std, weekly_errors = base._derive_lead_time_error_components(
        data["validation_actual_windows"], data["validation_prediction_windows"]
    )
    runs = []
    all_candidates, all_pareto = [], []
    for target in TARGETS:
        result = _run_target(
            target, data, val_avg, val_initial, err_mean, err_std
        )
        runs.append(result)
        all_candidates.append(_candidate_frame(
            result["all_x"], result["all_f"], target, result["all_v"]
        ))
        if len(result["pareto_x"]):
            zeros = np.zeros(len(result["pareto_x"]))
            all_pareto.append(_candidate_frame(
                result["pareto_x"], result["pareto_f"], target, zeros
            ))
    pd.concat(all_candidates, ignore_index=True).to_csv(
        OUTPUT_DIR / "balanced_all_candidates.csv", index=False
    )
    if all_pareto:
        pd.concat(all_pareto, ignore_index=True).to_csv(
            OUTPUT_DIR / "balanced_feasible_pareto_fronts.csv", index=False
        )
    else:
        pd.DataFrame(columns=[
            "minimum_fill_rate_target", "forecast_weight",
            "lead_time_error_multiplier", "validation_total_cost",
            "validation_fill_rate", "service_shortfall",
            "objective_cost", "objective_negative_fill_rate", "feasible"
        ]).to_csv(OUTPUT_DIR / "balanced_feasible_pareto_fronts.csv", index=False)

    # Preserve a transparent record of the validation-derived error buffer.
    pd.DataFrame({
        "series_id": data["series_ids"],
        "mean_signed_weekly_error": err_mean,
        "sample_std_signed_weekly_error": err_std,
        "positive_mean_underforecast": np.maximum(err_mean, 0.0),
    }).to_csv(OUTPUT_DIR / "balanced_lead_time_buffer_calibration.csv", index=False)

    # Holdout is accessed only after each target's selected parameters are frozen.
    hold_hist = data["holdout_history"].astype(np.float32).mean(axis=1).astype(np.float64)
    hold_initial = hold_hist * base.INITIAL_INVENTORY_DAYS
    holdout_rows = []
    for policy in (base.POLICY_BASELINE, base.POLICY_REORDER, base.POLICY_STGNN):
        m = base._simulate_inventory_policy(
            hold_hist, data["holdout_actual"], data["holdout_predictions"],
            hold_initial, err_mean, err_std, policy
        )
        holdout_rows.append(m)
    selected_policies = {}
    for result in runs:
        target = result["target"]
        key = f"{int(round(target*100))}"
        if result["status"] != "feasible":
            selected_policies[key] = {
                "target": target, "status": "infeasible",
                "selected_policy": None, "lowest_cost_feasible_policy": None,
            }
            continue
        selected = result["selected"]
        selected_policies[key] = {
            "target": target, "status": "feasible",
            "selected_policy": selected,
            "lowest_cost_feasible_policy": result["lowest_cost"],
            "feasible_pareto_solution_count": int(len(result["pareto_x"])),
        }
        metrics = base._simulate_inventory_policy(
            hold_hist, data["holdout_actual"], data["holdout_predictions"],
            hold_initial, err_mean, err_std, base.POLICY_OPTIMIZED,
            forecast_weight=selected["forecast_weight"],
            lead_time_error_multiplier=selected["lead_time_error_multiplier"],
        )
        metrics["policy"] = f"Constrained NSGA-II ({key}% target)"
        metrics["minimum_fill_rate_target"] = target
        metrics["forecast_weight"] = selected["forecast_weight"]
        metrics["lead_time_error_multiplier"] = selected["lead_time_error_multiplier"]
        holdout_rows.append(metrics)

    holdout_df = pd.DataFrame(holdout_rows)
    holdout_df.to_csv(OUTPUT_DIR / "balanced_holdout_metrics.csv", index=False)
    summary = {
        "experiment": "Balanced service-constrained NSGA-II inventory optimization",
        "status": "completed",
        "targets": list(TARGETS),
        "algorithm": "NSGA-II with feasibility-first constraint domination",
        "objectives": ["minimize simulated total inventory cost", "maximize simulated fill rate"],
        "decision_variables": {
            "forecast_weight": [base.FORECAST_WEIGHT_MIN, base.FORECAST_WEIGHT_MAX],
            "lead_time_error_multiplier": [base.LEAD_TIME_ERROR_MULTIPLIER_MIN, base.LEAD_TIME_ERROR_MULTIPLIER_MAX],
        },
        "search": {"population_size": POPULATION_SIZE, "generations": GENERATIONS,
                   "seed_by_target": {str(t): RANDOM_SEED + int(round(t*1000)) for t in TARGETS}},
        "validation_protocol": {
            "days": "d_1858-d_1885", "used_for_search": True,
            "also_used_for_checkpoint_selection": True,
            "holdout_used_for_search": False,
        },
        "holdout_protocol": {
            "days": "d_1886-d_1913", "used_for_final_evaluation_only": True,
        },
        "safety_stock_calibration": {
            "weekly_error": "sum(actual 7-day demand) - sum(max(0, ST-GNN 7-day forecast))",
            "buffer": "max(0, mean weekly signed error) + k * sample standard deviation (ddof=1)",
            "observations_per_series": int(base.WINDOW_COUNT),
            "holdout_used": False,
            "limitation": "Only four weekly validation errors per series; heuristic buffer, not a calibrated service-level quantile.",
        },
        "inventory_assumptions": {
            "initial_inventory_days": base.INITIAL_INVENTORY_DAYS,
            "lead_time_days": base.LEAD_TIME_DAYS,
            "review_period_days": base.REVIEW_PERIOD_DAYS,
            "protection_period_days": base.PROTECTION_PERIOD_DAYS,
            "holding_cost_per_unit_day": base.HOLDING_COST_PER_UNIT_DAY,
            "shortage_cost_per_unit": base.SHORTAGE_COST_PER_UNIT,
            "lost_sales": True,
            "inventory_and_cost_data_are_synthetic": True,
        },
        "target_results": selected_policies,
        "holdout_results": holdout_rows,
        "weekly_error_observations": int(weekly_errors.size),
        "limitations": [
            "Inventory quantities, lead time, replenishment and cost parameters are simulated, not observed M5 inventory records.",
            "Validation is reused for checkpoint selection and policy optimization.",
            "The internal holdout is only 28 days.",
            "The lead-time buffer uses four weekly validation errors per series and is not a calibrated quantile.",
            "A validation fill-rate constraint does not guarantee the same holdout fill rate.",
            "The balanced compromise depends on normalized objective ranges and search bounds.",
        ],
    }
    with (OUTPUT_DIR / "balanced_optimization_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    print("\nCompleted. Results:", OUTPUT_DIR)
    for key, value in selected_policies.items():
        if value["status"] == "feasible":
            s = value["selected_policy"]
            print(f"{key}% target: validation fill={s['validation_fill_rate']:.4%}, "
                  f"validation cost={s['validation_total_cost']:.2f}")
        else:
            print(f"{key}% target: NO FEASIBLE VALIDATION POLICY")
    print("\nHoldout comparison:")
    print(holdout_df[["policy", "total_cost", "fill_rate", "holding_cost", "shortage_cost"]].to_string(index=False))

if __name__ == "__main__":
    run_constrained_optimization()
