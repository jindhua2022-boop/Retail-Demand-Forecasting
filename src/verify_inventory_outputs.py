
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INVENTORY_DIR = PROJECT_ROOT / "results" / "inventory"

SUMMARY_FILE = INVENTORY_DIR / "inventory_simulation_summary.json"
DAILY_FILE = INVENTORY_DIR / "inventory_daily_trace.csv"
SERIES_FILE = INVENTORY_DIR / "inventory_series_metrics.csv"

EXPECTED_POLICIES = 3
EXPECTED_SERIES_PER_POLICY = 30_490

HOLDOUT_START_DAY = 1886
HOLDOUT_END_DAY = 1913
EXPECTED_DAYS = list(range(HOLDOUT_START_DAY, HOLDOUT_END_DAY + 1))

# Orders are placed only at the beginning of each 7-day review period.
REVIEW_DAYS = {1886, 1893, 1900, 1907}

TOLERANCE = 1e-5

DAILY_REQUIRED_COLUMNS = {
    "policy",
    "holdout_day",
    "demand",
    "fulfilled_demand",
    "unmet_demand",
    "end_of_day_on_hand_inventory",
    "outstanding_orders",
    "end_of_day_inventory_position",
    "arrivals",
    "orders_placed",
    "holding_cost",
    "shortage_cost",
    "total_cost",
}

SERIES_REQUIRED_COLUMNS = {
    "series_id",
    "policy",
    "total_demand",
    "fulfilled_demand",
    "unmet_demand",
    "holding_cost",
    "shortage_cost",
    "total_cost",
    "units_ordered",
    "units_received_during_simulation",
    "outstanding_orders_at_end",
    "ending_on_hand_inventory",
    "ending_inventory_position",
    "fill_rate",
}

DAILY_NUMERIC_COLUMNS = DAILY_REQUIRED_COLUMNS - {"policy"}

SERIES_NUMERIC_COLUMNS = SERIES_REQUIRED_COLUMNS - {
    "series_id",
    "policy",
}


# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------

def fail(message):
    raise AssertionError(message)


def check_close(actual, expected, description):
    actual_array = np.asarray(actual, dtype=np.float64)
    expected_array = np.asarray(expected, dtype=np.float64)

    if actual_array.shape != expected_array.shape:
        fail(
            f"{description} failed: shape mismatch. "
            f"Actual={actual_array.shape}, "
            f"Expected={expected_array.shape}"
        )

    if not np.all(np.isfinite(actual_array)):
        fail(f"{description} failed: actual values contain NaN or infinity.")

    if not np.all(np.isfinite(expected_array)):
        fail(f"{description} failed: expected values contain NaN or infinity.")

    if not np.allclose(
        actual_array,
        expected_array,
        rtol=TOLERANCE,
        atol=TOLERANCE,
    ):
        difference = np.abs(actual_array - expected_array)
        fail(
            f"{description} failed. "
            f"Maximum absolute difference={difference.max():.10f}"
        )


def check_nonnegative(data, columns, description):
    for column in columns:
        values = data[column].to_numpy(dtype=np.float64)

        if not np.all(np.isfinite(values)):
            fail(f"{description}: {column} contains NaN or infinity.")

        if np.any(values < -TOLERANCE):
            fail(f"{description}: {column} contains negative values.")


def check_required_columns(data, required, description):
    missing = required - set(data.columns)

    if missing:
        fail(
            f"{description} is missing required columns: "
            f"{sorted(missing)}"
        )


def get_policy_summaries(summary):
    policies = summary.get("policies")

    if not isinstance(policies, list):
        fail("JSON summary must contain a 'policies' list.")

    if len(policies) != EXPECTED_POLICIES:
        fail(
            f"Expected {EXPECTED_POLICIES} policy summaries, "
            f"but found {len(policies)}."
        )

    result = {}

    for item in policies:
        if not isinstance(item, dict) or "policy" not in item:
            fail("Every policy summary must be a dictionary with a 'policy' key.")

        policy_name = item["policy"]

        if policy_name in result:
            fail(f"Duplicate policy in JSON summary: {policy_name}")

        result[policy_name] = item

    return result


def check_summary_value(policy_summary, key, actual, policy_name):
    if key not in policy_summary:
        fail(
            f"{policy_name}: JSON policy summary is missing '{key}'."
        )

    check_close(
        actual,
        policy_summary[key],
        f"{policy_name}: JSON summary field '{key}'",
    )


# ---------------------------------------------------------
# LOAD ARTIFACTS
# ---------------------------------------------------------

def load_artifacts():
    print("Loading inventory simulation artifacts...")

    for file_path in [SUMMARY_FILE, DAILY_FILE, SERIES_FILE]:
        if not file_path.exists():
            fail(f"Required artifact not found: {file_path}")

    with open(SUMMARY_FILE, "r", encoding="utf-8") as file:
        summary = json.load(file)

    daily = pd.read_csv(DAILY_FILE)
    series = pd.read_csv(SERIES_FILE)

    check_required_columns(
        daily,
        DAILY_REQUIRED_COLUMNS,
        "Daily inventory trace",
    )

    check_required_columns(
        series,
        SERIES_REQUIRED_COLUMNS,
        "Per-series inventory metrics",
    )

    for column in DAILY_NUMERIC_COLUMNS:
        daily[column] = pd.to_numeric(daily[column], errors="raise")

    for column in SERIES_NUMERIC_COLUMNS:
        series[column] = pd.to_numeric(series[column], errors="raise")

    if daily["policy"].isna().any():
        fail("Daily trace contains missing policy names.")

    if series["policy"].isna().any():
        fail("Per-series metrics contain missing policy names.")

    if series["series_id"].isna().any():
        fail("Per-series metrics contain missing series IDs.")

    print(f"Policies found: {daily['policy'].nunique()}")
    print(f"Daily records: {len(daily):,}")
    print(f"Per-series records: {len(series):,}")

    return summary, daily, series


# ---------------------------------------------------------
# INITIAL ARTIFACT VALIDATION
# ---------------------------------------------------------

def validate_artifacts(summary, daily, series, policy_summaries):
    daily_policies = set(daily["policy"].unique())
    series_policies = set(series["policy"].unique())
    summary_policies = set(policy_summaries.keys())

    if daily_policies != summary_policies:
        fail(
            "Policy names differ between daily trace and JSON summary. "
            f"Daily={sorted(daily_policies)}, "
            f"JSON={sorted(summary_policies)}"
        )

    if series_policies != summary_policies:
        fail(
            "Policy names differ between per-series metrics and JSON summary. "
            f"Series={sorted(series_policies)}, "
            f"JSON={sorted(summary_policies)}"
        )

    if len(daily_policies) != EXPECTED_POLICIES:
        fail(f"Expected {EXPECTED_POLICIES} policies in daily trace.")

    if daily.duplicated(["policy", "holdout_day"]).any():
        fail("Duplicate policy/day records found in daily trace.")

    if series.duplicated(["policy", "series_id"]).any():
        fail("Duplicate policy/series records found in per-series metrics.")

    check_nonnegative(
        daily,
        DAILY_NUMERIC_COLUMNS,
        "Daily inventory trace",
    )

    check_nonnegative(
        series,
        SERIES_NUMERIC_COLUMNS,
        "Per-series inventory metrics",
    )

    for policy_name in sorted(summary_policies):
        policy_daily = daily[daily["policy"] == policy_name]
        policy_series = series[series["policy"] == policy_name]

        actual_days = sorted(
            policy_daily["holdout_day"].astype(int).tolist()
        )

        if actual_days != EXPECTED_DAYS:
            fail(
                f"{policy_name}: expected holdout days "
                f"{HOLDOUT_START_DAY}-{HOLDOUT_END_DAY}, "
                f"but found {actual_days}."
            )

        if len(policy_series) != EXPECTED_SERIES_PER_POLICY:
            fail(
                f"{policy_name}: expected "
                f"{EXPECTED_SERIES_PER_POLICY:,} series, "
                f"but found {len(policy_series):,}."
            )

        if policy_series["series_id"].nunique() != EXPECTED_SERIES_PER_POLICY:
            fail(
                f"{policy_name}: incorrect number of unique series IDs."
            )

    print("Initial artifact checks passed.")


# ---------------------------------------------------------
# DAILY INVENTORY TRACE CHECKS
# ---------------------------------------------------------

def validate_daily_trace(daily, policy_summaries):
    print("\n1. Checking daily inventory traces...")

    daily_sum_fields = [
        "demand",
        "fulfilled_demand",
        "unmet_demand",
        "arrivals",
        "orders_placed",
        "holding_cost",
        "shortage_cost",
        "total_cost",
    ]

    for policy_name, policy_summary in policy_summaries.items():
        data = (
            daily[daily["policy"] == policy_name]
            .sort_values("holdout_day")
            .reset_index(drop=True)
        )

        days = data["holdout_day"].astype(int).to_numpy()

        # Demand accounting.
        check_close(
            data["demand"].to_numpy(),
            (
                data["fulfilled_demand"]
                + data["unmet_demand"]
            ).to_numpy(),
            f"{policy_name}: daily demand accounting",
        )

        # Cost accounting.
        check_close(
            data["total_cost"].to_numpy(),
            (
                data["holding_cost"]
                + data["shortage_cost"]
            ).to_numpy(),
            f"{policy_name}: daily cost accounting",
        )

        # Inventory position accounting.
        check_close(
            data["end_of_day_inventory_position"].to_numpy(),
            (
                data["end_of_day_on_hand_inventory"]
                + data["outstanding_orders"]
            ).to_numpy(),
            f"{policy_name}: daily inventory position",
        )

        # Orders should be zero on days without a review.
        non_review_mask = ~np.isin(days, list(REVIEW_DAYS))

        non_review_orders = data.loc[
            non_review_mask,
            "orders_placed",
        ].to_numpy()

        check_close(
            non_review_orders,
            np.zeros_like(non_review_orders),
            f"{policy_name}: orders on non-review days",
        )

        # Orders may only be placed on the four review days.
        review_mask = np.isin(days, list(REVIEW_DAYS))

        if not np.all(np.isin(days[review_mask], list(REVIEW_DAYS))):
            fail(f"{policy_name}: invalid review-day records.")

        # Compare daily aggregate values with the JSON summary.
        json_field_mapping = {
            "demand": "total_demand",
            "fulfilled_demand": "fulfilled_demand",
            "unmet_demand": "unmet_demand",
            "arrivals": "units_received_during_simulation",
            "orders_placed": "units_ordered",
            "holding_cost": "holding_cost",
            "shortage_cost": "shortage_cost",
            "total_cost": "total_cost",
        }

        for field in daily_sum_fields:
            json_field = json_field_mapping[field]

            check_summary_value(
                policy_summary,
                json_field,
                data[field].sum(),
                policy_name,
            )

        print(f"  Passed: {policy_name}")

    print("Daily inventory trace checks passed.")

# ---------------------------------------------------------
# PER-SERIES ACCOUNTING CHECKS
# ---------------------------------------------------------

def validate_series_metrics(series, policy_summaries):
    print("\n2. Checking per-series inventory metrics...")

    series_sum_fields = [
        "total_demand",
        "fulfilled_demand",
        "unmet_demand",
        "holding_cost",
        "shortage_cost",
        "total_cost",
        "units_ordered",
        "units_received_during_simulation",
        "outstanding_orders_at_end",
        "ending_on_hand_inventory",
        "ending_inventory_position",
    ]

    for policy_name, policy_summary in policy_summaries.items():
        data = series[series["policy"] == policy_name].copy()

        # Demand accounting.
        check_close(
            data["total_demand"].to_numpy(),
            (
                data["fulfilled_demand"]
                + data["unmet_demand"]
            ).to_numpy(),
            f"{policy_name}: per-series demand accounting",
        )

        # Cost accounting.
        check_close(
            data["total_cost"].to_numpy(),
            (
                data["holding_cost"]
                + data["shortage_cost"]
            ).to_numpy(),
            f"{policy_name}: per-series cost accounting",
        )

        # Order accounting.
        check_close(
            data["units_ordered"].to_numpy(),
            (
                data["units_received_during_simulation"]
                + data["outstanding_orders_at_end"]
            ).to_numpy(),
            f"{policy_name}: ordered = received + outstanding",
        )

        # Ending inventory position accounting.
        check_close(
            data["ending_inventory_position"].to_numpy(),
            (
                data["ending_on_hand_inventory"]
                + data["outstanding_orders_at_end"]
            ).to_numpy(),
            f"{policy_name}: ending inventory position",
        )

        # Per-series fill rate.
        expected_fill_rate = np.divide(
            data["fulfilled_demand"].to_numpy(dtype=np.float64),
            data["total_demand"].to_numpy(dtype=np.float64),
            out=np.ones(len(data), dtype=np.float64),
            where=data["total_demand"].to_numpy(dtype=np.float64) > 0,
        )

        check_close(
            data["fill_rate"].to_numpy(),
            expected_fill_rate,
            f"{policy_name}: per-series fill rate",
        )

        # Compare all per-series aggregates with JSON summary.
        for field in series_sum_fields:
            check_summary_value(
                policy_summary,
                field,
                data[field].sum(),
                policy_name,
            )

        # Weighted fill rate must use total fulfilled / total demand.
        total_demand = data["total_demand"].sum()
        fulfilled_demand = data["fulfilled_demand"].sum()

        expected_weighted_fill_rate = (
            fulfilled_demand / total_demand
            if total_demand > 0
            else 1.0
        )

        check_summary_value(
            policy_summary,
            "fill_rate",
            expected_weighted_fill_rate,
            policy_name,
        )

        print(f"  Passed: {policy_name}")

    print("Per-series inventory checks passed.")


# ---------------------------------------------------------
# DAILY VS PER-SERIES RECONCILIATION
# ---------------------------------------------------------

def validate_daily_series_reconciliation(daily, series, policy_summaries):
    print("\n3. Reconciling daily and per-series totals...")

    daily_to_series = {
        "demand": "total_demand",
        "fulfilled_demand": "fulfilled_demand",
        "unmet_demand": "unmet_demand",
        "holding_cost": "holding_cost",
        "shortage_cost": "shortage_cost",
        "total_cost": "total_cost",
        "orders_placed": "units_ordered",
        "arrivals": "units_received_during_simulation",
    }

    for policy_name in policy_summaries:
        daily_data = daily[daily["policy"] == policy_name]
        series_data = series[series["policy"] == policy_name]

        for daily_field, series_field in daily_to_series.items():
            check_close(
                daily_data[daily_field].sum(),
                series_data[series_field].sum(),
                (
                    f"{policy_name}: daily vs per-series "
                    f"{daily_field}"
                ),
            )

        # The final daily inventory state must match per-series totals.
        final_day = (
            daily_data.sort_values("holdout_day").iloc[-1]
        )

        check_close(
            final_day["end_of_day_on_hand_inventory"],
            series_data["ending_on_hand_inventory"].sum(),
            f"{policy_name}: final on-hand inventory",
        )

        check_close(
            final_day["outstanding_orders"],
            series_data["outstanding_orders_at_end"].sum(),
            f"{policy_name}: final outstanding orders",
        )

        check_close(
            final_day["end_of_day_inventory_position"],
            series_data["ending_inventory_position"].sum(),
            f"{policy_name}: final inventory position",
        )

        print(f"  Passed: {policy_name}")

    print("Daily and per-series reconciliation passed.")


# ---------------------------------------------------------
# JSON ACCOUNTING FLAGS
# ---------------------------------------------------------

def validate_json_accounting_flags(summary, policy_summaries):
    print("\n4. Checking JSON accounting flags...")

    accounting_checks = summary.get("accounting_checks")

    if accounting_checks is None:
        fail("JSON summary is missing 'accounting_checks'.")

    required_flags = {
        "orders_equal_received_plus_outstanding",
        "ending_inventory_position_equals_on_hand_plus_outstanding",
    }

    # Support either a single global dictionary or policy-specific flags.
    if isinstance(accounting_checks, dict):
        if required_flags.issubset(accounting_checks.keys()):
            for flag in required_flags:
                if accounting_checks[flag] is not True:
                    fail(f"JSON accounting flag is not true: {flag}")
        else:
            for policy_name in policy_summaries:
                if policy_name not in accounting_checks:
                    fail(
                        f"Missing accounting checks for {policy_name}."
                    )

                policy_flags = accounting_checks[policy_name]

                if not isinstance(policy_flags, dict):
                    fail(
                        f"Accounting checks for {policy_name} "
                        "must be a dictionary."
                    )

                for flag in required_flags:
                    if policy_flags.get(flag) is not True:
                        fail(
                            f"{policy_name}: accounting flag is not true: "
                            f"{flag}"
                        )

    elif isinstance(accounting_checks, list):
        flags_by_policy = {}

        for item in accounting_checks:
            if isinstance(item, dict) and "policy" in item:
                flags_by_policy[item["policy"]] = item

        for policy_name in policy_summaries:
            if policy_name not in flags_by_policy:
                fail(
                    f"Missing accounting flags for {policy_name}."
                )

            for flag in required_flags:
                if flags_by_policy[policy_name].get(flag) is not True:
                    fail(
                        f"{policy_name}: accounting flag is not true: "
                        f"{flag}"
                    )
    else:
        fail("Unsupported JSON 'accounting_checks' structure.")

    print("JSON accounting flags passed.")


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():
    print("=" * 65)
    print("INVENTORY SIMULATION OUTPUT VERIFICATION")
    print("=" * 65)

    summary, daily, series = load_artifacts()

    policy_summaries = get_policy_summaries(summary)

    validate_artifacts(
        summary,
        daily,
        series,
        policy_summaries,
    )

    validate_daily_trace(
        daily,
        policy_summaries,
    )

    validate_series_metrics(
        series,
        policy_summaries,
    )

    validate_daily_series_reconciliation(
        daily,
        series,
        policy_summaries,
    )

    validate_json_accounting_flags(
        summary,
        policy_summaries,
    )

    print("\n" + "=" * 65)
    print("ALL INVENTORY OUTPUT CHECKS PASSED")
    print("=" * 65)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\n" + "!" * 65)
        print("INVENTORY OUTPUT VERIFICATION FAILED")
        print(f"Reason: {error}")
        print("!" * 65)
        sys.exit(1)
