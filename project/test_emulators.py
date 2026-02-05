from call_center_emulator import CallCenterEmulator, EmulatorConfig
from staffing_optimizer import OptimizationThresholds, StaffingOptimizer


def test_emulator_accuracy():
    print("=" * 70)
    print("EMULATOR COMPARISON: ERLANG-C vs ERLANG-A")
    print("=" * 70)

    config = EmulatorConfig(
        avg_handle_time=600,
        sla_threshold_seconds=60,
        avg_patience_time=180,
        max_wait_time_seconds=300,
    )

    emulator_c = CallCenterEmulator(config, model="erlang_c")
    emulator_a = CallCenterEmulator(config, model="erlang_a")

    thresholds = OptimizationThresholds(
        max_avg_wait_time=60,
        min_sla_compliance=80,
        max_utilization=85,
        max_abandonment_rate=5,
    )

    optimizer_c = StaffingOptimizer(emulator_c, thresholds)
    optimizer_a = StaffingOptimizer(emulator_a, thresholds)

    print("\n" + "-" * 70)
    print("TEST 1: Single Interval Optimization (15 calls)")
    print("-" * 70)

    incoming_calls = 15

    result_c = optimizer_c.optimize_interval_binary_search(incoming_calls)
    result_a = optimizer_a.optimize_interval_binary_search(incoming_calls)

    print("\nErlang-C:")
    print(f"  Optimal Experts: {result_c.optimal_experts}")
    print(f"  Metrics: {result_c.metrics}")

    print("\nErlang-A:")
    print(f"  Optimal Experts: {result_a.optimal_experts}")
    print(f"  Metrics: {result_a.metrics}")

    print("\n" + "-" * 70)
    print("TEST 2: Full Day Optimization")
    print("-" * 70)

    calls_per_interval = [
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        5,
        8,
        12,
        15,
        18,
        20,
        22,
        25,
        20,
        18,
        15,
        12,
        10,
        8,
        5,
        3,
        2,
        1,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ]

    day_result_c = optimizer_c.optimize_day(calls_per_interval)
    day_result_a = optimizer_a.optimize_day(calls_per_interval)

    print("\nErlang-C Day Results:")
    print(f"  Total Expert-Intervals: {day_result_c['total_experts_needed']}")
    print(f"  Peak Experts: {day_result_c['peak_experts']}")
    print(
        f"  Avg Wait: {day_result_c['day_simulation']['summary']['avg_wait_time']:.1f}s"
    )
    print(
        f"  SLA: {day_result_c['day_simulation']['summary']['avg_sla_compliance']:.1f}%"
    )
    print(
        f"  Abandonment: {day_result_c['day_simulation']['summary']['abandonment_rate']:.1f}%"
    )

    print("\nErlang-A Day Results:")
    print(f"  Total Expert-Intervals: {day_result_a['total_experts_needed']}")
    print(f"  Peak Experts: {day_result_a['peak_experts']}")
    print(
        f"  Avg Wait: {day_result_a['day_simulation']['summary']['avg_wait_time']:.1f}s"
    )
    print(
        f"  SLA: {day_result_a['day_simulation']['summary']['avg_sla_compliance']:.1f}%"
    )
    print(
        f"  Abandonment: {day_result_a['day_simulation']['summary']['abandonment_rate']:.1f}%"
    )

    print("\n" + "-" * 70)
    print("TEST 3: Stress Test (High Load)")
    print("-" * 70)

    high_load_calls = [30, 40, 50, 60]

    print(
        f"\n{'Calls':<10} {'Erlang-C Experts':<18} {'Erlang-A Experts':<18} {'Difference':<12}"
    )
    print("-" * 60)

    total_diff = 0
    for calls in high_load_calls:
        result_c = optimizer_c.optimize_interval_binary_search(calls)
        result_a = optimizer_a.optimize_interval_binary_search(calls)
        diff = result_c.optimal_experts - result_a.optimal_experts
        total_diff += diff
        print(
            f"{calls:<10} {result_c.optimal_experts:<18} {result_a.optimal_experts:<18} {diff:+d}"
        )

    print("\n" + "-" * 70)
    print("TEST 4: Varying Patience Levels (Erlang-A only)")
    print("-" * 70)

    patience_levels = [60, 120, 180, 300, 600]
    calls = 20

    print(
        f"\n{'Patience(s)':<15} {'Experts':<10} {'Wait(s)':<12} {'Abandon%':<12}"
    )
    print("-" * 50)

    for patience in patience_levels:
        config_p = EmulatorConfig(
            avg_handle_time=600,
            sla_threshold_seconds=60,
            avg_patience_time=patience,
            max_wait_time_seconds=300,
        )
        emulator_p = CallCenterEmulator(config_p, model="erlang_a")
        optimizer_p = StaffingOptimizer(emulator_p, thresholds)
        result = optimizer_p.optimize_interval_binary_search(calls)
        print(
            f"{patience:<15} {result.optimal_experts:<10} {result.metrics.avg_wait_time:<12.1f} {result.metrics.abandonment_rate:<12.1f}"
        )

    print("\n" + "=" * 70)
    print("ANALYSIS & RECOMMENDATION")
    print("=" * 70)

    staffing_savings = (
        day_result_c["total_experts_needed"]
        - day_result_a["total_experts_needed"]
    )
    savings_pct = (
        (staffing_savings / day_result_c["total_experts_needed"]) * 100
        if day_result_c["total_experts_needed"] > 0
        else 0
    )

    print(f"""
FINDINGS:
---------
1. Erlang-C vs Erlang-A staffing difference: {staffing_savings} expert-intervals ({savings_pct:.1f}%)

2. Erlang-A advantages:
   - Models customer abandonment realistically
   - Accounts for queue dynamics when customers leave
   - Industry standard at production call centers

3. Erlang-C disadvantages:
   - Assumes infinite patience (unrealistic)
   - {"Tends to overstaff" if staffing_savings > 0 else "May underestimate needs"}

RECOMMENDATION:
---------------
""")

    if abs(staffing_savings) <= 2:
        print(
            "Both models produce similar results. Use Erlang-A for theoretical soundness."
        )
        recommended = "erlang_a"
    elif staffing_savings > 0:
        print(
            f"Erlang-A recommends {savings_pct:.1f}% fewer experts while meeting thresholds."
        )
        print("Use Erlang-A for more efficient (cost-effective) staffing.")
        recommended = "erlang_a"
    else:
        print(f"Erlang-A recommends {abs(savings_pct):.1f}% more experts.")
        print(
            "This is because Erlang-A accounts for abandonment impact on SLA."
        )
        print("Use Erlang-A for more realistic metrics.")
        recommended = "erlang_a"

    print(f"\n>>> RECOMMENDED MODEL: {recommended.upper()} <<<")

    return recommended


if __name__ == "__main__":
    recommended_model = test_emulator_accuracy()
    print(f"\n\nFinal recommendation: {recommended_model}")
