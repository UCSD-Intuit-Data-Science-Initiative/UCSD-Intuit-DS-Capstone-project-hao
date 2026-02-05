from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
from call_center_emulator import (
    CallCenterEmulator,
    EmulatorConfig,
    EmulatorMetrics,
)


@dataclass
class OptimizationThresholds:
    max_avg_wait_time: float = 60
    min_sla_compliance: float = 80
    max_utilization: float = 85
    max_abandonment_rate: float = 5


@dataclass
class ShiftConstraints:
    min_shift_intervals: int = 8
    max_shift_intervals: int = 18
    min_experts_per_interval: int = 1
    max_experts_per_interval: int = 50
    break_after_intervals: int = 8
    break_duration_intervals: int = 1
    shift_start_intervals: List[int] = field(
        default_factory=lambda: [0, 8, 16, 24, 32]
    )
    max_shift_changes_per_day: int = 10


@dataclass
class OptimizationResult:
    optimal_experts: int
    metrics: EmulatorMetrics
    iterations: int
    search_history: List[Tuple[int, EmulatorMetrics]]

    def __str__(self):
        return (
            f"Optimal Experts: {self.optimal_experts} | "
            f"Iterations: {self.iterations} | "
            f"{self.metrics}"
        )


class StaffingOptimizer:
    def __init__(
        self,
        emulator: CallCenterEmulator = None,
        thresholds: OptimizationThresholds = None,
        shift_constraints: ShiftConstraints = None,
    ):
        self.emulator = emulator or CallCenterEmulator()
        self.thresholds = thresholds or OptimizationThresholds()
        self.shift_constraints = shift_constraints or ShiftConstraints()

    def _metrics_meet_thresholds(self, metrics: EmulatorMetrics) -> bool:
        return metrics.meets_thresholds(
            max_avg_wait=self.thresholds.max_avg_wait_time,
            min_sla=self.thresholds.min_sla_compliance,
            max_utilization=self.thresholds.max_utilization,
            max_abandonment=self.thresholds.max_abandonment_rate,
        )

    def _get_initial_guess(
        self, incoming_calls: int, avg_handle_time: float
    ) -> int:
        interval_seconds = self.emulator.config.interval_duration_seconds
        traffic_intensity = incoming_calls * avg_handle_time / interval_seconds

        initial_guess = int(np.ceil(traffic_intensity * 1.2))
        return max(
            self.shift_constraints.min_experts_per_interval, initial_guess
        )

    def optimize_interval_binary_search(
        self,
        incoming_calls: int,
        avg_handle_time: float = None,
        max_iterations: int = 20,
    ) -> OptimizationResult:
        if avg_handle_time is None:
            avg_handle_time = self.emulator.config.avg_handle_time

        if incoming_calls == 0:
            metrics = self.emulator.simulate_interval(0, 0, avg_handle_time)
            return OptimizationResult(
                optimal_experts=0,
                metrics=metrics,
                iterations=0,
                search_history=[(0, metrics)],
            )

        search_history = []

        interval_seconds = self.emulator.config.interval_duration_seconds
        min_experts = max(
            self.shift_constraints.min_experts_per_interval,
            int(np.ceil(incoming_calls * avg_handle_time / interval_seconds)),
        )
        max_experts = min(
            min_experts * 3, self.shift_constraints.max_experts_per_interval
        )

        metrics = self.emulator.simulate_interval(
            max_experts, incoming_calls, avg_handle_time
        )
        search_history.append((max_experts, metrics))

        while (
            not self._metrics_meet_thresholds(metrics)
            and max_experts < self.shift_constraints.max_experts_per_interval
        ):
            max_experts = min(
                max_experts * 2,
                self.shift_constraints.max_experts_per_interval,
            )
            metrics = self.emulator.simulate_interval(
                max_experts, incoming_calls, avg_handle_time
            )
            search_history.append((max_experts, metrics))

        low = min_experts
        high = max_experts
        best_experts = max_experts
        best_metrics = metrics

        iterations = len(search_history)

        while low <= high and iterations < max_iterations:
            mid = (low + high) // 2
            metrics = self.emulator.simulate_interval(
                mid, incoming_calls, avg_handle_time
            )
            search_history.append((mid, metrics))
            iterations += 1

            if self._metrics_meet_thresholds(metrics):
                best_experts = mid
                best_metrics = metrics
                high = mid - 1
            else:
                low = mid + 1

        return OptimizationResult(
            optimal_experts=best_experts,
            metrics=best_metrics,
            iterations=iterations,
            search_history=search_history,
        )

    def optimize_interval_iterative(
        self,
        incoming_calls: int,
        avg_handle_time: float = None,
        max_iterations: int = 50,
    ) -> OptimizationResult:
        if avg_handle_time is None:
            avg_handle_time = self.emulator.config.avg_handle_time

        if incoming_calls == 0:
            metrics = self.emulator.simulate_interval(0, 0, avg_handle_time)
            return OptimizationResult(
                optimal_experts=0,
                metrics=metrics,
                iterations=0,
                search_history=[(0, metrics)],
            )

        search_history = []
        num_experts = self._get_initial_guess(incoming_calls, avg_handle_time)
        num_experts = min(
            num_experts, self.shift_constraints.max_experts_per_interval
        )

        for iteration in range(max_iterations):
            metrics = self.emulator.simulate_interval(
                num_experts, incoming_calls, avg_handle_time
            )
            search_history.append((num_experts, metrics))

            if self._metrics_meet_thresholds(metrics):
                if (
                    num_experts
                    <= self.shift_constraints.min_experts_per_interval
                ):
                    return OptimizationResult(
                        optimal_experts=num_experts,
                        metrics=metrics,
                        iterations=iteration + 1,
                        search_history=search_history,
                    )

                lower_metrics = self.emulator.simulate_interval(
                    num_experts - 1, incoming_calls, avg_handle_time
                )
                search_history.append((num_experts - 1, lower_metrics))

                if not self._metrics_meet_thresholds(lower_metrics):
                    return OptimizationResult(
                        optimal_experts=num_experts,
                        metrics=metrics,
                        iterations=iteration + 2,
                        search_history=search_history,
                    )
                else:
                    num_experts -= 1
            else:
                num_experts += 1
                if (
                    num_experts
                    > self.shift_constraints.max_experts_per_interval
                ):
                    num_experts = (
                        self.shift_constraints.max_experts_per_interval
                    )
                    break

        return OptimizationResult(
            optimal_experts=num_experts,
            metrics=metrics,
            iterations=max_iterations,
            search_history=search_history,
        )

    def smooth_staffing(
        self, optimal_experts: List[int], max_change: int = 3
    ) -> List[int]:
        smoothed = optimal_experts.copy()

        for i in range(1, len(smoothed)):
            diff = smoothed[i] - smoothed[i - 1]
            if abs(diff) > max_change:
                if diff > 0:
                    smoothed[i] = smoothed[i - 1] + max_change
                else:
                    smoothed[i] = max(
                        smoothed[i - 1] - max_change,
                        self.shift_constraints.min_experts_per_interval,
                    )

        return smoothed

    def apply_shift_constraints(
        self, optimal_experts: List[int], calls_per_interval: List[int]
    ) -> List[int]:
        constrained = optimal_experts.copy()
        sc = self.shift_constraints

        changes = 0
        for i in range(1, len(constrained)):
            if constrained[i] != constrained[i - 1]:
                changes += 1

        if changes > sc.max_shift_changes_per_day:
            block_size = len(constrained) // (sc.max_shift_changes_per_day + 1)
            new_constrained = []
            for i in range(0, len(constrained), block_size):
                block = constrained[i : i + block_size]
                block_max = max(block)
                new_constrained.extend([block_max] * len(block))
            constrained = new_constrained[: len(optimal_experts)]

        for i in range(len(constrained)):
            constrained[i] = max(
                sc.min_experts_per_interval,
                min(sc.max_experts_per_interval, constrained[i]),
            )

        return constrained

    def optimize_day(
        self,
        calls_per_interval: List[int],
        avg_handle_time: float = None,
        method: str = "binary",
        apply_constraints: bool = True,
        smooth: bool = True,
    ) -> dict:
        if avg_handle_time is None:
            avg_handle_time = self.emulator.config.avg_handle_time

        optimize_func = (
            self.optimize_interval_binary_search
            if method == "binary"
            else self.optimize_interval_iterative
        )

        results_per_interval = []
        optimal_experts_per_interval = []
        total_iterations = 0

        for interval_idx, calls in enumerate(calls_per_interval):
            result = optimize_func(calls, avg_handle_time)
            results_per_interval.append(result)
            optimal_experts_per_interval.append(result.optimal_experts)
            total_iterations += result.iterations

        raw_experts = optimal_experts_per_interval.copy()

        if smooth:
            optimal_experts_per_interval = self.smooth_staffing(
                optimal_experts_per_interval
            )

        if apply_constraints:
            optimal_experts_per_interval = self.apply_shift_constraints(
                optimal_experts_per_interval, calls_per_interval
            )

        day_simulation = self.emulator.simulate_day(
            optimal_experts_per_interval, calls_per_interval, avg_handle_time
        )

        return {
            "optimal_experts_per_interval": optimal_experts_per_interval,
            "raw_optimal_experts": raw_experts,
            "interval_results": results_per_interval,
            "day_simulation": day_simulation,
            "total_iterations": total_iterations,
            "total_experts_needed": sum(optimal_experts_per_interval),
            "peak_experts": max(optimal_experts_per_interval)
            if optimal_experts_per_interval
            else 0,
            "total_calls": sum(calls_per_interval),
        }

    def sensitivity_analysis(
        self, incoming_calls: int, avg_handle_time: float = None
    ) -> dict:
        if avg_handle_time is None:
            avg_handle_time = self.emulator.config.avg_handle_time

        base_result = self.optimize_interval_binary_search(
            incoming_calls, avg_handle_time
        )

        sla_levels = [70, 75, 80, 85, 90, 95]
        wait_levels = [30, 45, 60, 90, 120]

        sla_sensitivity = {}
        original_sla = self.thresholds.min_sla_compliance
        for sla in sla_levels:
            self.thresholds.min_sla_compliance = sla
            result = self.optimize_interval_binary_search(
                incoming_calls, avg_handle_time
            )
            sla_sensitivity[sla] = {
                "experts": result.optimal_experts,
                "metrics": result.metrics,
            }
        self.thresholds.min_sla_compliance = original_sla

        wait_sensitivity = {}
        original_wait = self.thresholds.max_avg_wait_time
        for wait in wait_levels:
            self.thresholds.max_avg_wait_time = wait
            result = self.optimize_interval_binary_search(
                incoming_calls, avg_handle_time
            )
            wait_sensitivity[wait] = {
                "experts": result.optimal_experts,
                "metrics": result.metrics,
            }
        self.thresholds.max_avg_wait_time = original_wait

        return {
            "base_optimal": base_result.optimal_experts,
            "base_metrics": base_result.metrics,
            "sla_sensitivity": sla_sensitivity,
            "wait_sensitivity": wait_sensitivity,
        }


def print_day_schedule(optimizer_result: dict, interval_minutes: int = 30):
    print("\n" + "=" * 80)
    print("OPTIMIZED STAFFING SCHEDULE")
    print("=" * 80)

    experts = optimizer_result["optimal_experts_per_interval"]

    print(
        f"\n{'Time':<10} {'Calls':<8} {'Experts':<10} {'Wait(s)':<10} {'SLA%':<8} {'Util%':<8}"
    )
    print("-" * 80)

    for i, (exp, result) in enumerate(
        zip(experts, optimizer_result["interval_results"])
    ):
        hour = (i * interval_minutes) // 60
        minute = (i * interval_minutes) % 60
        time_str = f"{hour:02d}:{minute:02d}"

        incoming = (
            result.metrics.calls_handled + result.metrics.calls_abandoned
        )
        if incoming > 0:
            print(
                f"{time_str:<10} {incoming:<8} {exp:<10} "
                f"{result.metrics.avg_wait_time:<10.1f} "
                f"{result.metrics.sla_compliance:<8.1f} "
                f"{result.metrics.utilization_rate:<8.1f}"
            )

    summary = optimizer_result["day_simulation"]["summary"]

    print("-" * 80)
    print("\nOPERATIONAL SUMMARY:")
    print(f"  Total calls: {summary['total_calls']}")
    print(
        f"  Total expert-intervals needed: {optimizer_result['total_experts_needed']}"
    )
    print(
        f"  Peak experts in single interval: {optimizer_result['peak_experts']}"
    )
    print(f"  Avg wait time: {summary['avg_wait_time']:.1f}s")
    print(f"  Avg SLA compliance: {summary['avg_sla_compliance']:.1f}%")
    print(f"  Abandonment rate: {summary['abandonment_rate']:.1f}%")


def main():
    print("=" * 80)
    print("STAFFING OPTIMIZER - DEMONSTRATION")
    print("=" * 80)

    emulator = CallCenterEmulator(
        EmulatorConfig(
            avg_handle_time=600,
            sla_threshold_seconds=60,
            interval_duration_seconds=1800,
        )
    )

    thresholds = OptimizationThresholds(
        max_avg_wait_time=60,
        min_sla_compliance=80,
        max_utilization=85,
        max_abandonment_rate=5,
    )

    shift_constraints = ShiftConstraints(
        min_shift_intervals=8,
        max_shift_intervals=18,
        min_experts_per_interval=1,
        max_experts_per_interval=50,
        max_shift_changes_per_day=10,
    )

    optimizer = StaffingOptimizer(emulator, thresholds, shift_constraints)

    print("\n--- SINGLE INTERVAL OPTIMIZATION ---")
    print(
        f"Thresholds: Wait <= {thresholds.max_avg_wait_time}s, "
        f"SLA >= {thresholds.min_sla_compliance}%, "
        f"Utilization <= {thresholds.max_utilization}%, "
        f"Abandonment <= {thresholds.max_abandonment_rate}%"
    )

    test_call_volumes = [5, 10, 15, 20, 30]
    print(
        f"\n{'Calls':<8} {'Optimal Experts':<18} {'Iterations':<12} {'Metrics'}"
    )
    print("-" * 80)

    for calls in test_call_volumes:
        result = optimizer.optimize_interval_binary_search(calls)
        print(
            f"{calls:<8} {result.optimal_experts:<18} {result.iterations:<12} {result.metrics}"
        )

    print("\n--- FULL DAY OPTIMIZATION ---")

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
        0,
        0,
        0,
        0,
        1,
        2,
        3,
        5,
        8,
        10,
        12,
        15,
        18,
        20,
        18,
        15,
        12,
        10,
        8,
        6,
        5,
        4,
        3,
        2,
        2,
        1,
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
    ]

    day_result = optimizer.optimize_day(calls_per_interval)
    print_day_schedule(day_result)


if __name__ == "__main__":
    main()
