from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if SRC_DIR.exists() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from benchmark import print_comparative_summary, run_comparative_suite
from ga import SteadyStateGA
from problem import ALPInstance
from pso import ContinuousPSO
from solver import HybridSolver, SolverResult
from visualization import plot_convergence, plot_runway_gantt


def build_baseline_solver() -> HybridSolver:
    """creates a fresh HybridSolver instance"""
    pso_engine = ContinuousPSO(
        k_steps=20,
        w_max=0.9,
        w_peak_end=0.58,
        w_min=0.4,
        c_cog=1.49445,
        c_soc=1.49445,
    )
    ga_engine = SteadyStateGA(
        tournament_size=2,
        replacement_rate=0.10,
    )
    return HybridSolver(
        pso=pso_engine,
        ga=ga_engine,
        population_size=40,
        alpha=0.15,
        early_stop=True,
    )

def build_pso_only_solver() -> HybridSolver:
    """creates a PSO-only ablation solver with identical continuous parameters"""
    pso_engine = ContinuousPSO(
        k_steps=20,
        w_max=0.9,
        w_peak_end=0.58,
        w_min=0.4,
        c_cog=1.49445,
        c_soc=1.49445,
    )
    return HybridSolver(
        pso=pso_engine,
        population_size=40,
        alpha=0.15,
        use_ga=False,
        early_stop=True,
    )

def print_diagnostic_report(
    instance_name: str,
    problem: ALPInstance,
    result: SolverResult,
    seed: int,
) -> None:
    """prints a structured terminal report of a single HybridSolver run"""
    sep_line = "=" * 78
    sub_line = "-" * 78

    ga_cycles = sum(1 for rec in result.history if rec.phase == "ga")
    status_label = (
        "FEASIBLE (0 violations)"
        if result.is_feasible
        else "INFEASIBLE (FALLBACK to g_best)"
    )
    first_feas_str = (
        f"{result.first_feasible_fe} FEs"
        if result.first_feasible_fe is not None
        else "Never reached"
    )

    print(sep_line)
    print(f"HYBRID PSO-GA DIAGNOSTIC REPORT | Instance: {instance_name}")
    print(sep_line)
    print(f"Aircraft (N)       : {problem.num_aircraft}")
    print(f"Runways (R)        : {problem.num_runways}")
    print(f"Random Seed        : {seed}")
    print(f"Status             : {status_label}")
    print(f"Pure Cost          : {result.pure_cost:.4f}")
    print(f"Penalized Fitness  : {result.penalized_fitness:.4f}")
    print(f"Total FEs Used     : {result.total_fes}")
    print(f"First Feasible At  : {first_feas_str}")
    print(f"GA Cycles Executed : {ga_cycles}")
    print(f"Elapsed Time       : {result.elapsed_seconds * 1000:.2f} ms")
    print(sub_line)

    # Per-aircraft schedule table
    print("\n[1] AIRCRAFT LANDING SCHEDULE (Ordered by Target Time T_k)")
    header = (
        f"{'AC':>3} | {'Rwy':>3} | {'Earliest':>9} | {'Target':>9} | "
        f"{'Actual':>9} | {'Latest':>9} | {'Diff (x-T)':>10} | {'State':<9}"
    )
    print(header)
    print("-" * len(header))

    runways = result.solution.runways
    actual_times = result.solution.position

    for k in range(problem.num_aircraft):
        e_k = problem.earliest_times[k]
        t_k = problem.target_times[k]
        l_k = problem.latest_times[k]
        x_k = actual_times[k]
        diff = x_k - t_k
        display_diff = 0.0 if abs(diff) < 0.005 else diff

        if abs(diff) < 0.005:
            state = "ON TARGET"
        elif diff < 0:
            state = "EARLY"
        else:
            state = "LATE"

        print(
            f"{k:>3d} | {int(runways[k]):>3d} | {e_k:>9.2f} | {t_k:>9.2f} | "
            f"{x_k:>9.2f} | {l_k:>9.2f} | {display_diff:>+10.2f} | {state:<9}"
        )

    # Per-runway chronological sequence and separation check
    print("\n[2] PER-RUNWAY LANDING SEQUENCE & SEPARATIONS")
    sep_matrix = problem.separation_matrix

    for r in range(problem.num_runways):
        assigned = np.where(runways == r)[0]
        print(f"\nRunway {r} ({assigned.size} aircraft):")
        if assigned.size == 0:
            print("  (No aircraft assigned)")
            continue

        order = np.lexsort((assigned, actual_times[assigned]))
        ordered_ac = assigned[order]

        prev_ac = None
        for idx, ac in enumerate(ordered_ac):
            t_land = actual_times[ac]
            if idx == 0:
                print(f"  1. AC {ac:>2d} -> t = {t_land:8.2f}  (first on runway)")
            else:
                gap = t_land - actual_times[prev_ac]
                req_sep = sep_matrix[prev_ac, ac]
                margin = gap - req_sep
                print(
                    f"  {idx + 1}. AC {ac:>2d} -> t = {t_land:8.2f}  "
                    f"(gap = {gap:6.2f}, required S_{{{prev_ac},{ac}}} = {req_sep:6.2f}, "
                    f"margin = {margin:+6.2f})"
                )
            prev_ac = ac

    # Decision-Support Violation Report (only if infeasible fallback triggered)
    if not result.is_feasible:
        print("\n[3] DECISION-SUPPORT VIOLATION REPORT (FALLBACK DIAGNOSTICS)")
        if not result.fallback_violations:
            print("  Warning: Solution marked infeasible, but violation list is empty.")
        else:
            for v in result.fallback_violations:
                actual_gap = v.following_time - v.leading_time
                print(
                    f"  - Runway {v.runway}: pair (AC {v.leading_aircraft} -> AC {v.following_aircraft}) | "
                    f"times=({v.leading_time:.2f}, {v.following_time:.2f}) | "
                    f"gap={actual_gap:.2f} < required S={v.required_separation:.2f} | "
                    f"violation={v.violation_amount:.4f}"
                )

    print(sep_line)


def main() -> None:
    data_dir = (PROJECT_ROOT / "data") if (PROJECT_ROOT / "data").exists() else (PROJECT_ROOT.parent / "data")
    results_dir = (PROJECT_ROOT / "results") if (PROJECT_ROOT / "data").exists() else (PROJECT_ROOT.parent / "results")

    # Exact MILP optimal values from Beasley et al. (2000), Table 1 (static case, freeze time = 0)
    KNOWN_OPTIMA: dict[tuple[str, int], float] = {
        # Small-scale single-runway baseline (N=10, R=1): verifies exact constraint handling under tight sequencing
        ("airland1", 1): 700.0,
        # Small-scale multi-runway check (N=10, R=2): tests basic discrete runway splitting on a non-zero optimum
        ("airland1", 2): 90.0,
        # Moderate single-runway bottleneck (N=15, R=1): evaluates penalty guidance when all aircraft compete on one runway
        ("airland2", 1): 1480.0,
        # Moderate multi-runway benchmark (N=15, R=2): measures convergence speed and runway load balancing
        ("airland2", 2): 210.0,
        # High-congestion single-runway stress test (N=30, R=1): tests feasibility rate and fallback diagnostics under extreme crowding
        ("airland6", 1): 24442.0,
        # High-congestion multi-runway test (N=30, R=2): highlights the performance gap between Hybrid PSO-GA and PSO-only
        ("airland6", 2): 554.0,
        # Large-scale scalability test (N=50, R=2): evaluates runtime and search stability at max budget (100,000 FEs)
        ("airland8", 2): 135.0,
        # Zero-cost multi-runway benchmark (N=50, R=3): validates whether the solver reaches the global zero-deviation optimum and triggers early stopping
        ("airland8", 3): 0.0,
    }

    BENCHMARK_CONFIGS: list[tuple[str, int]] = [
        ("airland1", 1),
        ("airland1", 2),
        ("airland2", 1),
        ("airland2", 2),
        ("airland6", 1),
        ("airland6", 2),
        ("airland8", 2),
        ("airland8", 3),
    ]

    seeds = list(range(20))
    comparison_rows = run_comparative_suite(
        data_dir=data_dir,
        configurations=BENCHMARK_CONFIGS,
        hybrid_factory=build_baseline_solver,
        pso_only_factory=build_pso_only_solver,
        seeds=seeds,
        known_optima=KNOWN_OPTIMA,
        max_fes=None, 
        output_dir=results_dir / "comparative",
        verbose=True,
    )
    print_comparative_summary(comparison_rows)


if __name__ == "__main__":
    main()