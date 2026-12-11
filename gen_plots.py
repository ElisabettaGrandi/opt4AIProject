from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if SRC_DIR.exists() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ga import SteadyStateGA
from problem import ALPInstance
from pso import ContinuousPSO
from solver import HybridSolver
from visualization import plot_convergence, plot_runway_gantt


def build_baseline_solver() -> HybridSolver:
    """creates a fresh baseline HybridSolver instance"""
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


def main() -> None:
    base_dir = PROJECT_ROOT if (PROJECT_ROOT / "data").exists() else PROJECT_ROOT.parent
    data_dir = base_dir / "data"
    plots_dir = base_dir / "results" / "plots"

    if not data_dir.exists():
        raise FileNotFoundError(
            f"Data directory not found at '{data_dir}'. "
            "Place the airland*.txt files in 'data/' at the project root."
        )

    plots_dir.mkdir(parents=True, exist_ok=True)

    # selected study cases
    cases_to_plot: list[tuple[str, int, int]] = [
        ("airland8", 2, 4),
        ("airland8", 2, 6),
        ("airland2", 2, 42),
        ("airland6", 2, 0),
    ]

    solvers = [
        ("hybrid", build_baseline_solver),
        ("pso_only", build_pso_only_solver),
    ]

    for instance_name, num_runways, seed in cases_to_plot:
        problem = ALPInstance(data_dir / f"{instance_name}.txt", num_runways=num_runways)

        for algo_tag, solver_factory in solvers:
            result = solver_factory().solve(problem=problem, seed=seed)

            status = (
                "FEAS"
                if result.is_feasible
                else f"INFEAS({len(result.fallback_violations)})"
            )
            print(
                f"[{algo_tag:>8}] {instance_name} (R={num_runways}, seed={seed:>2}) -> "
                f"{status:<9} | PureCost={result.pure_cost:10.2f} | "
                f"FirstFeas={result.first_feasible_fe}"
            )

            fig_conv = plot_convergence(
                result=result,
                instance_name=f"{instance_name} [{algo_tag}]",
                num_runways=num_runways,
                seed=seed,
                save_path=plots_dir / f"conv_{algo_tag}_{instance_name}_R{num_runways}_seed{seed}.png",
                show=False,
            )
            plt.close(fig_conv)

            fig_gantt = plot_runway_gantt(
                problem=problem,
                result=result,
                instance_name=f"{instance_name} [{algo_tag}]",
                seed=seed,
                save_path=plots_dir / f"gantt_{algo_tag}_{instance_name}_R{num_runways}_seed{seed}.png",
                show=False,
            )
            plt.close(fig_gantt)

    print(f"\nGraphs saved in: {plots_dir}")


if __name__ == "__main__":
    main()
