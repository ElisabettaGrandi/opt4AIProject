from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Optional
import numpy as np

from ga import SteadyStateGA
from problem import ALPInstance, EvaluationResult
from pso import ContinuousPSO
from swarm import SolutionSnapshot, Swarm


@dataclass
class ConvergenceRecord:
    """standardized convergence log entry collected across init, PSO, and GA phases"""
    fe_count: int
    gbest_fitness: float
    best_feasible_cost: Optional[float]
    inertia_weight: Optional[float]
    phase: str


@dataclass
class SolverResult:
    """final output and diagnostic summary returned by a single HybridSolver run"""
    solution: SolutionSnapshot
    is_feasible: bool
    pure_cost: float
    penalized_fitness: float
    fallback_violations: list[Any]
    total_fes: int
    first_feasible_fe: Optional[int]
    elapsed_seconds: float
    history: list[ConvergenceRecord]


class HybridSolver:
    """prchestrates the Hybrid PSO-GA solver (or PSO-only ablation) with centralized FE tracking"""

    def __init__(self, pso: Optional[ContinuousPSO] = None, ga: Optional[SteadyStateGA] = None, population_size: int = 40, alpha: float = 0.15, use_ga: bool = True, early_stop: bool = True, zero_cost_tol: float = 1e-9) -> None:
        if population_size <= 0:
            raise ValueError("Swarm population size must be positive.")
        if zero_cost_tol < 0.0:
            raise ValueError("zero_cost_tol must be non-negative.")

        self.pso: ContinuousPSO = pso if pso is not None else ContinuousPSO()
        self.ga: SteadyStateGA = ga if ga is not None else SteadyStateGA()
        self.population_size: int = population_size
        self.alpha: float = alpha
        self.use_ga: bool = use_ga
        self.early_stop: bool = early_stop
        self.zero_cost_tol: float = zero_cost_tol

        self.fe_count: int = 0

    def solve(self, problem: ALPInstance, max_fes: Optional[int] = None, seed: Optional[int] = None) -> SolverResult:
        """executes one complete optimization run on the given ALP instance"""
        start_time = time.perf_counter()

        budget = max_fes if max_fes is not None else max(30_000, 2000 * problem.num_aircraft)
        if budget < self.population_size:
            raise ValueError(f"max_fes ({budget}) must be at least population_size ({self.population_size}).")

        self.fe_count = 0

        # wrapper method to track all the evaluation steps for the budget check
        def tracked_evaluate(runways: np.ndarray, position: np.ndarray) -> EvaluationResult:
            self.fe_count += 1
            return problem.evaluate(runways, position)

        # initialize swarm (consumes P evaluations)
        swarm = Swarm(population_size=self.population_size, alpha=self.alpha, seed=seed)
        swarm.initialize(problem, tracked_evaluate) # pass the tracked_evaluation to track the cost of the initialization steps

        if swarm.g_best is None:
            raise RuntimeError("Swarm initialization failed to produce a valid g_best.")

        history: list[ConvergenceRecord] = []
        first_feasible_fe: Optional[int] = (self.fe_count if swarm.best_feasible is not None else None)

        history.append(
            ConvergenceRecord(
                fe_count=self.fe_count,
                gbest_fitness=swarm.g_best.penalized_fitness,
                best_feasible_cost=(
                    swarm.best_feasible.pure_cost
                    if swarm.best_feasible is not None
                    else None
                ),
                inertia_weight=None,
                phase="init",
            )
        )

        if self.use_ga:
            raw_offspring = max(2, int(round(self.population_size * self.ga.replacement_rate)))
            num_offspring = raw_offspring if raw_offspring % 2 == 0 else raw_offspring + 1
            min_cycle_fes = self.population_size + num_offspring
        else:
            min_cycle_fes = self.population_size

        # main loop: alternate K continuous PSO steps with 1 discrete GA step (if enabled)
        while (budget - self.fe_count) >= min_cycle_fes and not self._is_optimal_zero(swarm):
            pso_logs = self.pso.run_block(
                swarm=swarm,
                problem=problem,
                evaluate_fn=tracked_evaluate, # to keep track of the fes
                current_fes=self.fe_count,
                max_fes=budget,
            )
            for log in pso_logs:
                history.append(
                    ConvergenceRecord(
                        fe_count=log.fe_count,
                        gbest_fitness=log.gbest_fitness,
                        best_feasible_cost=log.best_feasible_cost,
                        inertia_weight=log.inertia_weight,
                        phase="pso",
                    )
                )
                if first_feasible_fe is None and log.best_feasible_cost is not None:
                    first_feasible_fe = log.fe_count

            if self._is_optimal_zero(swarm):
                break

            if self.use_ga:
                ga_log = self.ga.run_step(
                    swarm=swarm,
                    problem=problem,
                    evaluate_fn=tracked_evaluate,
                    current_fes=self.fe_count,
                    max_fes=budget,
                )
                if ga_log is not None:
                    history.append(
                        ConvergenceRecord(
                            fe_count=ga_log.fe_count,
                            gbest_fitness=ga_log.gbest_fitness,
                            best_feasible_cost=ga_log.best_feasible_cost,
                            inertia_weight=None,
                            phase="ga",
                        )
                    )
                    if first_feasible_fe is None and ga_log.best_feasible_cost is not None:
                        first_feasible_fe = ga_log.fe_count

        # termination & fallback policy
        if swarm.best_feasible is not None:
            final_solution = swarm.best_feasible
            is_feasible = True
            fallback_violations: list[Any] = []
        else:
            final_solution = swarm.g_best
            is_feasible = False
            diag_eval = problem.evaluate(
                final_solution.runways,
                final_solution.position,
                record_violations=True,
            )
            fallback_violations = list(diag_eval.violations)

        elapsed_seconds = time.perf_counter() - start_time

        return SolverResult(
            solution=final_solution,
            is_feasible=is_feasible,
            pure_cost=final_solution.pure_cost,
            penalized_fitness=final_solution.penalized_fitness,
            fallback_violations=fallback_violations,
            total_fes=self.fe_count,
            first_feasible_fe=first_feasible_fe,
            elapsed_seconds=elapsed_seconds,
            history=history,
        )

    def _is_optimal_zero(self, swarm: Swarm) -> bool:
        """checks whether early stopping can trigger on a zero-cost feasible solution"""
        return (self.early_stop and swarm.best_feasible is not None and swarm.best_feasible.pure_cost <= self.zero_cost_tol)