from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional
import numpy as np

from problem import ALPInstance, EvaluationResult
from swarm import Swarm


@dataclass
class PSOStepLog:
    """record captured at the end of each synchronous PSO iteration"""
    fe_count: int
    inertia_weight: float
    gbest_fitness: float
    best_feasible_cost: Optional[float]


class ContinuousPSO:
    """executes a block of K synchronous continuous PSO iterations on the swarm"""

    def __init__(self, k_steps: int = 20, w_max: float = 0.9, w_peak_end: float = 0.58, w_min: float = 0.4, c_cog: float = 1.49445, c_soc: float = 1.49445) -> None:
        if k_steps < 1:
            raise ValueError("Number of PSO steps per block (K) must be at least 1.")
        if not (w_min < w_peak_end <= w_max):
            raise ValueError("Inertia bounds must satisfy w_min < w_peak_end <= w_max.")

        self.k_steps: int = k_steps
        self.w_max: float = w_max
        self.w_peak_end: float = w_peak_end
        self.w_min: float = w_min
        self.c_cog: float = c_cog
        self.c_soc: float = c_soc

    def run_block(self, swarm: Swarm, problem: ALPInstance, evaluate_fn: Callable[[np.ndarray, np.ndarray], EvaluationResult], current_fes: int, max_fes: int) -> list[PSOStepLog]:
        """Runs up to K synchronous PSO iterations, stopping early if remaining FEs < P"""
        if swarm.g_best is None or not swarm.particles:
            raise RuntimeError("Swarm must be initialized before running a PSO block.")
        if max_fes <= 0:
            raise ValueError("max_fes must be positive.")

        n_aircraft = problem.num_aircraft
        pop_size = swarm.population_size
        remaining_fes = max_fes - current_fes
        tracked_fes = current_fes

        # cycle starting peak w_peak once at the beginning of the block
        progress = min(1.0, max(0.0, current_fes / max_fes))
        w_peak = self.w_max - progress * (self.w_max - self.w_peak_end)

        history: list[PSOStepLog] = []

        for step in range(self.k_steps):
            # budget check before updating the entire swarm
            if remaining_fes < pop_size:
                break

            # linear decay of inertia weight w from w_peak down to w_min
            if self.k_steps == 1:
                w = w_peak
            else:
                w = w_peak - (step / (self.k_steps - 1)) * (w_peak - self.w_min)

            for particle in swarm.particles:
                r1 = swarm.rng.random(size=n_aircraft)
                r2 = swarm.rng.random(size=n_aircraft)

                # velocity update (BLIND g_best)
                new_vel = (
                    w * particle.velocity
                    + self.c_cog * r1 * (particle.pbest_position - particle.position)
                    + self.c_soc * r2 * (swarm.g_best.position - particle.position)
                )

                # clamp velocity to [-v_max_k, +v_max_k] before position update
                new_vel = np.clip(new_vel, -problem.v_max, problem.v_max)

                # position update
                new_pos = particle.position + new_vel

                # damping boundary conditions on [E_k, L_k]
                below_min = new_pos < problem.earliest_times
                above_max = new_pos > problem.latest_times
                out_of_bounds = below_min | above_max

                if np.any(out_of_bounds):
                    new_pos = np.where(below_min, problem.earliest_times, new_pos)
                    new_pos = np.where(above_max, problem.latest_times, new_pos)
                    damping = swarm.rng.random(size=int(np.sum(out_of_bounds)))
                    new_vel[out_of_bounds] = -damping * new_vel[out_of_bounds]

                particle.velocity = new_vel
                particle.position = new_pos

                # evaluate updated landing times (discreet runways stay fixed during PSO)
                eval_result = evaluate_fn(particle.runways, particle.position)
                particle.update_evaluation(eval_result)
                swarm.update_global_memories(particle)

            remaining_fes -= pop_size
            tracked_fes += pop_size

            history.append(
                PSOStepLog(
                    fe_count=tracked_fes,
                    inertia_weight=w,
                    gbest_fitness=swarm.g_best.penalized_fitness,
                    best_feasible_cost=(
                        swarm.best_feasible.pure_cost
                        if swarm.best_feasible is not None
                        else None
                    ),
                )
            )

        return history