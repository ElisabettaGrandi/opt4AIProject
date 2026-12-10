from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional
import numpy as np

from problem import ALPInstance, EvaluationResult


@dataclass
class SolutionSnapshot:
    """snapshot of a solution (used for g_best and best_feasible)"""
    runways: np.ndarray
    position: np.ndarray
    penalized_fitness: float
    pure_cost: float
    is_feasible: bool

    @classmethod
    def from_particle(cls, particle: Particle) -> SolutionSnapshot:
        return cls(
            runways=particle.runways.copy(),
            position=particle.position.copy(),
            penalized_fitness=particle.evaluation.penalized_fitness,
            pure_cost=particle.evaluation.pure_cost,
            is_feasible=particle.evaluation.is_feasible,
        )


class Particle:
    """single hybrid individual (discrete part + continuous part)"""

    def __init__(self, runways: np.ndarray, position: np.ndarray, velocity: np.ndarray, evaluation: EvaluationResult) -> None:
        self.runways: np.ndarray = runways
        self.position: np.ndarray = position
        self.velocity: np.ndarray = velocity
        self.evaluation: EvaluationResult = evaluation

        # p_best initialized to the current state
        self.pbest_runways: np.ndarray = runways.copy()
        self.pbest_position: np.ndarray = position.copy()
        self.pbest_fitness: float = evaluation.penalized_fitness

    def update_evaluation(self, evaluation: EvaluationResult) -> None:
        """updates current evaluation and, if improved, p_best"""
        self.evaluation = evaluation
        if evaluation.penalized_fitness < self.pbest_fitness:
            self.pbest_runways = self.runways.copy()
            self.pbest_position = self.position.copy()
            self.pbest_fitness = evaluation.penalized_fitness

    def reset_pbest(self) -> None:
        """re-aligns p_best to the current state (for new GA offspring)"""
        self.pbest_runways = self.runways.copy()
        self.pbest_position = self.position.copy()
        self.pbest_fitness = self.evaluation.penalized_fitness

    def clone(self) -> Particle:
        cloned = Particle(
            runways=self.runways.copy(),
            position=self.position.copy(),
            velocity=self.velocity.copy(),
            evaluation=self.evaluation,
        )
        cloned.pbest_runways = self.pbest_runways.copy()
        cloned.pbest_position = self.pbest_position.copy()
        cloned.pbest_fitness = self.pbest_fitness
        return cloned


class Swarm:
    '''manages the population of P particles, t=0 initialization, and global memories'''

    def __init__(self, population_size: int = 40, alpha: float = 0.15, seed: Optional[int] = None) -> None:
        if population_size <= 0:
            raise ValueError("Swarm population size P must be positive.")
        if not (0.10 <= alpha <= 0.20):
            raise ValueError("Parameter alpha should be within [0.10, 0.20].")

        self.population_size: int = population_size
        self.alpha: float = alpha
        self.rng: np.random.Generator = np.random.default_rng(seed)

        self.particles: list[Particle] = []
        self.g_best: Optional[SolutionSnapshot] = None
        self.best_feasible: Optional[SolutionSnapshot] = None

    def initialize(self, problem: ALPInstance, evaluate_fn: Callable[[np.ndarray, np.ndarray], EvaluationResult]) -> None:
        '''initializes the P particles at t=0 and populates g_best and best_feasible'''
        self.particles.clear()
        self.g_best = None
        self.best_feasible = None

        n_aircraft = problem.num_aircraft
        n_runways = problem.num_runways

        for _ in range(self.population_size):
            # Discrete part: uniform runways in {0, ..., R-1}
            runways = self.rng.integers(0, n_runways, size=n_aircraft, dtype=np.int64)

            # Continuous part (positions): truncated Normal centered at T_k in [E_k, L_k]
            position = self._sample_truncated_normal(problem)

            # Continuous part (velocities): uniform in [-v_max_k, +v_max_k]
            velocity = self.rng.uniform(-problem.v_max, problem.v_max)

            # Evaluate via Solver callback (to track FEs)
            eval_result = evaluate_fn(runways, position)
            particle = Particle(runways, position, velocity, eval_result)

            self.particles.append(particle)
            self.update_global_memories(particle)

    def _sample_truncated_normal(self, problem: ALPInstance) -> np.ndarray:
        """Samples x_k(0) ~ N(T_k, sigma_k^2) by resampling out-of-bounds values outside [E_k, L_k]"""
        sigmas = self.alpha * problem.window_widths
        samples = problem.target_times.copy().astype(np.float64)

        # mask of aircraft with a non-degenerate time window (E_k < L_k)
        active = sigmas > 0.0
        if not np.any(active):
            return samples

        # initial vectorized sampling
        samples[active] = self.rng.normal(
            loc=problem.target_times[active],
            scale=sigmas[active],
        )

        # resample only elements falling outside [E_k, L_k]
        out_of_bounds = active & ((samples < problem.earliest_times) | (samples > problem.latest_times))
        attempts = 0
        while np.any(out_of_bounds) and attempts < 1000:
            samples[out_of_bounds] = self.rng.normal(
                loc=problem.target_times[out_of_bounds],
                scale=sigmas[out_of_bounds],
            )
            out_of_bounds = active & (
                (samples < problem.earliest_times) | (samples > problem.latest_times)
            )
            attempts += 1

        # safety fallback in the unlikely event values remain out of bounds after 1000 attempts
        if np.any(out_of_bounds):
            samples[out_of_bounds] = self.rng.uniform(
                problem.earliest_times[out_of_bounds],
                problem.latest_times[out_of_bounds],
            )

        return samples

    def update_global_memories(self, particle: Particle) -> None:
        """Updates g_best (penalized fitness) and best_feasible (pure cost with zero violations)"""
        ev = particle.evaluation

        if self.g_best is None or ev.penalized_fitness < self.g_best.penalized_fitness:
            self.g_best = SolutionSnapshot.from_particle(particle)

        if ev.is_feasible:
            if self.best_feasible is None or ev.pure_cost < self.best_feasible.pure_cost:
                self.best_feasible = SolutionSnapshot.from_particle(particle)

    def replace_worst(self, offspring: list[Particle]) -> None:
        """Replaces the worst-performing particles in the swarm with new offspring (steady-state)"""
        if not offspring:
            return
        # Sort swarm indices by penalized fitness descending (worst first)
        worst_indices = np.argsort(
            [p.evaluation.penalized_fitness for p in self.particles]
        )[::-1]

        for idx, child in zip(worst_indices[: len(offspring)], offspring):
            self.particles[int(idx)] = child