from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional
import numpy as np

from problem import ALPInstance, EvaluationResult
from swarm import Particle, Swarm


@dataclass
class GAStepLog:
    """record captured at the end of a steady-state GA step"""
    fe_count: int
    offspring_generated: int
    gbest_fitness: float
    best_feasible_cost: Optional[float]


class SteadyStateGA:
    """executes one steady-state GA step (selection, temporal crossover, mutation, replacement)"""

    def __init__(self, tournament_size: int = 2, replacement_rate: float = 0.10, mutation_rate: Optional[float] = None) -> None:
        if tournament_size < 2:
            raise ValueError("Tournament size must be at least 2.")
        if not (0.0 < replacement_rate <= 1.0):
            raise ValueError("Replacement rate must be in (0.0, 1.0].")

        self.tournament_size: int = tournament_size
        self.replacement_rate: float = replacement_rate
        self.mutation_rate: Optional[float] = mutation_rate

    def run_step(self, swarm: Swarm, problem: ALPInstance, evaluate_fn: Callable[[np.ndarray, np.ndarray], EvaluationResult], current_fes: int, max_fes: int) -> Optional[GAStepLog]:
        """generates offspring from parent pairs and replaces the worst individuals"""
        if swarm.g_best is None or not swarm.particles:
            raise RuntimeError("Swarm must be initialized before running a GA step.")

        pop_size = swarm.population_size
        if pop_size < self.tournament_size + 1:
            raise ValueError(
                "Population size must be at least tournament_size + 1 to ensure distinct parents."
            )

        # ensure an even number of offspring (e.g., 10% of P=40 -> 4 offspring from 2 pairs)
        raw_offspring = max(2, int(round(pop_size * self.replacement_rate)))
        num_offspring = raw_offspring if raw_offspring % 2 == 0 else raw_offspring + 1

        # synchronous budget check: skip the entire GA step if remaining FEs < num_offspring
        if (max_fes - current_fes) < num_offspring:
            return None

        n_aircraft = problem.num_aircraft
        n_runways = problem.num_runways
        p_mut = self.mutation_rate if self.mutation_rate is not None else (1.0 / n_aircraft)

        offspring: list[Particle] = []
        num_pairs = num_offspring // 2

        for _ in range(num_pairs):
            # parent selection without duplicates (P1 != P2)
            p1, p2 = self._select_parent_pair(swarm)

            # classical temporal one-point crossover (applied to both runways and landing times)
            c1_runways, c1_pos, c2_runways, c2_pos = self._one_point_crossover(swarm.rng, p1, p2)

            # discrete mutation (random resetting on runways only)
            c1_runways = self._mutate_runways(swarm.rng, c1_runways, n_runways, p_mut)
            c2_runways = self._mutate_runways(swarm.rng, c2_runways, n_runways, p_mut)

            # initialize continuous velocity to zero, evaluate, and set p_best = x_child
            for child_runways, child_pos in ((c1_runways, c1_pos), (c2_runways, c2_pos)):
                zero_vel = np.zeros(n_aircraft, dtype=np.float64)
                eval_result = evaluate_fn(child_runways, child_pos)
                child = Particle(child_runways, child_pos, zero_vel, eval_result)
                swarm.update_global_memories(child)
                offspring.append(child)

        # steady-state replacement of the worst-performing particles
        swarm.replace_worst(offspring)

        return GAStepLog(
            fe_count=current_fes + len(offspring),
            offspring_generated=len(offspring),
            gbest_fitness=swarm.g_best.penalized_fitness,
            best_feasible_cost=(
                swarm.best_feasible.pure_cost
                if swarm.best_feasible is not None
                else None
            ),
        )

    def _select_parent_pair(self, swarm: Swarm) -> tuple[Particle, Particle]:
        """selects two distinct parents via independent tournaments"""
        pop_size = swarm.population_size

        # first tournament across the full swarm
        candidates_1 = swarm.rng.choice(pop_size, size=self.tournament_size, replace=False) # selects t individuals
        p1_idx = int(min(candidates_1, key=lambda idx: swarm.particles[int(idx)].evaluation.penalized_fitness)) # among t ones, selects the ones with the lowest penalized_fitness

        # second tournament excluding P1 to guarantee P1 != P2
        remaining_indices = np.delete(np.arange(pop_size), p1_idx)
        candidates_2 = swarm.rng.choice(remaining_indices, size=self.tournament_size, replace=False)
        p2_idx = int(min(candidates_2, key=lambda idx: swarm.particles[int(idx)].evaluation.penalized_fitness))

        return swarm.particles[p1_idx], swarm.particles[p2_idx]

    @staticmethod
    def _one_point_crossover(rng: np.random.Generator, parent1: Particle, parent2: Particle) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """performs uniform one-point crossover on both discrete runways and continuous times"""
        n_aircraft = parent1.runways.shape[0]
        if n_aircraft < 2:
            return (
                parent1.runways.copy(),
                parent1.position.copy(),
                parent2.runways.copy(),
                parent2.position.copy(),
            )

        cut = int(rng.integers(1, n_aircraft))

        c1_runways = np.concatenate((parent1.runways[:cut], parent2.runways[cut:]))
        c1_pos = np.concatenate((parent1.position[:cut], parent2.position[cut:]))

        c2_runways = np.concatenate((parent2.runways[:cut], parent1.runways[cut:]))
        c2_pos = np.concatenate((parent2.position[:cut], parent1.position[cut:]))

        return c1_runways, c1_pos, c2_runways, c2_pos

    @staticmethod
    def _mutate_runways(rng: np.random.Generator, runways: np.ndarray, num_runways: int, mutation_rate: float) -> np.ndarray:
        """applies random resetting mutation to runways with probability mutation_rate"""
        if num_runways < 2:
            return runways

        n_aircraft = runways.shape[0]
        mut_mask = rng.random(size=n_aircraft) < mutation_rate
        num_mutated = int(np.sum(mut_mask))

        if num_mutated > 0:
            # modular shift by s in {1, ..., R-1} guarantees r'_k != r_k uniformly
            shifts = rng.integers(1, num_runways, size=num_mutated, dtype=np.int64)
            runways[mut_mask] = (runways[mut_mask] + shifts) % num_runways

        return runways