from dataclasses import dataclass
from pathlib import Path
from typing import List
import numpy as np

@dataclass
class SeparationViolation:
    """Represents a separation constraint violation between two aircraft on the same runway."""
    runway: int
    leading_aircraft: int
    following_aircraft: int
    leading_time: float
    following_time: float
    required_separation: float
    violation_amount: float


@dataclass
class EvaluationResult:
    """Structured output returned by the ALP fitness evaluator."""
    penalized_fitness: float
    pure_cost: float
    is_feasible: bool
    total_violation: float
    violations: List[SeparationViolation]

class ALPInstance:
    def __init__(self, filepath, num_runways, beta=0.15, tolerance=1e-9):
        # parameters check
        if num_runways < 1:
            raise ValueError("num_runways must be at least 1")
        if not (0.0 < beta <= 1.0):
            raise ValueError("beta must be in (0,1]")

        self.filepath = Path(filepath)
        self.num_runways = num_runways
        self.beta = beta
        self.tolerance = tolerance

        # arrays to be populated by file
        self.num_aircraft: int = 0
        self.earliest_times: np.ndarray
        self.target_times: np.ndarray
        self.latest_times: np.ndarray
        self.early_costs: np.ndarray
        self.late_costs: np.ndarray
        self.separation_matrix: np.ndarray

        # get info from file
        self._parse_file()
        # sort arrays
        self._sort_chronologically()
        # compute data-derived constants
        self._precompute_constants()


    def _parse_file(self):
        if not self.filepath.exists():
            raise FileNotFoundError("Benchmark file not found")

        tokens = self.filepath.read_text().split()
        if len(tokens) < 2:
            raise ValueError("Invalid file")
        
        idx = 0
        self.num_aircraft = int(tokens[idx])

        idx += 2 # tokens[1] is an ignored parameter (freeze time)

        n = self.num_aircraft
        e_list = np.zeros(n, dtype=np.float64)
        t_list = np.zeros(n, dtype=np.float64)
        l_list = np.zeros(n, dtype=np.float64)
        c_early_list = np.zeros(n, dtype=np.float64)
        c_late_list = np.zeros(n, dtype=np.float64)
        sep_matrix = np.zeros((n, n), dtype=np.float64)

        for k in range(n):
            # Each aircraft block starts with 6 scalar parameters:
            # [appearance_time, E_k, T_k, L_k, c_early_k, c_late_k]
            # appearance_time (tokens[idx]) is ignored
            e_list[k] = float(tokens[idx + 1])
            t_list[k] = float(tokens[idx + 2])
            l_list[k] = float(tokens[idx + 3])
            c_early_list[k] = float(tokens[idx + 4])
            c_late_list[k] = float(tokens[idx + 5])
            idx += 6

            # Followed immediately by N separation values S_{k, 0..N-1}
            sep_matrix[k, :] = [float(val) for val in tokens[idx : idx + n]]
            idx += n

        self.earliest_times = e_list
        self.target_times = t_list
        self.latest_times = l_list
        self.early_costs = c_early_list
        self.late_costs = c_late_list
        self.separation_matrix = sep_matrix

    def _sort_chronologically(self):
        # ordered permutation of indexes
        order = np.argsort(self.target_times, kind="stable")

        self.earliest_times = self.earliest_times[order]
        self.target_times = self.target_times[order]
        self.latest_times = self.latest_times[order]
        self.early_costs = self.early_costs[order]
        self.late_costs = self.late_costs[order]
        self.separation_matrix = self.separation_matrix[np.ix_(order, order)]

    def _precompute_constants(self):
        self.window_widths: np.ndarray = self.latest_times - self.earliest_times
        if np.any(self.window_widths < 0):
            raise ValueError("Invalid instance: found aircraft with L_k < E_k.")

        self.c_max: float = float(
            max(np.max(self.early_costs), np.max(self.late_costs))
        )
        self.m_prop: float = 5.0 * self.c_max
        self.m_fixed: float = 50.0 * self.c_max
        self.v_max: np.ndarray = self.beta * self.window_widths

    def evaluate(self, runways, landing_times, record_violations = False):
        ''' public method returning the evaluation of the problem in a certain configuration '''
        # earliness/lateness costs
        earliness = np.maximum(0.0, self.target_times - landing_times)
        lateness = np.maximum(0.0, landing_times - self.target_times)
        pure_cost = np.sum(self.early_costs * earliness + self.late_costs * lateness)

        # per-runway separation constraints
        total_penalty = 0.0
        total_violation = 0.0
        violations_list: List[SeparationViolation] = []

        for r in range(self.num_runways):
            assigned = np.where(runways == r)[0]
            if assigned.size < 2:
                continue

            # sort aircrafts by actual landing time
            r_times = landing_times[assigned]
            local_order = np.lexsort((assigned, r_times)) # orders by r_times, uses assigned to solve even cases; returns local idxs that orders assigned and r_times
            ordered_aircraft = assigned[local_order]
            ordered_times = r_times[local_order]

            m = ordered_aircraft.size
            for i in range(m - 1):
                lead_idx = int(ordered_aircraft[i])
                lead_time = float(ordered_times[i])

                for j in range(i + 1, m):
                    follow_idx = int(ordered_aircraft[j])
                    follow_time = float(ordered_times[j])

                    req_sep = float(self.separation_matrix[lead_idx, follow_idx])
                    violation = req_sep - (follow_time - lead_time)

                    if violation > self.tolerance:
                        total_violation += violation
                        total_penalty += self.m_fixed + self.m_prop * violation

                        if record_violations:
                            violations_list.append(SeparationViolation(r, lead_idx, follow_idx, lead_time, follow_time, req_sep, violation))

        is_feasible = total_violation <= self.tolerance
        penalized_fitness = pure_cost + total_penalty

        return EvaluationResult(penalized_fitness, pure_cost, is_feasible, total_violation, violations_list)            