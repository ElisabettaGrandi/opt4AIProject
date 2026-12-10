from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence, Union
import numpy as np

from problem import ALPInstance
from solver import HybridSolver, SolverResult


@dataclass
class RunRecord:
    """metrics recorded for a single independent solver trial"""
    instance_name: str
    num_aircraft: int
    num_runways: int
    seed: int
    is_feasible: bool
    pure_cost: float
    penalized_fitness: float
    total_fes: int
    first_feasible_fe: Optional[int]
    elapsed_seconds: float
    num_violations: int


@dataclass
class BenchmarkSummary:
    """aggregated multi-seed statistics for a given (instance, R) configuration"""
    instance_name: str
    num_aircraft: int
    num_runways: int
    num_runs: int
    feasible_runs: int
    feasibility_rate_pct: float
    best_feasible_cost: Optional[float]
    median_feasible_cost: Optional[float]
    mean_feasible_cost: Optional[float]
    std_feasible_cost: Optional[float]
    mean_penalized_fitness: float
    mean_first_feasible_fe: Optional[float]
    mean_elapsed_ms: float


def summarize_runs(records: Sequence[RunRecord]) -> BenchmarkSummary:
    """computes aggregate statistics across multiple independent runs"""
    if not records:
        raise ValueError("Cannot summarize an empty list of RunRecord objects.")

    first = records[0]
    num_runs = len(records)
    feasible_records = [r for r in records if r.is_feasible]
    feasible_count = len(feasible_records)
    feas_rate = 100.0 * feasible_count / num_runs

    if feasible_count > 0:
        feas_costs = np.array([r.pure_cost for r in feasible_records], dtype=np.float64)
        best_cost = float(np.min(feas_costs))
        median_cost = float(np.median(feas_costs))
        mean_cost = float(np.mean(feas_costs))
        std_cost = float(np.std(feas_costs, ddof=1)) if feasible_count > 1 else 0.0

        first_feas_fes = np.array(
            [r.first_feasible_fe for r in feasible_records if r.first_feasible_fe is not None],
            dtype=np.float64,
        )
        mean_first_fe = float(np.mean(first_feas_fes)) if first_feas_fes.size > 0 else None
    else:
        best_cost = None
        median_cost = None
        mean_cost = None
        std_cost = None
        mean_first_fe = None

    mean_penalized = float(np.mean([r.penalized_fitness for r in records]))
    mean_elapsed_ms = float(np.mean([r.elapsed_seconds * 1000.0 for r in records]))

    return BenchmarkSummary(
        instance_name=first.instance_name,
        num_aircraft=first.num_aircraft,
        num_runways=first.num_runways,
        num_runs=num_runs,
        feasible_runs=feasible_count,
        feasibility_rate_pct=feas_rate,
        best_feasible_cost=best_cost,
        median_feasible_cost=median_cost,
        mean_feasible_cost=mean_cost,
        std_feasible_cost=std_cost,
        mean_penalized_fitness=mean_penalized,
        mean_first_feasible_fe=mean_first_fe,
        mean_elapsed_ms=mean_elapsed_ms,
    )


def run_multi_seed_benchmark(
    instance_path: Union[str, Path],
    num_runways: int,
    solver_factory: Callable[[], HybridSolver],
    seeds: Sequence[int],
    max_fes: Optional[int] = None,
    output_dir: Optional[Union[str, Path]] = None,
    verbose: bool = True,
) -> tuple[list[RunRecord], BenchmarkSummary]:
    """runs independent trials across the given seeds and optionally exports CSV reports"""
    path = Path(instance_path)
    instance_name = path.stem
    problem = ALPInstance(path, num_runways=num_runways)

    records: list[RunRecord] = []

    for idx, seed in enumerate(seeds, start=1):
        solver = solver_factory()
        res: SolverResult = solver.solve(problem=problem, max_fes=max_fes, seed=int(seed))

        rec = RunRecord(
            instance_name=instance_name,
            num_aircraft=problem.num_aircraft,
            num_runways=num_runways,
            seed=int(seed),
            is_feasible=res.is_feasible,
            pure_cost=res.pure_cost,
            penalized_fitness=res.penalized_fitness,
            total_fes=res.total_fes,
            first_feasible_fe=res.first_feasible_fe,
            elapsed_seconds=res.elapsed_seconds,
            num_violations=len(res.fallback_violations),
        )
        records.append(rec)

        if verbose:
            status = "FEAS" if rec.is_feasible else f"INFEAS({rec.num_violations})"
            print(
                f"[{idx:>2}/{len(seeds)}] {instance_name} (R={num_runways}, seed={seed:>2}) -> "
                f"{status:<10} | Cost={rec.pure_cost:>10.2f} | "
                f"FirstFeas={str(rec.first_feasible_fe):>6} | "
                f"Time={rec.elapsed_seconds * 1000:>7.1f} ms"
            )

    summary = summarize_runs(records)

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        runs_csv = out_path / f"runs_{instance_name}_R{num_runways}.csv"
        with runs_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(asdict(records[0]).keys()))
            writer.writeheader()
            for r in records:
                writer.writerow(asdict(r))

        summary_csv = out_path / f"summary_{instance_name}_R{num_runways}.csv"
        with summary_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(asdict(summary).keys()))
            writer.writeheader()
            writer.writerow(asdict(summary))

    return records, summary


def print_benchmark_summary(summaries: Sequence[BenchmarkSummary]) -> None:
    """prints a formatted comparison table across benchmark configurations"""
    sep = "=" * 112
    print("\n" + sep)
    print("MULTI-SEED BENCHMARK SUMMARY")
    print(sep)
    header = (
        f"{'Instance':<10} | {'N':>3} | {'R':>2} | {'Feas%':>6} | "
        f"{'Best':>10} | {'Median':>10} | {'Mean':>10} | {'Std':>9} | "
        f"{'1stFeasFE':>9} | {'Time(ms)':>9}"
    )
    print(header)
    print("-" * len(header))

    for s in summaries:
        best_s = f"{s.best_feasible_cost:>10.2f}" if s.best_feasible_cost is not None else f"{'N/A':>10}"
        med_s = f"{s.median_feasible_cost:>10.2f}" if s.median_feasible_cost is not None else f"{'N/A':>10}"
        mean_s = f"{s.mean_feasible_cost:>10.2f}" if s.mean_feasible_cost is not None else f"{'N/A':>10}"
        std_s = f"{s.std_feasible_cost:>9.2f}" if s.std_feasible_cost is not None else f"{'N/A':>9}"
        ffe_s = f"{s.mean_first_feasible_fe:>9.1f}" if s.mean_first_feasible_fe is not None else f"{'N/A':>9}"

        print(
            f"{s.instance_name:<10} | {s.num_aircraft:>3d} | {s.num_runways:>2d} | "
            f"{s.feasibility_rate_pct:>5.1f}% | {best_s} | {med_s} | {mean_s} | "
            f"{std_s} | {ffe_s} | {s.mean_elapsed_ms:>9.1f}"
        )
    print(sep)

@dataclass
class ComparisonRow:
    """side-by-side comparison metrics between Hybrid PSO-GA and PSO-only on one scenario"""
    instance_name: str
    num_aircraft: int
    num_runways: int
    known_optimum: Optional[float]
    hybrid_feas_pct: float
    pso_feas_pct: float
    hybrid_best: Optional[float]
    pso_best: Optional[float]
    hybrid_median: Optional[float]
    pso_median: Optional[float]
    hybrid_iqr: Optional[float]
    pso_iqr: Optional[float]
    hybrid_best_gap_pct: Optional[float]
    pso_best_gap_pct: Optional[float]
    hybrid_wins_ties_losses: str
    wilcoxon_p_value: Optional[float]


def _compute_gap_pct(cost: Optional[float], optimum: Optional[float]) -> Optional[float]:
    if cost is None or optimum is None:
        return None
    if abs(optimum) < 1e-12:
        return 0.0 if abs(cost) <= 1e-9 else None
    return 100.0 * (cost - optimum) / optimum


def _compute_iqr(records: Sequence[RunRecord]) -> Optional[float]:
    feas_costs = [r.pure_cost for r in records if r.is_feasible]
    if not feas_costs:
        return None
    q75, q25 = np.percentile(feas_costs, [75, 25])
    return float(q75 - q25)


def _paired_comparison(
    hybrid_records: Sequence[RunRecord],
    pso_records: Sequence[RunRecord],
    tol: float = 1e-6,
) -> tuple[str, Optional[float]]:
    """compares paired runs (same seed) where both algorithms found a feasible solution"""
    pso_by_seed = {r.seed: r for r in pso_records}
    h_paired: list[float] = []
    p_paired: list[float] = []
    wins = ties = losses = 0

    for h_rec in hybrid_records:
        p_rec = pso_by_seed.get(h_rec.seed)
        if p_rec is None:
            continue
        if h_rec.is_feasible and not p_rec.is_feasible:
            wins += 1
        elif not h_rec.is_feasible and p_rec.is_feasible:
            losses += 1
        elif h_rec.is_feasible and p_rec.is_feasible:
            h_paired.append(h_rec.pure_cost)
            p_paired.append(p_rec.pure_cost)
            diff = h_rec.pure_cost - p_rec.pure_cost
            if abs(diff) <= tol:
                ties += 1
            elif diff < 0:
                wins += 1
            else:
                losses += 1
        else:
            ties += 1

    wtl_str = f"{wins}/{ties}/{losses}"
    p_val: Optional[float] = None

    if len(h_paired) >= 5:
        try:
            from scipy.stats import wilcoxon
            _, raw_p = wilcoxon(h_paired, p_paired)
            p_val = float(raw_p)
        except (ImportError, ValueError):
            p_val = None

    return wtl_str, p_val


def run_comparative_suite(
    data_dir: Union[str, Path],
    configurations: Sequence[tuple[str, int]],
    hybrid_factory: Callable[[], HybridSolver],
    pso_only_factory: Callable[[], HybridSolver],
    seeds: Sequence[int],
    known_optima: Optional[dict[tuple[str, int], float]] = None,
    max_fes: Optional[int] = None,
    output_dir: Optional[Union[str, Path]] = None,
    verbose: bool = True,
) -> list[ComparisonRow]:
    """runs Hybrid PSO-GA vs PSO-only across multiple (instance, R) scenarios"""
    data_path = Path(data_dir)
    out_base = Path(output_dir) if output_dir is not None else None
    opt_map = known_optima or {}
    rows: list[ComparisonRow] = []

    for instance_name, num_runways in configurations:
        inst_file = data_path / f"{instance_name}.txt"
        if verbose:
            print(f"\n>>> SCENARIO: {instance_name} | R = {num_runways} <<<")
            print("--- Running Hybrid PSO-GA ---")

        h_records, h_sum = run_multi_seed_benchmark(
            instance_path=inst_file,
            num_runways=num_runways,
            solver_factory=hybrid_factory,
            seeds=seeds,
            max_fes=max_fes,
            output_dir=(out_base / "hybrid") if out_base else None,
            verbose=verbose,
        )

        if verbose:
            print("--- Running PSO-only ---")

        p_records, p_sum = run_multi_seed_benchmark(
            instance_path=inst_file,
            num_runways=num_runways,
            solver_factory=pso_only_factory,
            seeds=seeds,
            max_fes=max_fes,
            output_dir=(out_base / "pso_only") if out_base else None,
            verbose=verbose,
        )

        opt_val = opt_map.get((instance_name, num_runways))
        wtl, p_val = _paired_comparison(h_records, p_records)

        rows.append(
            ComparisonRow(
                instance_name=instance_name,
                num_aircraft=h_sum.num_aircraft,
                num_runways=num_runways,
                known_optimum=opt_val,
                hybrid_feas_pct=h_sum.feasibility_rate_pct,
                pso_feas_pct=p_sum.feasibility_rate_pct,
                hybrid_best=h_sum.best_feasible_cost,
                pso_best=p_sum.best_feasible_cost,
                hybrid_median=h_sum.median_feasible_cost,
                pso_median=p_sum.median_feasible_cost,
                hybrid_iqr=_compute_iqr(h_records),
                pso_iqr=_compute_iqr(p_records),
                hybrid_best_gap_pct=_compute_gap_pct(h_sum.best_feasible_cost, opt_val),
                pso_best_gap_pct=_compute_gap_pct(p_sum.best_feasible_cost, opt_val),
                hybrid_wins_ties_losses=wtl,
                wilcoxon_p_value=p_val,
            )
        )

    if out_base is not None and rows:
        out_base.mkdir(parents=True, exist_ok=True)
        comp_csv = out_base / "comparison_summary.csv"
        with comp_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(asdict(rows[0]).keys()))
            writer.writeheader()
            for row in rows:
                writer.writerow(asdict(row))

    return rows


def print_comparative_summary(rows: Sequence[ComparisonRow]) -> None:
    """prints a formatted side-by-side comparison table"""
    sep = "=" * 134
    print("\n" + sep)
    print("HYBRID PSO-GA vs PSO-ONLY COMPARATIVE BENCHMARK")
    print(sep)
    header = (
        f"{'Instance':<9} | {'N':>2} | {'R':>1} | {'Opt':>8} | "
        f"{'HybFeas':>7} | {'PSOFeas':>7} | {'HybBest':>9} | {'PSOBest':>9} | "
        f"{'HybMed':>9} | {'PSOMed':>9} | {'HybGap%':>7} | {'W/T/L':>7} | {'p-val':>8}"
    )
    print(header)
    print("-" * len(header))

    for r in rows:
        opt_s = f"{r.known_optimum:>8.1f}" if r.known_optimum is not None else f"{'N/A':>8}"
        hb_s = f"{r.hybrid_best:>9.2f}" if r.hybrid_best is not None else f"{'N/A':>9}"
        pb_s = f"{r.pso_best:>9.2f}" if r.pso_best is not None else f"{'N/A':>9}"
        hm_s = f"{r.hybrid_median:>9.2f}" if r.hybrid_median is not None else f"{'N/A':>9}"
        pm_s = f"{r.pso_median:>9.2f}" if r.pso_median is not None else f"{'N/A':>9}"
        gap_s = f"{r.hybrid_best_gap_pct:>6.2f}%" if r.hybrid_best_gap_pct is not None else f"{'N/A':>7}"
        pval_s = f"{r.wilcoxon_p_value:>8.4f}" if r.wilcoxon_p_value is not None else f"{'N/A':>8}"

        print(
            f"{r.instance_name:<9} | {r.num_aircraft:>2d} | {r.num_runways:>1d} | {opt_s} | "
            f"{r.hybrid_feas_pct:>6.1f}% | {r.pso_feas_pct:>6.1f}% | {hb_s} | {pb_s} | "
            f"{hm_s} | {pm_s} | {gap_s} | {r.hybrid_wins_ties_losses:>7} | {pval_s}"
        )
    print(sep)