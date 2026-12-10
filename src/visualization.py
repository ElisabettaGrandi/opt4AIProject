from __future__ import annotations

from pathlib import Path
from typing import Optional, Union
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from problem import ALPInstance
from solver import SolverResult


def plot_convergence(
    result: SolverResult,
    instance_name: str,
    num_runways: int,
    seed: Optional[int] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
) -> plt.Figure:
    """Plots g_best / best_feasible convergence and the sawtooth inertia weight profile."""
    if not result.history:
        raise ValueError("SolverResult.history is empty; cannot plot convergence.")

    fe_counts = np.array([rec.fe_count for rec in result.history], dtype=np.int64)
    gbest_fitness = np.array([rec.gbest_fitness for rec in result.history], dtype=np.float64)

    feas_mask = np.array(
        [rec.best_feasible_cost is not None for rec in result.history],
        dtype=bool,
    )

    fig, (ax_cost, ax_w) = plt.subplots(
        2,
        1,
        figsize=(11, 7),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )

    # --- Top subplot: Penalized g_best vs Pure best_feasible ---
    ax_cost.plot(
        fe_counts,
        gbest_fitness,
        label="Penalized g_best fitness",
        color="#1f77b4",
        linewidth=1.8,
        alpha=0.9,
    )

    if np.any(feas_mask):
        feas_fes = fe_counts[feas_mask]
        feas_costs = np.array(
            [rec.best_feasible_cost for rec in result.history if rec.best_feasible_cost is not None],
            dtype=np.float64,
        )
        ax_cost.plot(
            feas_fes,
            feas_costs,
            label="Best feasible pure cost",
            color="#2ca02c",
            linewidth=2.0,
        )
        # Highlight first feasible discovery point
        ax_cost.scatter(
            [feas_fes[0]],
            [feas_costs[0]],
            color="#2ca02c",
            edgecolor="black",
            s=70,
            zorder=5,
            label=f"First feasible ({feas_fes[0]} FEs)",
        )
    else:
        ax_cost.text(
            0.98,
            0.85,
            "No feasible solution found (fallback active)",
            transform=ax_cost.transAxes,
            ha="right",
            va="top",
            color="#d62728",
            fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff5f5", edgecolor="#d62728"),
        )

    # Switch to log scale if initial penalties are orders of magnitude larger than final cost
    positive_vals = gbest_fitness[gbest_fitness > 0.0]
    if positive_vals.size > 0 and (np.max(positive_vals) / max(np.min(positive_vals), 1e-9)) > 50.0:
        ax_cost.set_yscale("log")
        ax_cost.set_ylabel("Cost / Penalized Fitness (log scale)")
    else:
        ax_cost.set_ylabel("Cost / Penalized Fitness")

    seed_str = f" | Seed={seed}" if seed is not None else ""
    ax_cost.set_title(
        f"Hybrid PSO-GA Convergence — {instance_name} (R={num_runways}{seed_str})"
    )
    ax_cost.grid(True, linestyle="--", alpha=0.4)
    ax_cost.legend(loc="upper right")

    # --- Bottom subplot: Damped Sawtooth Inertia Weight w ---
    # Group contiguous PSO steps so each block renders as a distinct sawtooth ramp
    block_fes: list[int] = []
    block_w: list[float] = []
    labeled = False

    for rec in result.history:
        if rec.phase == "pso" and rec.inertia_weight is not None:
            block_fes.append(rec.fe_count)
            block_w.append(rec.inertia_weight)
        else:
            if block_fes:
                ax_w.plot(
                    block_fes,
                    block_w,
                    color="#ff7f0e",
                    linewidth=1.4,
                    label="Inertia weight w" if not labeled else None,
                )
                labeled = True
                block_fes = []
                block_w = []

    if block_fes:
        ax_w.plot(
            block_fes,
            block_w,
            color="#ff7f0e",
            linewidth=1.4,
            label="Inertia weight w" if not labeled else None,
        )

    ax_w.set_xlabel("Fitness Evaluations (FEs)")
    ax_w.set_ylabel("Inertia (w)")
    ax_w.set_ylim(0.35, 0.95)
    ax_w.grid(True, linestyle="--", alpha=0.4)
    ax_w.legend(loc="upper right")

    plt.tight_layout()

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()

    return fig


def plot_runway_gantt(
    problem: ALPInstance,
    result: SolverResult,
    instance_name: str,
    seed: Optional[int] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
) -> plt.Figure:
    """Plots the multi-runway landing Gantt chart with [E_k, L_k], T_k, x_k, and separations."""
    n_aircraft = problem.num_aircraft
    n_runways = problem.num_runways
    runways = result.solution.runways
    actual_times = result.solution.position

    fig_height = max(4.2, 2.4 * n_runways + 1.2)
    fig, ax = plt.subplots(figsize=(13, fig_height))

    # Stagger tracks inside each runway lane to keep overlapping [E_k, L_k] bars legible
    num_tracks = 5 if n_aircraft >= 30 else 4
    track_offsets = np.linspace(-0.28, 0.28, num_tracks)
    label_fontsize = 7 if n_aircraft >= 30 else 8.5

    for r in range(n_runways):
        # Subtle alternating lane background
        ax.axhspan(
            r - 0.45,
            r + 0.45,
            color="#f4f6f8" if r % 2 == 0 else "#ffffff",
            zorder=0,
        )
        ax.axhline(r, color="#cfd8dc", linestyle=":", linewidth=1.0, zorder=1)

        assigned = np.where(runways == r)[0]
        if assigned.size == 0:
            continue

        order = np.lexsort((assigned, actual_times[assigned]))
        ordered_ac = assigned[order]

        for seq_idx, ac in enumerate(ordered_ac):
            y_pos = r + track_offsets[seq_idx % num_tracks]
            e_k = float(problem.earliest_times[ac])
            t_k = float(problem.target_times[ac])
            l_k = float(problem.latest_times[ac])
            x_k = float(actual_times[ac])

            # 1. Allowable time window [E_k, L_k]
            ax.plot(
                [e_k, l_k],
                [y_pos, y_pos],
                color="#90caf9",
                linewidth=4.0,
                alpha=0.35,
                solid_capstyle="butt",
                zorder=2,
            )

            # 2. Shift segment connecting T_k to x_k
            ax.plot(
                [t_k, x_k],
                [y_pos, y_pos],
                color="#455a64",
                linewidth=1.2,
                zorder=3,
            )

            # 3. Ideal target time T_k (diamond)
            ax.scatter(
                [t_k],
                [y_pos],
                marker="D",
                s=26,
                facecolor="white",
                edgecolor="#37474f",
                linewidth=1.1,
                zorder=4,
            )

            # 4. Scheduled landing time x_k (bold dot)
            ax.scatter(
                [x_k],
                [y_pos],
                marker="o",
                s=38,
                color="#0d47a1",
                zorder=5,
            )

            # Vertical guide from staggered track down to runway centerline
            ax.plot(
                [x_k, x_k],
                [y_pos, r],
                color="#90a4ae",
                linestyle="--",
                linewidth=0.7,
                alpha=0.7,
                zorder=2,
            )

            # Staggered aircraft label
            v_offset = 0.055 if (seq_idx % 2 == 0) else -0.075
            ax.text(
                x_k,
                y_pos + v_offset,
                f"AC{ac}",
                fontsize=label_fontsize,
                ha="center",
                va="bottom" if v_offset > 0 else "top",
                color="#1a237e",
                zorder=6,
            )

            # 5. Minimum separation buffer S_{ac, next} on the runway centerline
            if seq_idx < ordered_ac.size - 1:
                next_ac = ordered_ac[seq_idx + 1]
                x_next = float(actual_times[next_ac])
                req_sep = float(problem.separation_matrix[ac, next_ac])
                is_violated = (x_next - x_k) < (req_sep - problem.tolerance)

                rect_color = "#d62728" if is_violated else "#2ca02c"
                rect_alpha = 0.65 if is_violated else 0.32
                rect = mpatches.Rectangle(
                    (x_k, r - 0.07),
                    width=req_sep,
                    height=0.14,
                    facecolor=rect_color,
                    edgecolor=rect_color if is_violated else "none",
                    alpha=rect_alpha,
                    zorder=3,
                )
                ax.add_patch(rect)

    x_min = float(np.min(problem.earliest_times))
    x_max = float(max(np.max(problem.latest_times), np.max(actual_times)))
    margin = 0.02 * max(1.0, x_max - x_min)
    ax.set_xlim(x_min - margin, x_max + margin)

    ax.set_ylim(-0.55, n_runways - 0.45)
    ax.set_yticks(range(n_runways))
    ax.set_yticklabels([f"Runway {r}" for r in range(n_runways)])
    ax.set_xlabel("Time")

    status_str = "FEASIBLE" if result.is_feasible else "INFEASIBLE (FALLBACK)"
    seed_str = f" | Seed={seed}" if seed is not None else ""
    ax.set_title(
        f"Runway Landing Schedule — {instance_name} (R={n_runways}{seed_str}) | "
        f"{status_str} | Pure Cost = {result.pure_cost:.2f}"
    )

    legend_handles = [
        mpatches.Patch(color="#90caf9", alpha=0.45, label="Allowable window [E_k, L_k]"),
        plt.Line2D(
            [0], [0], marker="D", color="w", label="Target time T_k",
            markerfacecolor="white", markeredgecolor="#37474f", markersize=6,
        ),
        plt.Line2D(
            [0], [0], marker="o", color="w", label="Actual landing x_k",
            markerfacecolor="#0d47a1", markersize=7,
        ),
        mpatches.Patch(color="#2ca02c", alpha=0.35, label="Valid separation S_{j,k}"),
        mpatches.Patch(color="#d62728", alpha=0.65, label="Separation violation (fallback)"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", fontsize=8.5)
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)

    plt.tight_layout()

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()

    return fig