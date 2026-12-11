# Hybrid PSO-GA for the Multi-Runway Aircraft Landing Problem (ALP)

A hybrid metaheuristic solver for the **Multi-Runway Aircraft Landing Problem**, coupling **Particle Swarm Optimization (PSO)** for continuous landing times with a **Steady-State Genetic Algorithm (GA)** for discrete runway assignments.

## Project Structure

```text
.
├── data/                       # OR-Library Airland benchmark instances (airland*.txt)
├── results/
│   ├── comparative/            # Multi-seed CSV logs and summary tables
│   └── plots/                  # Convergence and runway Gantt plots (PNG)
├── src/
│   ├── benchmark.py            # Multi-seed benchmarking & statistical comparison (Wilcoxon, IQR)
│   ├── ga.py                   # Steady-State GA for discrete runway assignments
│   ├── problem.py              # ALP instance parser and constraint/fitness evaluator
│   ├── pso.py                  # Continuous PSO with sawtooth inertia & boundary damping
│   ├── solver.py               # HybridSolver orchestrator and centralized FE tracking
│   ├── swarm.py                # Particle, Swarm initialization, and global memories
│   └── visualization.py        # Convergence curves and multi-runway Gantt charts
├── main.py                     # Runs the full comparative benchmark suite (Hybrid vs. PSO-only)
├── gen_plots.py                # Generates convergence and Gantt plots for selected study cases
├── requirements.txt            # Python dependencies
└── README.md
```

## Setup & Installation

1. **Python version:** Python `3.10+` is recommended.
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Download the OR-Library Airland instances:**
   * Download the static Aircraft Landing Problem benchmark files (`airland1.txt` through `airland8.txt`) from the [OR-Library Aircraft Landing page](https://people.brunel.ac.uk/~mastjjb/jeb/orlib/airlandinfo.html) (Beasley et al., 2000).
   * Place the `.txt` files inside the `data/` directory. The default benchmark suite requires at least:
     * `data/airland1.txt` ($N = 10$)
     * `data/airland2.txt` ($N = 15$)
     * `data/airland6.txt` ($N = 30$)
     * `data/airland8.txt` ($N = 50$)

## Usage

### 1. Run the Comparative Benchmark Suite
Executes 20 independent seeds (`0..19`) comparing **Hybrid PSO-GA** against the **PSO-only ablation** across 8 `(instance, R)` scenarios, prints the comparative table (including gaps to exact MILP optima and paired Wilcoxon p-values), and exports all CSV files to `results/comparative/`:

```bash
python main.py
```

### 2. Generate Study-Case Plots
Generates convergence curves (with sawtooth inertia profiles) and multi-runway Gantt schedules for selected instances and seeds, saving them in `results/plots/`:

```bash
python gen_plots.py
```

*(Note: verify that `data_dir` and `plots_dir` in `gen_plots.py` point to `PROJECT_ROOT / "data"` and `PROJECT_ROOT / "results" / "plots"` if you run the script directly from the project root.)*

## Problem Formulation

Given $N$ aircraft ($A_1, \dots, A_N$) sorted chronologically by target landing time $T_k$ and $R$ available runways:
* **Decision variables:** assigned runway $r_k \in \{0, \dots, R-1\}$ and landing time $x_k \in [E_k, L_k]$ for each aircraft $k$.
* **Objective:** minimize total earliness/lateness cost relative to $T_k$ while respecting runway separation constraints $S_{jk}$ between any pair $(j, k)$ landing on the same runway ($j$ before $k$).

## Architecture Overview

Each individual encodes a discrete runway vector ($r$) and continuous PSO vectors for landing times ($x$), velocities ($v$), and personal best ($p_{\text{best}}$), sharing a global best ($g_{\text{best}}$).

1. **Initialization ($t = 0$):**
   * Runways are assigned uniformly at random across $R$.
   * Landing times $x_k(0)$ are sampled from a truncated Normal distribution centered at $T_k$ ($\sigma_k = \alpha(L_k - E_k)$, $\alpha \in [0.10, 0.20]$) strictly within $[E_k, L_k]$.
   * Initial velocities $v_k(0)$ are sampled uniformly in $[-v_{\max,k}, +v_{\max,k}]$, with $v_{\max,k} = \beta(L_k - E_k)$ ($\beta \in [0.10, 0.20]$).
2. **Phase A — Continuous PSO Block ($K = 20$ iterations):**
   * Standard velocity/position updates using *blind* $g_{\text{best}}$ attraction and $c_{\text{cog}} = c_{\text{soc}} = 1.49445$.
   * **Sawtooth Inertia Decay ($w$):** decays linearly from $w_{\text{peak}}$ to $w_{\min} = 0.4$ within each $K$-step block, while $w_{\text{peak}}$ decays linearly across cycles from $0.9$ down to $0.55\text{–}0.60$.
   * **Boundary Damping:** out-of-window positions are clamped to $[E_k, L_k]$ and the corresponding velocity is inverted and damped ($v_k \leftarrow -r \cdot v_k$, $r \sim \mathcal{U}(0,1)$).
3. **Phase B — Steady-State GA Step:**
   * **Selection & Recombination:** tournament selection ($t \in \{2, 3\}$, distinct parents $P_1 \neq P_2$) followed by temporal *one-point crossover*.
   * **Mutation:** random resetting of runway assignments with per-aircraft probability $p_m \approx 1/N$.
   * **Offspring Reset & Replacement:** children inherit $x$ at the crossover cut point, reset $v = 0$ and $p_{\text{best}} = x_{\text{child}}$, and replace the worst $10\%$ of the swarm.
4. **Constraint Handling & Fallback:**
   * Separation violations $v_{jk} = S_{jk} - (x_k - x_j) > 0$ incur a mixed static penalty $\text{Penalty}_{jk} = M_{\text{fixed}} + M_{\text{prop}} \cdot v_{jk}$.
   * A passive tracker (`best_feasible`) records the lowest-cost zero-violation schedule independently of penalized $g_{\text{best}}$. If no feasible solution is found at termination, the solver falls back to $g_{\text{best}}$ and flags remaining conflicts.

## Baseline Hyperparameters

| Parameter | Default Value |
| :--- | :--- |
| Swarm size ($P$) | $40$ |
| PSO iterations per cycle ($K$) | $20$ |
| Steady-state replacement | $10\%$ ($4$ worst individuals / $2$ pairs) |
| Penalty weights ($c_{\max} = \max_k(c_{\text{early},k}, c_{\text{late},k})$) | $M_{\text{fixed}} = 50\,c_{\max}$, $M_{\text{prop}} = 5\,c_{\max}$ |
| Stopping budget ($\text{MaxFEs}$) | $\max(30\,000,\; 2000 \cdot N)$ |

## Known Limitations

* **Blind Social Attraction:** $g_{\text{best}}$ pulls continuous landing times toward the global leader regardless of whether an individual assigns an aircraft to a different runway, hindering GA offspring from adapting to less congested runways and creating artificial conflicts.
* **Static Penalty Without Repair:** Separation constraints $S_{jk}$ are enforced solely through a static mixed penalty ($M_{\text{fixed}} + M_{\text{prop}} \cdot v_{jk}$) without explicit repair operators. On high-congestion instances with tightly overlapping time windows (e.g., `airland6`), resolving one conflict often triggers cascading violations on other pairs, trapping the swarm in infeasible local minima.
* **Single-Runway Overhead ($R = 1$):** When only one runway is available, discrete runway mutation is inactive, while steady-state crossover and resetting velocities ($v = 0$) and $p_{\text{best}}$ memories on $10\%$ of the swarm introduce perturbations that slow fine continuous convergence compared to standard PSO.
* **High-Dimensional Scaling ($N \ge 50$):** The linear evaluation budget ($2000 \cdot N$) grows slowly relative to the combinatorial sequence space; on large multi-runway instances (e.g., `airland8`), the solver typically finds feasible schedules but struggles to reach exact MILP optima without local sequence-ordering heuristics.
* **Parameter Coupling:** Balancing discrete exploration and continuous convergence depends on the joint tuning of multiple mechanisms—PSO block length ($K$), sawtooth inertia decay ($w$), steady-state replacement rate, and penalty weights—making performance sensitive to instance structure.