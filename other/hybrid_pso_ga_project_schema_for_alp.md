# Hybrid PSO-GA for the Aircraft Landing Problem (Multi-Runway)

This document outlines the complete baseline architecture for the Hybrid PSO-GA solver, leaving only the experimental benchmark plan (Section 7) to be finalized before testing.

## 1. Problem Definition (ALP Environment)

- **Aircraft:** $N$ aircraft ($A_1, \dots, A_N$) ordered chronologically by target time $T_k$.
- **Parameters for each aircraft $k$:**
  - Allowable time window: $[E_k, L_k]$
  - Ideal landing time: $T_k$
  - Unit costs for early and late arrival with respect to $T_k$
- **Minimum separation:** matrix $S_{jk}$ between aircraft $j$ and aircraft $k$ landing on the same runway.
- **Runways:** $R$ available runways.

## 2. Particle / Individual Representation

Each element of the population combines two search spaces:

- **Discrete Part (GA):** vector of length $N$ containing the index of the runway assigned to each aircraft.
- **Continuous Part (PSO):**
  - Position $x$: vector of length $N$ representing landing times ($x_k \in [E_k, L_k]$).
  - Velocity $v$: vector of length $N$.
  - Local memory $p_{best}$: best configuration found so far by the individual particle.
- **Global Memory:** $g_{best}$ shared across the swarm.

## 3. Fitness Function and Constraint Handling

- **Objective:** minimize early/late arrival costs relative to $T_k$ plus any penalties.
- **Time window constraints $[E_k, L_k]$:** handled directly via PSO *boundary conditions*.
- **Separation constraints $S_{jk}$:** handled via a **mixed penalty** (fixed + proportional).
  - For every pair $(j, k)$ on the same runway where $j$ lands before $k$, if the violation $v_{jk} = S_{jk} - (x_k - x_j) > 0$:

    $$
    \text{Penalty}_{jk} = M_{\text{fixed}} + M_{\text{prop}} \cdot v_{jk}
    $$

- **Feasible Solution Tracking & Fallback Policy:**
  - **Passive Best-Feasible Tracker (`best_feasible`):** Alongside $g_{best}$ (which follows the penalized fitness to guide swarm exploration), the algorithm passively tracks the best zero-violation solution found so far (minimizing pure ALP earliness/lateness cost).
  - **Output & Fallback:** At termination, if at least one feasible solution was found, `best_feasible` is returned. Otherwise, the algorithm falls back to $g_{best}$ and explicitly reports all remaining separation violations (conflicting aircraft pairs $(j, k)$, assigned runway, and violation amount $v_{jk}$) as decision-support alerts.

## 4. Swarm Initialization ($t = 0$)

- **Feasibility Policy:** Time window constraints $[E_k, L_k]$ are strictly enforced at initialization. Separation constraints $S_{jk}$ are not enforced at $t = 0$ and are handled through the fitness penalty.
- **Discrete Component (Runways):** Each aircraft is randomly assigned to one of the $R$ runways with uniform probability.
- **Continuous Component — Landing Times ($x$):** For each aircraft $k$, $x_k(0)$ is sampled from a Gaussian distribution centered at the target time $T_k$:
  - $\sigma_k = \alpha \cdot (L_k - E_k)$, with $\alpha \in [0.10, 0.20]$ (e.g., $\alpha = 0.15$).
  - Values falling outside $[E_k, L_k]$ are **resampled** (truncated Normal) rather than clamped, avoiding particle accumulation on the boundaries (especially when $T_k$ is close to $E_k$).
- **Continuous Component — Velocities ($v$):** For each aircraft $k$, $v_k(0)$ is sampled uniformly in $[-v_{\max, k}, +v_{\max, k}]$, where:
  - $v_{\max, k} = \beta \cdot (L_k - E_k)$, with $\beta \in [0.10, 0.20]$.
  - The same $v_{\max, k}$ is reused as the velocity bound during PSO updates.
- **Memories ($p_{best}, g_{best}$):** Each particle starts with $p_{best}(0) = x(0)$ (paired with its initial runway vector), and $g_{best}(0)$ is initialized to the best-performing particle in the initial swarm.

## 5. Hybrid Cycle Dynamics (Steady-State)

The algorithm alternates blocks of $K$ continuous PSO iterations with one discrete GA step.

### Phase A: PSO Block ($K$ iterations)

- **Social attraction (Baseline):** *blind* $g_{best}$ (the entire swarm follows the global $g_{best}$).
- **Inertia Weight ($w$) — Damped Cyclic Decay (Sawtooth):**
  - **Global level (across GA cycles):** At the start of each cycle, the initial peak $w_{\text{peak}}$ decays linearly from $w_{\max} = 0.9$ down to a final upper bound $w_{\text{peak,end}} \in [0.55, 0.60]$ (kept strictly above $w_{\min}$) as the optimization budget is consumed.
  - **Local level (within each block of $K$ PSO steps):** $w$ decreases linearly from the cycle's $w_{\text{peak}}$ down to $w_{\min} = 0.4$.
  - *Rationale:* Resets give newly generated GA offspring enough momentum to resolve separation conflicts, while progressively lowering $w_{\text{peak}}$ prevents destabilizing surviving particles in later stages without completely freezing late offspring.
- **Acceleration Coefficients:** Balanced standard defaults, $c_{\text{cog}} = c_{\text{soc}} = 1.49445$, ensuring equal average pull toward personal memory ($p_{\text{best}}$) and swarm leader ($g_{\text{best}}$) without starving newly generated GA offspring of initial social movement.
- **Boundary Conditions (Damping):** If a PSO update pushes an aircraft's landing time $x_k$ outside its allowable window $[E_k, L_k]$:
  - The position $x_k$ is clamped to the violated boundary ($E_k$ or $L_k$).
  - The corresponding velocity component is inverted and **damped**: $v_k \leftarrow -r_{\text{rand}} \cdot v_k$, with $r_{\text{rand}} \sim \mathcal{U}(0, 1)$ (while the velocities of the other aircraft remain unchanged).
  - *Rationale:* Prevents particles from getting stuck on the window limits (as in absorbing) while avoiding rigid, overly aggressive oscillations inside narrow windows (as in pure reflecting).

### Phase B: GA Step (Steady-State)

- **Parent Selection (Tournament Selection):**
  - **Tournament Size:** Small ($t \in \{2, 3\}$) to maintain moderate selection pressure, balancing the implicit pressure of steady-state worst-particle replacement and preserving discrete runway diversity.
  - **Duplicate Avoidance:** Enforce $P_1 \neq P_2$ for each parent pair (e.g., excluding $P_1$ from the second tournament or re-running it) to ensure meaningful recombination and avoid wasting replacement slots on clones.
  - *Rationale:* Tournament selection provides rank-based pressure without needing fitness scaling, making it naturally suited for minimization and immune to the large scale jumps caused by separation penalties.
- **Crossover:** temporal *one-point crossover* (leverages chronological ordering by $T_k$ to confine potential conflicts to the cut point).
- **Discrete Mutation (Random Resetting):**
  - **Operator:** For each aircraft $k$ in an offspring, independently with probability $p_m$, its assigned runway $r_k$ is changed to a different runway $r'_k \neq r_k$ chosen uniformly at random among the remaining $R - 1$ runways.
  - **Mutation Rate:** Scaled with problem size, $p_m \approx \frac{1}{N}$ (on average 1 aircraft mutated per offspring, naturally allowing occasional 0-mutation or multi-aircraft jumps without overwhelming the PSO).
  - **Interaction with Continuous Part:** The mutated aircraft retains its inherited landing time $x_k$; any resulting separation conflict on the new runway is resolved by the PSO over the subsequent $K$ iterations.
- **Initialization of offspring's continuous part:**
  - $x$: inherited from parents using the same crossover cut point.
  - $v$: reset to zero ($v = 0$).
  - $p_{best}$: reset to the offspring's new position ($p_{best} = x_{\text{child}}$).
- **Replacement:** replace a small fraction of the worst-performing particles in the swarm.

## 6. Cycle Parameters, Stopping Criterion & Penalty Weights (Baseline Defaults)

- **Structural Parameters:**
  - **Swarm Size:** $P = 40$.
  - **PSO Block Length:** $K = 20$ iterations per GA cycle.
  - **Steady-State Replacement Rate:** $10\%$ of the swarm replaced per GA step ($4$ worst particles replaced by $2$ parent pairs).
- **Penalty Weights (Instance-Scaled):** Anchored to the maximum unit earliness/lateness cost of the instance, $c_{\max} = \max_k(c_{\text{early}, k}, c_{\text{late}, k})$:
  - $M_{\text{prop}} = 5 \cdot c_{\max}$
  - $M_{\text{fixed}} = 50 \cdot c_{\max}$
- **Stopping Criterion:** Maximum number of fitness evaluations, $\text{MaxFEs} = \max(30\,000,\; 2000 \cdot N)$, ensuring fair comparisons across variants and direct integration with the linear global decay of $w_{\text{peak}}$. *(Optional trivial early stop if a feasible solution with objective cost $0$ is reached.)*

## 7. Future Variants and Experimental Plan (Optional)

Ideas already identified to be tested only after validating the baseline:

- **Social attraction:** *filtered social attraction* or *discrete part feels* $g_{best}$.
- **Conflict management:** introduce a post-PSO *repairing rule*.
- **Offspring initialization:** test random $x$ or random initial $v$.
- **\[To be defined\] Benchmarks and comparisons:** which instances to test on (e.g., OR-Library) and which baseline to compare the hybrid against (e.g., mutation-only version without crossover).