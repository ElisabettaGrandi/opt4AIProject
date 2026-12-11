# Implementation Roadmap: Hybrid PSO-GA for the Multi-Runway Aircraft Landing Problem (ALP)

This roadmap breaks down the implementation into six sequential, self-contained milestones following a **bottom-up approach**. Each step should be implemented and verified independently before moving to the next.

---

## Step 0 — Dataset Selection & Input Parsing

### Goal
Load benchmark ALP instances from disk, parse all aircraft and separation parameters into clean in-memory structures, and apply the chronological preprocessing required by the solver.

### Key Tasks & Logic
1. **Benchmark Selection & Runway Configuration:**
   - Select standard static ALP benchmark files (e.g., OR-Library *Airland* instances `airland1` through `airland13`).
   - Define the number of available runways $R$ as an external experimental parameter (e.g., $R \in \{1, 2, 3, 4\}$), since standard benchmark files define aircraft and separation data independently of runway count.
2. **Raw File Parsing:**
   - Read the total number of aircraft $N$ (and ignore or zero-out the freeze time field if present in standard OR-Library headers).
   - For each aircraft, parse:
     - Earliest allowable landing time $E_k$
     - Ideal target landing time $T_k$
     - Latest allowable landing time $L_k$
     - Unit earliness penalty cost $c_{\text{early}, k}$ (for landing before $T_k$)
     - Unit lateness penalty cost $c_{\text{late}, k}$ (for landing after $T_k$)
     - The $N \times N$ minimum separation matrix $S_{jk}$ (minimum time required between aircraft $j$ and aircraft $k$ when $j$ lands before $k$ on the same runway).
3. **Chronological Ordering & Matrix Permutation:**
   - Sort all $N$ aircraft in ascending order of their ideal target landing time $T_k$ so that $T_1 \le T_2 \le \dots \le T_N$.
   - **Critical Permutation Step:** Reorder both the **rows and columns** of the separation matrix $S_{jk}$ using the exact same sorting permutation applied to the aircraft list, ensuring $S_{jk}$ remains aligned with the new indices.
4. **Precomputing Instance-Derived Constants:**
   - Time window widths: $W_k = L_k - E_k$ for all $k \in \{1, \dots, N\}$.
   - Maximum unit cost: $c_{\max} = \max_k (c_{\text{early}, k}, c_{\text{late}, k})$.
   - Mixed penalty weights:
     - Proportional penalty weight: $M_{\text{prop}} = 5 \cdot c_{\max}$
     - Fixed penalty weight: $M_{\text{fixed}} = 50 \cdot c_{\max}$
   - Per-aircraft velocity bounds: $v_{\max, k} = \beta \cdot (L_k - E_k)$ with $\beta \in [0.10, 0.20]$.

### Edge Cases & Implementation Traps
- **Index misalignment:** Failing to permute $S_{jk}$ after sorting aircraft by $T_k$ will silently corrupt separation checks.
- **Asymmetric separations:** Do not assume $S_{jk} = S_{kj}$; wake-turbulence separation depends on which aircraft leads ($j$) and which follows ($k$).
- **Zero-width windows:** Check whether any instance contains $E_k = T_k = L_k$ ($W_k = 0$), which yields $\sigma_k = 0$ and $v_{\max, k} = 0$.

### Verification Checklist
- [ ] On a small instance (e.g., `airland1` with $N=10$), verify that $E_k \le T_k \le L_k$ holds for every aircraft.
- [ ] Confirm $T_k$ is monotonically non-decreasing across indices $0 \dots N-1$.
- [ ] Spot-check two aircraft before and after sorting to confirm their corresponding entry in $S_{jk}$ moved accurately.

---

## Step 1 — ALP Environment & Fitness Evaluator (The "Judge")

### Goal
Build an isolated evaluation module representing the ALP problem physics and objective function, completely decoupled from the PSO-GA metaheuristic logic.

### Key Tasks & Logic
1. **Pure ALP Objective Cost Calculation:**
   - Given a continuous landing time vector $x = (x_1, \dots, x_N)$:
     - Earliness deviation for aircraft $k$: $\Delta_{\text{early}, k} = \max(0, T_k - x_k)$
     - Lateness deviation for aircraft $k$: $\Delta_{\text{late}, k} = \max(0, x_k - T_k)$
     - Pure objective cost:
       $$\text{Cost}_{\text{pure}}(x) = \sum_{k=1}^{N} \left( c_{\text{early}, k} \cdot \Delta_{\text{early}, k} + c_{\text{late}, k} \cdot \Delta_{\text{late}, k} \right)$$
2. **Runway Grouping & Actual Landing Order:**
   - Partition the $N$ aircraft into $R$ subsets based on their discrete runway assignment vector $r = (r_1, \dots, r_N)$.
   - Within each runway $m \in \{0, \dots, R-1\}$, **sort the assigned aircraft by their actual scheduled landing time $x_k$** (breaking ties deterministically, e.g., by target time $T_k$ or index). *Note: Even though aircraft are globally indexed by $T_k$, PSO updates can temporarily invert landing order on a runway.*
3. **Separation Violation & Mixed Penalty Calculation:**
   - For every runway, inspect pairs $(j, k)$ assigned to that runway where $j$ lands before $k$ ($x_j \le x_k$).
   - Compute the separation violation:
     $$v_{jk} = S_{jk} - (x_k - x_j)$$
   - Whenever $v_{jk} > 0$, accumulate the mixed penalty:
     $$\text{Penalty}_{jk} = M_{\text{fixed}} + M_{\text{prop}} \cdot v_{jk}$$
   - *(Note on transitive vs. adjacent pairs: verify whether $S_{jk}$ satisfies the triangle inequality in your chosen dataset; checking all ordered pairs $(j, k)$ on the same runway guarantees exact compliance even if $S_{ik} > S_{ij} + S_{jk}$.)*
4. **Evaluator Interface & Budget Accounting:**
   - Total penalized fitness:
     $$F(r, x) = \text{Cost}_{\text{pure}}(x) + \sum_{\text{violations}} \text{Penalty}_{jk}$$
   - Return a structured evaluation record containing: `penalized_fitness`, `pure_cost`, `is_feasible` (boolean: zero violations), `total_violation` ($\sum \max(0, v_{jk})$), and the list of conflicting pairs (useful for final fallback diagnostics).
   - Increment the global Fitness Evaluations counter (`FEs += 1`) on every call.

### Edge Cases & Implementation Traps
- **Assuming $T_j < T_k \implies x_j < x_k$:** If aircraft $k$ lands earlier than aircraft $j$ on the same runway ($x_k < x_j$), the separation requirement to check is $S_{kj}$, not $S_{jk}$. Sorting by $x$ per runway before checking pairs prevents this bug.
- **Floating-point tolerance:** Use a tiny numerical epsilon (e.g., $10^{-9}$) when checking $v_{jk} > \epsilon$ to avoid false-positive violations from floating-point rounding.

### Verification Checklist
- [ ] Evaluate a synthetic solution where $x_k = T_k$ for all $k$ on $R=1$ runway: verify $\text{Cost}_{\text{pure}} = 0$ and confirm penalties trigger on overlapping landings.
- [ ] Evaluate a manually spaced feasible schedule: verify `is_feasible == True` and `penalized_fitness == pure_cost`.

---

## Step 2 — Swarm Representation & Initialization ($t = 0$)

### Goal
Define the data structures for the hybrid population and global trackers, and implement the $t=0$ initialization policy.

### Key Tasks & Logic
1. **Individual / Particle Structure (Population Size $P = 40$):**
   - Each of the $P$ particles stores:
     - **Discrete vector:** $r \in \{0, \dots, R-1\}^N$ (runway assignments).
     - **Continuous position:** $x \in \mathbb{R}^N$ (landing times).
     - **Continuous velocity:** $v \in \mathbb{R}^N$.
     - **Personal best memory:** $(p_{\text{best}, r},\; p_{\text{best}, x})$ along with its associated `pbest_fitness`.
     - **Current evaluation state:** `fitness`, `pure_cost`, `is_feasible`.
2. **Global Memories:**
   - **`g_best`:** stores $(g_{\text{best}, r},\; g_{\text{best}, x})$ and `gbest_fitness` corresponding to the lowest **penalized fitness** found across the swarm.
   - **`best_feasible`:** passive tracker storing the solution with the lowest **`pure_cost`** among all evaluated candidates with `is_feasible == True` (initialized to `None` / $\infty$).
3. **Initialization Procedure ($t = 0$):**
   - **Runways ($r$):** Sample each $r_k(0)$ independently and uniformly from $\{0, \dots, R-1\}$.
   - **Landing Times ($x$):** Sample each $x_k(0)$ from a **truncated Normal distribution** centered at $T_k$ with standard deviation $\sigma_k = \alpha \cdot (L_k - E_k)$ (e.g., $\alpha = 0.15$, with $\alpha \in [0.10, 0.20]$). If a sampled value falls outside $[E_k, L_k]$, **resample** until $x_k(0) \in [E_k, L_k]$ rather than clamping.
   - **Velocities ($v$):** Sample each $v_k(0)$ uniformly from $[-v_{\max, k}, +v_{\max, k}]$.
   - **Initial Evaluation & Memory Setup:**
     - Evaluate all $P$ particles (consuming the first $P$ FEs).
     - Set $p_{\text{best}}(0) = (r(0), x(0))$ for each particle.
     - Set $g_{\text{best}}(0)$ to the particle with minimum `fitness`.
     - If any initial particle has `is_feasible == True`, initialize `best_feasible` with the one having the lowest `pure_cost`.

### Edge Cases & Implementation Traps
- **Infinite resampling loop:** If $\sigma_k$ is accidentally misconfigured or $E_k = L_k$, a naive rejection-sampling loop can hang. Handle $E_k = L_k$ explicitly by setting $x_k(0) = T_k$.
- **Decoupled $p_{\text{best}}$ components:** Ensure $p_{\text{best}, r}$ and $p_{\text{best}, x}$ are always saved together as a single coherent solution pair.

### Verification Checklist
- [ ] Generate an initial swarm of $P=40$ particles and assert $E_k \le x_k(0) \le L_k$ and $-v_{\max, k} \le v_k(0) \le v_{\max, k}$ for every particle and aircraft.
- [ ] Verify that `FEs == 40` immediately after initialization.

---

## Step 3 — Continuous PSO Engine (Block of $K$ Iterations)

### Goal
Implement the continuous velocity/position updates, damping boundary conditions, sawtooth inertia weight decay, and memory updates for a block of $K = 20$ iterations.

### Key Tasks & Logic
1. **Damped Cyclic Inertia Weight ($w$ — Sawtooth Schedule):**
   - Track progress ratio $\rho = \text{FEs} / \text{MaxFEs} \in [0, 1]$.
   - **Global cycle peak (at the start of each GA cycle):**
     $$w_{\text{peak}} = w_{\max} - \rho \cdot (w_{\max} - w_{\text{peak,end}})$$
     with $w_{\max} = 0.9$ and $w_{\text{peak,end}} \in [0.55, 0.60]$.
   - **Local step decay (for step $\kappa \in \{0, 1, \dots, K-1\}$ within the block):**
     $$w(\kappa) = w_{\text{peak}} - \frac{\kappa}{\max(1, K - 1)} \cdot (w_{\text{peak}} - w_{\min})$$
     with $w_{\min} = 0.4$.
2. **Velocity & Position Update (Blind $g_{\text{best}}$ Baseline):**
   - Using $c_{\text{cog}} = c_{\text{soc}} = 1.49445$ and independent uniform random vectors $r_1, r_2 \sim \mathcal{U}(0, 1)^N$:
     $$v_k \leftarrow w(\kappa) \cdot v_k + c_{\text{cog}} \cdot r_{1, k} \cdot (p_{\text{best}, x, k} - x_k) + c_{\text{soc}} \cdot r_{2, k} \cdot (g_{\text{best}, x, k} - x_k)$$
   - Clamp each velocity component $v_k$ to $[-v_{\max, k}, +v_{\max, k}]$.
   - Update landing times: $x_k \leftarrow x_k + v_k$.
3. **Boundary Conditions (Damping):**
   - For each aircraft $k$:
     - If $x_k < E_k$: set $x_k = E_k$ and damp/invert velocity via $v_k \leftarrow -r_{\text{rand}} \cdot v_k$, with $r_{\text{rand}} \sim \mathcal{U}(0, 1)$.
     - If $x_k > L_k$: set $x_k = L_k$ and damp/invert velocity via $v_k \leftarrow -r_{\text{rand}} \cdot v_k$, with $r_{\text{rand}} \sim \mathcal{U}(0, 1)$.
     - Leave velocities of aircraft inside $[E_k, L_k]$ untouched.
4. **Evaluation & Memory Synchronization:**
   - Before evaluating each particle, check if `FEs >= MaxFEs` (to strictly respect the computational budget).
   - Evaluate $(r, x)$:
     - If `fitness < pbest_fitness`: update $p_{\text{best}, r} \leftarrow r$, $p_{\text{best}, x} \leftarrow x$, and `pbest_fitness`.
     - If `fitness < gbest_fitness`: update $g_{\text{best}}$ and `gbest_fitness`.
     - If `is_feasible` and `pure_cost < best_feasible.pure_cost`: update `best_feasible`.

### Edge Cases & Implementation Traps
- **Copying arrays by reference:** When updating $p_{\text{best}}$ or $g_{\text{best}}$, always store deep copies of $r$ and $x$ so subsequent in-place PSO updates do not overwrite stored memories.
- **Velocity clamping order:** Clamp $v_k$ to $[-v_{\max, k}, +v_{\max, k}]$ *before* updating $x_k$, and apply damping *after* detecting an $[E_k, L_k]$ boundary breach.

### Verification Checklist
- [ ] Run the PSO block alone (with GA disabled and fixed initial runways) for $200$ iterations on a test instance: verify `gbest_fitness` decreases smoothly and no landing time ever leaves $[E_k, L_k]$.
- [ ] Confirm $w$ decays from $w_{\text{peak}}$ to $0.4$ over $K=20$ steps and resets at the next block with a slightly lower $w_{\text{peak}}$.

---

## Step 4 — Discrete GA Operators & Steady-State Hybrid Cycle

### Goal
Implement the steady-state genetic operators (Selection, Temporal One-Point Crossover, Random Resetting Mutation, Offspring Initialization, and Worst-Particle Replacement) and connect them into the main hybrid loop.

### Key Tasks & Logic
1. **Main Hybrid Control Loop:**
   - Define stopping budget $\text{MaxFEs} = \max(30\,000,\; 2000 \cdot N)$.
   - While `FEs < MaxFEs` (and optional early stop `best_feasible.pure_cost > 0`):
     - Execute **Phase A**: $K = 20$ continuous PSO iterations.
     - If `FEs < MaxFEs`, execute **Phase B**: 1 steady-state GA step.
2. **Steady-State GA Pipeline (Replacing $10\%$ of $P = 40 \implies 4$ offspring from $2$ parent pairs):**
   - Repeat twice (for $2$ parent pairs producing $4$ offspring total):
     1. **Parent Selection (Tournament Selection without Duplicates):**
        - Sample $t \in \{2, 3\}$ distinct individuals uniformly from the swarm and pick the one with the lowest `fitness` as $P_1$.
        - Sample $t$ distinct individuals from the remaining $P - 1$ swarm members (excluding $P_1$) and pick the winner as $P_2$, guaranteeing $P_1 \neq P_2$.
     2. **Temporal One-Point Crossover:**
        - Draw a random cut point $c \in \{1, \dots, N - 1\}$.
        - Construct Child 1 by concatenating indices $[0 \dots c-1]$ from $P_1$ and $[c \dots N-1]$ from $P_2$ for **both** the runway vector $r$ and the landing time vector $x$.
        - Construct Child 2 symmetrically using $[0 \dots c-1]$ from $P_2$ and $[c \dots N-1]$ from $P_1$.
     3. **Discrete Mutation (Random Resetting):**
        - Set mutation rate $p_m = 1 / N$.
        - For each child and each aircraft $k \in \{0, \dots, N-1\}$, with independent probability $p_m$, replace $r_k$ with a new runway $r'_k \neq r_k$ chosen uniformly at random from the remaining $R - 1$ runways.
        - Keep the inherited landing time $x_k$ unchanged (letting the next PSO block resolve any resulting separation conflict).
     4. **Offspring Continuous State & Evaluation:**
        - Initialize offspring velocity vector to zero: $v = \mathbf{0}$.
        - Evaluate each offspring (consuming $1$ FE per offspring, respecting `MaxFEs`) and update `best_feasible` and $g_{\text{best}}$ if improved.
        - Set offspring personal memory to its initial state: $p_{\text{best}, r} = r_{\text{child}}$, $p_{\text{best}, x} = x_{\text{child}}$, and `pbest_fitness = child.fitness`.
   - **Steady-State Replacement:**
     - Rank the current $P = 40$ swarm particles by `fitness` in descending order (worst first).
     - Replace the $4$ worst particles in the swarm with the $4$ newly created offspring.

### Edge Cases & Implementation Traps
- **Single-runway edge case ($R = 1$):** If testing $R = 1$, there are $R - 1 = 0$ alternative runways; skip discrete mutation (or assert $R \ge 2$ for multi-runway experiments).
- **Budget overshoot during GA step:** Check `FEs < MaxFEs` before evaluating each offspring; if budget runs out mid-step, only insert evaluated offspring into the swarm.
- **Replacing $g_{\text{best}}$:** Because only the $4$ worst particles are replaced, $g_{\text{best}}$ is naturally preserved in the swarm (elitism by construction).

### Verification Checklist
- [ ] Run a full hybrid cycle on `airland1` ($N=10$, $R=2$) and verify swarm size remains $P=40$ after every GA step.
- [ ] Log parent indices to confirm $P_1 \neq P_2$ in every tournament pair.
- [ ] Verify that `FEs` terminates cleanly at $\text{MaxFEs}$ and `best_feasible` never degrades over time.

---

## Step 5 — Experimental Validation, Fallback Reporting & Graphical Output

### Goal
Execute multi-seed experimental benchmarks, implement the final output/fallback diagnostic report, and build clear graphical visualizations to inspect convergence and runway schedules.

### Key Tasks & Logic
1. **Experimental Execution Protocol:**
   - Run multiple independent trials (e.g., $15$ to $30$ runs with distinct random seeds) per test instance and runway count $R$.
   - Record per-run metrics: best feasible pure cost, final penalized fitness, feasibility success flag (`best_feasible is not None`), FE at first feasible solution, and wall-clock execution time.
   - Aggregate across runs: Best, Median, Mean, Standard Deviation, and Feasibility Rate ($\%$).
2. **Terminal Output & Fallback Diagnostic Policy:**
   - **Case A — Feasible Solution Found (`best_feasible is not None`):**
     - Output `best_feasible` as the final schedule, reporting total pure earliness/lateness cost, per-runway aircraft sequence, and individual landing times $x_k$ vs. $T_k$.
   - **Case B — No Feasible Solution Found (`best_feasible is None`):**
     - Fall back to $g_{\text{best}}$ and print an explicit **Decision-Support Violation Report** detailing every conflicting pair $(j, k)$, its assigned runway $r$, scheduled times $(x_j, x_k)$, required separation $S_{jk}$, actual gap $(x_k - x_j)$, and exact violation $v_{jk}$.
3. **Graphical Output 1 — Convergence & Sawtooth Dynamics Plot:**
   - **X-axis:** Fitness Evaluations (`FEs` from $0$ to `MaxFEs`).
   - **Y-axis:** Cost / Fitness (log scale or dual-axis if initial penalties are orders of magnitude larger than pure cost).
   - **Curves:**
     - Penalized `gbest_fitness` over time.
     - Pure `best_feasible.pure_cost` over time (starting from the exact FE where the first feasible solution is discovered, highlighted with a marker).
   - *(Optional diagnostic subplot)*: Inertia weight $w$ over `FEs` to visually confirm the damped sawtooth profile.
4. **Graphical Output 2 — Multi-Runway Landing Gantt / Timeline Chart:**
   - **X-axis:** Time (covering $\min_k E_k$ to $\max_k L_k$).
   - **Y-axis:** Discrete horizontal lanes for Runways $1 \dots R$.
   - **Visual Elements per Aircraft $k$:**
     - **Allowable window $[E_k, L_k]$:** light, semi-transparent horizontal range bar.
     - **Ideal target time $T_k$:** vertical tick or diamond marker on the bar.
     - **Scheduled landing time $x_k$:** bold dot/pin connected to $T_k$ (visually showing earliness/lateness shift).
     - **Minimum separation buffer:** shaded safety block immediately following $x_k$ of length $S_{k, \text{next}}$ (distance to the next aircraft on the same runway), colored green/blue when valid and **highlighted in red** if any separation overlap exists in fallback mode.

### Edge Cases & Implementation Traps
- **Plotting infeasible runs:** In convergence plots, handle runs where `best_feasible` remains `None` gracefully (do not crash when plotting the feasible curve).
- **Cluttered labels on large $N$:** For larger instances ($N \ge 30$), stagger aircraft ID labels vertically on the Gantt chart or display $[E_k, L_k]$ windows on hover/selected lanes so labels remain readable.

### Verification Checklist
- [ ] Visually inspect the Gantt chart of a feasible solution: verify every dot $x_k$ lies inside its $[E_k, L_k]$ bar and no safety separation block overlaps the next landing on the same runway.
- [ ] Intentionally test a tight single-runway bottleneck ($R=1$ on a dense instance) to verify that fallback violation alerts and red overlap highlights render accurately.