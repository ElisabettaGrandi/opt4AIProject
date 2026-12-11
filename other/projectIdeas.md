# Project Ideas
## Hybrid PSO-GA
### Flight Route 
 * **Discrete Part --> GA**: waypoints
 * **Continuous Part --> PSO**: speed, coordinates

**Fitness**: minimize fuel consumption

### RSP (Runway Scheduling Problem) / ALP (Aicraft Landing Problem)
 * **Discrete Part --> GA**: aircraft a assigned to runway r
 * **Continuous Part --> PSO**: takeoff/landing time t<sub>a</sub>(inside a's temporal window [E<sub>a</sub>, L<sub>a</sub>], aiming to T<sub>a</sub>)

**Fitness**: minimize early/late takeoffs/landings, respecting separation constraints between aircafts

usare solo mutazione per la parte discreta?


## Selected Project → Aircraft Landing Problem

N aircrafts, $A_1, A_2, ... A_N$, each one having:
* $[E_k, L_k]$, an allowed temporal window
* $T_k$, the ideal time
* $S_{jk}$, minimum separation time

R runways

N-long vector containing aircrafts' assigned runway

### Focus points
#### attraction towards $g_{best}$
If $g_{best}$ is put on runway $a$ and aircraft $i$ is on runway $b$, $x_i$ will be calculated on $a$'s times/traffic

* **blind $g_{best}$**: each aircraft has a target time $T_k$ and $g_{best}$ can be a reasonable value; can introduce **conflicts** due to separation times (if the tunway changes, it has to adapt to its aircrafts' times)
* **filtered social attraction**: global $g_{best}$, but in the velocity formula, the social attraction is only towards particles in the same runway of $g_{best}$; if the particle has few aircrafts on the same runway of $g_{best}$, it almost losses all of its social attraction
* **local leaders $l_{best}$**: each particle only looks in a discrete neighborhood (particles that has a very similar runway assignment); each configuration group optimizes without being disturbed, BUT slow convergence + single configurations (= no neighbor to follow)
* **discrete part feels $g_{best}$**: in addition to the mutation, each particle can move closer its runway assignment to the $g_{best}$'s one with a low probability; convergence towards a good discrete assignment, BUT if the probability is too high, there is the risk of an early-convergence 

**IDEA**: start with the **baseline** (first one), and then implement 2 or 4 if there is time;

conflicts management: introduce a penalty on the fitness function to guide PSO away from that solution; if there is time, introduce a repairing rule right after a PSO-step

#### temporal conflicts after a discrete mutation
If the runway is changed (discrete mutation) a time-conflict can be caused and the fitness value will decrease; PSO need some iteractions to adjust this conflict → **AVOID** these solutions to be discarded

<i>penalty introduction (consequence of the previous choice)</i>: give the PSO some K iteractions to adjust the configuration and evaluate its potential; NOTE that during these K steps, $p_{best}$ will be based on old runway assignments → has to be managed;

mantaining GA selection: steady-state selection, every K PSO steps, a small part of the swarm (worst ones) will be replaced with a mutation of the best-promising ones; <u>problem</u>: continuous part ($x, v, p_{best}$) are inherited/reset or have to be managed in a different way?

#### crossover

Implementing the crossover can be problematic for the discrete part. 

Based on choices taken, a **one-point crossover** that cuts the temporal line of two parents allows the two parts remaining coherent, with a separation time check to be done only on the joint point; on the other hand a <i>uniform crossover</i> can cause lots of conflicts that have to be resolved; in order to avoid falling in a local optimum there is already the mutation

#### new individuals' continuous part

How should $x, v, p_{best}$ be initalized for a new individual

$x$

* inherit from parents doing the same cut on times vector (pro: separation time respected except ones on the cut; con: child very similar to parents)
* restart from zero (casual between $[E_k, L_k]$ or around $T_k$) (pro: max exploration; con: can PSO find a good scheduling in the $k$ iterations?)

$v$

* reset it to zero (particle moves guided only by attractions; first steps strongly dependent by $g_{best}$)
* randomly initalize it (slight exploration push)

$p_{best}$

* inherit (not the best idea, it is calculaed on an old runway configuration)

* reset on the child $p_{best} = x_{child}$ (each children starts its own story; con: first PSO step $p_{best} - x_{child} = 0$, cognitive component does not act and the first movement depends only on velocity and $g_{best}$)

#### separation constraints penalty

**Mixed penalty** (fixed + proportional): for each violation $v_{jk} = S_{jk} - (x_k - x_j) > 0$, the penalty will be $M_{\text{fixed}} + M_{\text{prop}} \cdot v_{jk}$

ATTENTION to couples to be checked: all couples $(j, k)$ for which $j$ lands before $k$ on the same runway (expensive but avoids to overlook constraints)

#### cycle parameters ($K$, particles to substitute, selection)

### SUM-UP

**Input data (ALP environment)**: $N$ aircraft, ordered chronologically by target time $T_k$, each with an allowable time window $[E_k, L_k]$, unit costs for early/late arrival, and a minimum separation matrix $S_{jk}$. 

**Particle structure**: 
* <u>Discrete component (GA)</u> — a vector of length $N$ containing the index of the runway assigned to each aircraft. 
* <u>Continuous component (PSO)</u> — position $x$ (landing times within $[E_k, L_k]$), velocity $v$, and personal best memory $p_{best}$ (along with a shared global best, $g_{best}$). 

**Hybrid cycle (Steady-State)**: an alternating process consisting of blocks of $K$ iterations of continuous PSO, followed by a GA step that selects parents, applies a one-point temporal crossover and discrete mutation, and replaces the worst-performing particles. 

**Initialization of offspring**: landing times $x$ are inherited based on the crossover cut point, velocity $v$ is set to 0, and $p_{best}$ is reset to the offspring's new position.