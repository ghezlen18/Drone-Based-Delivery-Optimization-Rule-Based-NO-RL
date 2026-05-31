"""
simulated_annealing.py
======================
Simulated Annealing for the Drone-Based Delivery Optimization Problem.

Place this file in the project root, next to:
    data/
    shared/

Usage
-----
# Run on one benchmark instance:
    python simulated_annealing.py --instance I01 --plot

# Run on a custom generated instance:
    python simulated_annealing.py --customers 10 --drones 3 --nfz 1 --seed 42 --plot

# Run on a saved JSON instance:
    python simulated_annealing.py --json data/I05.json

# Run on ALL benchmark instances and write a results CSV:
    python simulated_annealing.py --all --csv results/sa_results.csv

Algorithm Design
----------------
Encoding
    Routes-based: a solution is a list of k lists, one per drone,
    containing the customer indices visited in order (depot excluded).
    Example with n=5 customers and k=2 drones:
        [[3, 1], [5, 4, 2]]
        → Drone 0 visits: depot → 3 → 1 → depot
        → Drone 1 visits: depot → 5 → 4 → 2 → depot

    Why this encoding?
    - Direct and natural: each list IS the route.
    - Easy to apply neighbourhood moves without encode/decode overhead.
    - Feasibility checks (battery, payload, allowed arcs) are trivial.

Initial Solution
    The nearest-neighbour heuristic (from instance_generator) gives a
    good, always-feasible starting point, which lets SA start from a
    known upper bound rather than from a random infeasible solution.

Neighbourhood Moves  (three operators, chosen uniformly at random)
    1. Relocate  — pick a random customer from one drone, insert it at
       the best position in another drone's route.
       Good for rebalancing load between drones.

    2. Swap  — exchange one customer from drone A with one customer from
       drone B. Keeps total customers per drone roughly stable.
       Good for adjusting assignments without changing route lengths.

    3. 2-opt  — reverse a contiguous sub-segment within one drone's
       route. Classic intra-route improvement that eliminates crossings.
       Good for reducing travel distance within a single route.

Acceptance Criterion
    Standard Metropolis criterion:
        - Better solution  →  always accepted.
        - Worse solution   →  accepted with probability exp(-ΔE / T),
          where ΔE = new_energy − current_energy and T is the current
          temperature. This allows escaping local optima early on.

Cooling Schedule
    Geometric cooling: T_new = T * alpha, applied after every iteration.
    Parameters:
        T0    : initial temperature  = 0.15 * nn_energy   (15% slack)
        alpha : cooling rate         = 0.9995             (very slow)
        T_min : stopping temperature = 1e-4               (near zero)
    These values are calibrated so that:
        - At T0, moves that cost ~15% more energy are accepted ~37% of
          the time (exp(-0.15 * nn / T0) ≈ exp(-1) ≈ 0.37).
        - Total iterations ≈ ln(T_min/T0) / ln(alpha) ≈ 17 000 steps,
          fast enough for all 10 benchmark instances.

Repair
    After every neighbourhood move, the resulting routes are checked for
    battery, payload, and allowed-arc feasibility. If a move creates a
    violation, a greedy repair is attempted:
        - For payload/battery: move the heaviest customer from the
          violating drone to the best insertion point on another drone.
        - For forbidden arcs: reorder the route to avoid the bad arc,
          or move the customer to another drone.
    If repair fails, the move is discarded and the current solution is
    kept (no worsening from infeasibility).

Best Solution Tracking
    The best FEASIBLE solution seen across all iterations is stored
    separately and returned at the end, even if SA drifts away from it
    during later exploration phases.

Parameters (all tunable via SA_Config)
    t0            : float  initial temperature  (0 = auto from nn_energy)
    alpha         : float  cooling rate         default 0.9995
    t_min         : float  stopping temperature default 1e-4
    max_iter      : int    hard iteration cap   default 50 000
    penalty_factor: float  penalty weight for infeasible solutions
    seed          : int    random seed (0 = random)

References
----------
- Kirkpatrick, S., Gelatt, C.D., Vecchi, M.P. (1983). Optimization by
  Simulated Annealing. Science, 220(4598), 671-680.
- Osman, I.H. (1993). Metastrategy Simulated Annealing and Tabu Search
  Algorithms for the Vehicle Routing Problem. Annals of OR, 41, 421-451.
- Laarhoven, P.J.M., Aarts, E.H.L. (1987). Simulated Annealing: Theory
  and Applications. Kluwer Academic Publishers.
"""

import argparse
import copy
import csv
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

# ── Project imports ────────────────────────────────────────────────────────────
# Expected project layout:
#   NMO_project/
#     data/
#       instance_generator.py
#     shared/
#       utils.py
#       formulation.py
#     simulated_annealing.py   ← this file (project root)

ROOT = os.path.dirname(os.path.abspath(__file__))

for _p in [ROOT, os.path.join(ROOT, "shared"), os.path.join(ROOT, "data")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from shared.utils import route_total_energy, evaluate_solution
    from data.instance_generator import (
        generate_instance,
        generate_all_instances,
        instance_from_json,
        nearest_neighbor_solution,
        visualize_instance,
    )
except Exception:
    # Fallback: try NMO_project-master subfolder (some zip extractions)
    _alt = os.path.join(ROOT, "NMO_project-master")
    for _p in [_alt, os.path.join(_alt, "shared"), os.path.join(_alt, "data")]:
        if _p not in sys.path:
            sys.path.insert(0, _p)
    from shared.utils import route_total_energy, evaluate_solution
    from data.instance_generator import (
        generate_instance,
        generate_all_instances,
        instance_from_json,
        nearest_neighbor_solution,
        visualize_instance,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Configuration dataclass
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class SA_Config:
    """All Simulated Annealing hyper-parameters in one place."""
    t0            : float = 0.0     # initial temperature; 0 = auto (15% * nn_energy)
    alpha         : float = 0.9995  # geometric cooling rate
    t_min         : float = 1e-4    # stopping temperature
    max_iter      : int   = 50_000  # hard iteration cap
    penalty_factor: float = 5.0     # weight on constraint violations
    seed          : int   = 0       # 0 = use wall-clock time


# ═══════════════════════════════════════════════════════════════════════════════
# Solution energy & feasibility
# ═══════════════════════════════════════════════════════════════════════════════

def solution_cost(routes: List[List[int]],
                  instance: Dict[str, Any],
                  penalty_factor: float) -> float:
    """
    Compute the cost of a solution (lower is better).

    Feasible solutions   → total energy in Wh.
    Infeasible solutions → total energy + penalty_factor * violation_amount.

    The penalty keeps the search exploring even when a move temporarily
    breaks a constraint, but strongly discourages permanently infeasible
    solutions.

    Parameters
    ----------
    routes         : list of lists  (one per drone, depot excluded)
    instance       : problem instance dict
    penalty_factor : float  weight applied to constraint violations

    Returns
    -------
    float  cost value (Wh + penalty)
    """
    battery  = instance['battery']
    max_w    = instance['max_weight']
    demands  = instance['demands']
    allowed  = instance['allowed_arcs']

    total_energy = 0.0
    penalty      = 0.0

    for route in routes:
        if not route:
            continue

        energy = route_total_energy(route, instance)
        total_energy += energy

        # Battery violation
        if energy > battery + 1e-9:
            penalty += (energy - battery)

        # Payload violation
        load = sum(demands[c] for c in route)
        if load > max_w + 1e-9:
            penalty += (load - max_w) * 10.0   # scale: kg vs Wh

        # Forbidden arc violation
        full = [0] + route + [0]
        for s in range(len(full) - 1):
            if (full[s], full[s + 1]) not in allowed:
                penalty += 1000.0              # hard penalty per bad arc

    return total_energy + penalty_factor * penalty


def is_route_feasible(route: List[int], instance: Dict[str, Any]) -> bool:
    """
    Return True if a single drone route satisfies battery, payload,
    and allowed-arc constraints.
    """
    if not route:
        return True

    battery = instance['battery']
    max_w   = instance['max_weight']
    demands = instance['demands']
    allowed = instance['allowed_arcs']

    load = sum(demands[c] for c in route)
    if load > max_w + 1e-9:
        return False

    energy = route_total_energy(route, instance)
    if energy > battery + 1e-9:
        return False

    full = [0] + route + [0]
    for s in range(len(full) - 1):
        if (full[s], full[s + 1]) not in allowed:
            return False

    return True


def is_feasible(routes: List[List[int]], instance: Dict[str, Any]) -> bool:
    """Return True if the full solution is feasible."""
    result = evaluate_solution(routes, instance)
    return result['feasible']


# ═══════════════════════════════════════════════════════════════════════════════
# Repair operator
# ═══════════════════════════════════════════════════════════════════════════════

def repair(routes: List[List[int]],
           instance: Dict[str, Any],
           rng: random.Random) -> List[List[int]]:
    """
    Attempt to fix battery and payload violations using greedy rebalancing.

    For each violating drone:
        1. Identify the customer that contributes the most weight on
           that drone (the "victim").
        2. Try every (drone, position) combination and select the
           insertion that keeps both the receiving drone feasible and
           minimises total added energy.
        3. Apply the move and re-check. Repeat until no violation
           remains or no improvement is possible.

    If repair cannot fix all violations, the partially-repaired routes
    are returned.  The caller decides whether to accept them (the cost
    function penalises remaining violations).

    Parameters
    ----------
    routes   : list of lists  (mutated in place — a deep copy is made)
    instance : dict
    rng      : random.Random  (unused here but kept for API consistency)

    Returns
    -------
    list of lists  (new, possibly repaired routes)
    """
    routes   = copy.deepcopy(routes)
    battery  = instance['battery']
    max_w    = instance['max_weight']
    demands  = instance['demands']
    allowed  = instance['allowed_arcs']
    n_drones = instance['n_drones']

    max_iter = n_drones * len(instance['customers']) * 2

    for _ in range(max_iter):
        # Find the first violating drone
        violator = None
        for k, route in enumerate(routes):
            if not route:
                continue
            load   = sum(demands[c] for c in route)
            energy = route_total_energy(route, instance)

            # Also check for forbidden arcs
            full = [0] + route + [0]
            arc_ok = all((full[s], full[s + 1]) in allowed
                         for s in range(len(full) - 1))

            if load > max_w + 1e-9 or energy > battery + 1e-9 or not arc_ok:
                violator = k
                break

        if violator is None:
            break   # solution is fully feasible

        victim_route = routes[violator]
        if not victim_route:
            break

        # Pick the most expensive customer to relocate (heaviest first)
        victim_c = max(victim_route, key=lambda c: demands[c])

        # Find the best (drone, position) to insert victim_c
        best_k    = None
        best_pos  = None
        best_cost = math.inf

        for k, route in enumerate(routes):
            if k == violator:
                continue
            for pos in range(len(route) + 1):
                trial      = route[:pos] + [victim_c] + route[pos:]
                trial_load = sum(demands[c] for c in trial)
                trial_e    = route_total_energy(trial, instance)

                full   = [0] + trial + [0]
                arcs_ok = all((full[s], full[s + 1]) in allowed
                              for s in range(len(full) - 1))

                if (trial_load <= max_w    + 1e-9 and
                        trial_e    <= battery  + 1e-9 and
                        arcs_ok):
                    if trial_e < best_cost:
                        best_cost = trial_e
                        best_k    = k
                        best_pos  = pos

        if best_k is None:
            break   # cannot relocate victim — stop to avoid infinite loop

        # Apply the move
        routes[violator].remove(victim_c)
        routes[best_k].insert(best_pos, victim_c)

    return routes


# ═══════════════════════════════════════════════════════════════════════════════
# Neighbourhood move operators
# ═══════════════════════════════════════════════════════════════════════════════

def move_relocate(routes: List[List[int]],
                  instance: Dict[str, Any],
                  rng: random.Random) -> List[List[int]]:
    """
    Relocate move: remove one customer from a random drone and insert
    it at the best position on a different random drone.

    Why relocate?
    - Rebalances load between drones.
    - Fixes situations where one drone is overloaded.
    - Often reduces total energy by shortening the longest route.

    If the receiving drone has no feasible insertion position, the move
    is cancelled and the original routes are returned unchanged.

    Parameters
    ----------
    routes   : current solution (not modified — deep copy is made)
    instance : dict
    rng      : random.Random

    Returns
    -------
    new routes (list of lists)
    """
    routes = copy.deepcopy(routes)
    n_drones = instance['n_drones']

    # Pick a non-empty source drone
    non_empty = [k for k, r in enumerate(routes) if r]
    if not non_empty:
        return routes

    src = rng.choice(non_empty)
    if not routes[src]:
        return routes

    # Pick a random customer from source drone
    idx_c   = rng.randrange(len(routes[src]))
    cust    = routes[src][idx_c]

    # Pick a different drone as destination
    others = [k for k in range(n_drones) if k != src]
    if not others:
        return routes
    dst = rng.choice(others)

    # Find the best insertion position in the destination route
    best_pos  = None
    best_cost = math.inf
    for pos in range(len(routes[dst]) + 1):
        trial = routes[dst][:pos] + [cust] + routes[dst][pos:]
        cost  = route_total_energy(trial, instance)

        # Check arc feasibility for the trial route
        full    = [0] + trial + [0]
        arcs_ok = all((full[s], full[s + 1]) in instance['allowed_arcs']
                      for s in range(len(full) - 1))
        if arcs_ok and cost < best_cost:
            best_cost = cost
            best_pos  = pos

    if best_pos is None:
        return routes   # no feasible insertion found — cancel move

    # Apply the move
    routes[src].pop(idx_c)
    routes[dst].insert(best_pos, cust)
    return routes


def move_swap(routes: List[List[int]],
              instance: Dict[str, Any],
              rng: random.Random) -> List[List[int]]:
    """
    Swap move: exchange one random customer from drone A with one random
    customer from drone B (A ≠ B).

    Why swap?
    - Changes customer assignment without altering route lengths.
    - Can improve energy when a customer is closer to another drone's
      current stops.
    - Faster than relocate (no best-position search needed).

    Parameters
    ----------
    routes   : current solution (not modified — deep copy is made)
    instance : dict
    rng      : random.Random

    Returns
    -------
    new routes (list of lists)
    """
    routes = copy.deepcopy(routes)
    n_drones = instance['n_drones']

    # Need at least two non-empty drones
    non_empty = [k for k, r in enumerate(routes) if r]
    if len(non_empty) < 2:
        return routes

    # Pick two distinct drones
    drone_a, drone_b = rng.sample(non_empty, 2)

    # Pick one customer from each
    idx_a = rng.randrange(len(routes[drone_a]))
    idx_b = rng.randrange(len(routes[drone_b]))

    # Swap the two customers
    routes[drone_a][idx_a], routes[drone_b][idx_b] = (
        routes[drone_b][idx_b],
        routes[drone_a][idx_a],
    )
    return routes


def move_2opt(routes: List[List[int]],
              instance: Dict[str, Any],
              rng: random.Random) -> List[List[int]]:
    """
    2-opt move: reverse a random sub-segment within one drone's route.

    Why 2-opt?
    - Eliminates route crossings within a single drone's path.
    - Classic and effective intra-route improvement.
    - Does not change which customers are assigned to which drone —
      only the order of visits.

    Parameters
    ----------
    routes   : current solution (not modified — deep copy is made)
    instance : dict
    rng      : random.Random

    Returns
    -------
    new routes (list of lists)
    """
    routes = copy.deepcopy(routes)

    # Pick a drone with at least 2 customers (otherwise 2-opt is trivial)
    candidates = [k for k, r in enumerate(routes) if len(r) >= 2]
    if not candidates:
        return routes

    k     = rng.choice(candidates)
    route = routes[k]
    n     = len(route)

    # Pick two distinct positions i < j
    i, j = sorted(rng.sample(range(n), 2))

    # Reverse the sub-segment [i..j]
    route[i:j + 1] = reversed(route[i:j + 1])
    routes[k]      = route
    return routes


# ═══════════════════════════════════════════════════════════════════════════════
# Main SA solver class
# ═══════════════════════════════════════════════════════════════════════════════

class SimulatedAnnealingSolver:
    """
    Simulated Annealing solver for the Drone-Based Delivery Problem.

    Parameters
    ----------
    instance : dict   problem instance from instance_generator
    config   : SA_Config  hyper-parameters
    verbose  : bool   print iteration-level progress
    """

    # The three neighbourhood operators, selected uniformly at random
    _MOVES = [move_relocate, move_swap, move_2opt]

    def __init__(self,
                 instance: Dict[str, Any],
                 config  : SA_Config = None,
                 verbose : bool = True):
        self.instance = instance
        self.cfg      = config or SA_Config()
        self.verbose  = verbose

        # Seed random generator
        _seed = (self.cfg.seed if self.cfg.seed != 0
                 else int(time.time() * 1000) % 100_000)
        self.rng = random.Random(_seed)

        # State tracking
        self.best_routes  : Optional[List[List[int]]] = None
        self.best_energy  : float                      = math.inf
        self.history      : List[float]                = []  # best cost per iteration

    # ── Public interface ────────────────────────────────────────────────────

    def solve(self) -> Dict[str, Any]:
        """
        Run the full SA and return the result dict.

        Result keys
        -----------
        best_obj    : float  total energy (Wh) of best feasible solution
        best_routes : list of lists  (one per drone, depot excluded)
        feasible    : bool   True if best_routes satisfies all constraints
        runtime_sec : float
        iterations  : int    actual number of iterations executed
        history     : list   best cost per iteration (for convergence plot)
        """
        t0_wall = time.time()
        cfg      = self.cfg
        instance = self.instance

        # ── 1. Initial solution from nearest-neighbour heuristic ──────────
        current_routes = nearest_neighbor_solution(instance)
        current_routes = repair(current_routes, instance, self.rng)
        current_cost   = solution_cost(current_routes, instance,
                                       cfg.penalty_factor)

        # Keep a copy of the best FEASIBLE solution seen so far
        self._try_update_best(current_routes)

        # ── 2. Set initial temperature ────────────────────────────────────
        # Auto-set: T0 = 15% of the NN solution energy.
        # This means a move that costs 15% more than current is accepted
        # with probability exp(-1) ≈ 37% at the very start, which gives
        # enough exploration without wandering completely at random.
        nn_energy = instance.get('nn_energy', max(current_cost, 1.0))
        T = cfg.t0 if cfg.t0 > 0.0 else 0.15 * max(nn_energy, 1.0)

        if self.verbose:
            print(f"\n{'Iter':>7}  {'Temp':>10}  {'CurCost':>12}  "
                  f"{'BestCost':>12}  {'Move':>10}")
            print("─" * 60)
            print(f"{'0':>7}  {T:>10.4f}  {current_cost:>12.4f}  "
                  f"{self.best_energy:>12.4f}  {'NN-start':>10}")

        # ── 3. Main SA loop ───────────────────────────────────────────────
        iteration    = 0
        accepted     = 0
        log_interval = max(1, cfg.max_iter // 20)   # print ~20 lines

        while T > cfg.t_min and iteration < cfg.max_iter:

            # 3a. Choose and apply a random neighbourhood move
            move_fn     = self.rng.choice(self._MOVES)
            new_routes  = move_fn(current_routes, instance, self.rng)

            # 3b. Attempt repair on the new routes
            new_routes  = repair(new_routes, instance, self.rng)
            new_cost    = solution_cost(new_routes, instance, cfg.penalty_factor)

            # 3c. Metropolis acceptance criterion
            delta = new_cost - current_cost
            if delta < 0 or self.rng.random() < math.exp(-delta / T):
                current_routes = new_routes
                current_cost   = new_cost
                accepted      += 1

            # 3d. Update global best (only accept fully feasible solutions)
            self._try_update_best(current_routes)

            # 3e. Cool down
            T         *= cfg.alpha
            iteration += 1

            self.history.append(self.best_energy)

            # 3f. Progress logging
            if self.verbose and iteration % log_interval == 0:
                print(f"{iteration:>7}  {T:>10.6f}  {current_cost:>12.4f}  "
                      f"{self.best_energy:>12.4f}  "
                      f"{move_fn.__name__.replace('move_', ''):>10}")

        runtime = time.time() - t0_wall

        # ── 4. Final feasibility check ────────────────────────────────────
        feasible = False
        if self.best_routes is not None:
            result   = evaluate_solution(self.best_routes, instance)
            feasible = result['feasible']

        if self.verbose:
            print()
            self._print_result(runtime, feasible, iteration, accepted)

        return {
            'best_obj'    : self.best_energy,
            'best_routes' : self.best_routes,
            'feasible'    : feasible,
            'runtime_sec' : round(runtime, 3),
            'iterations'  : iteration,
            'history'     : self.history,
        }

    # ── Private helpers ────────────────────────────────────────────────────

    def _try_update_best(self, routes: List[List[int]]) -> None:
        """
        Update best solution only if routes are fully feasible AND cheaper.
        Using evaluate_solution (the shared validator) for rigour.
        """
        result = evaluate_solution(routes, self.instance)
        if result['feasible'] and result['total_energy'] < self.best_energy:
            self.best_energy = result['total_energy']
            self.best_routes = copy.deepcopy(routes)

    def _print_result(self, runtime: float, feasible: bool,
                      iterations: int, accepted: int) -> None:
        print("=" * 50)
        print(f"Best energy  : {self.best_energy:.4f} Wh")
        print(f"Routes       : {self.best_routes}")
        print(f"Feasible     : {feasible}")
        print(f"Iterations   : {iterations}")
        print(f"Accepted     : {accepted}  "
              f"({100*accepted/max(iterations,1):.1f}%)")
        print(f"Runtime      : {runtime:.2f} sec")
        print("=" * 50)


# ═══════════════════════════════════════════════════════════════════════════════
# Verification wrapper  (mirrors GA / B&B interface)
# ═══════════════════════════════════════════════════════════════════════════════

def verify_solution(instance: Dict[str, Any],
                    routes  : Optional[List[List[int]]]) -> None:
    """Print a detailed constraint-by-constraint verification report."""
    print("\nVerification")
    print("─" * 40)

    if routes is None:
        print("No solution to verify.")
        return

    result = evaluate_solution(routes, instance)

    for d in result['per_drone']:
        print(f"Drone {d['drone']}: {d['customers']}  "
              f"load={d['load_kg']:.3f} kg  "
              f"energy={d['energy_wh']:.3f} Wh")

    if result['feasible']:
        print("\nAll constraints satisfied — FEASIBLE")
    else:
        print("\nVIOLATIONS:")
        for v in result['violations']:
            print(f"  {v}")

    print(f"Total energy : {result['total_energy']:.4f} Wh")

    if result['collision_report']:
        print(f"Collision warnings: {len(result['collision_report'])}")


# ═══════════════════════════════════════════════════════════════════════════════
# Convergence plot
# ═══════════════════════════════════════════════════════════════════════════════

def plot_convergence(history: List[float],
                     title  : str = "SA Convergence") -> None:
    """Plot best-energy-per-iteration curve."""
    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(9, 4))
        plt.plot(history, color='#D85A30', linewidth=1.2)
        plt.xlabel("Iteration")
        plt.ylabel("Best energy (Wh)")
        plt.title(title)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()
    except ImportError:
        print("matplotlib not available — skipping convergence plot.")


# ═══════════════════════════════════════════════════════════════════════════════
# Run one instance
# ═══════════════════════════════════════════════════════════════════════════════

def run_one(name    : str,
            instance: Dict[str, Any],
            args,
            config  : SA_Config) -> Dict[str, Any]:
    """Run SA on a single instance, print summary, optionally plot."""

    print("\n" + "=" * 60)
    print(f"Simulated Annealing  —  {name}")
    print(f"  n={instance['n_customers']}  k={instance['n_drones']}  "
          f"NFZ={len(instance['no_fly_zones'])}  "
          f"B={instance['battery']:.1f} Wh  "
          f"W={instance['max_weight']:.1f} kg")
    print(f"  T0={'auto' if config.t0 == 0 else config.t0}  "
          f"alpha={config.alpha}  "
          f"T_min={config.t_min}  "
          f"max_iter={config.max_iter}")

    solver = SimulatedAnnealingSolver(instance, config, verbose=True)
    result = solver.solve()

    verify_solution(instance, result['best_routes'])

    if args.plot:
        plot_convergence(result['history'],
                         title=f"{name} — SA convergence")
        if result['best_routes'] is not None:
            visualize_instance(
                instance,
                routes=result['best_routes'],
                title=f"{name} — SA: {result['best_obj']:.2f} Wh",
            )

    return result


# ═══════════════════════════════════════════════════════════════════════════════
# Benchmark runner + CSV output
# ═══════════════════════════════════════════════════════════════════════════════

def run_all(args, config: SA_Config) -> None:
    """Run SA on all 10 standard benchmark instances and optionally save CSV."""
    all_instances = generate_all_instances(verbose=False)
    rows = []

    for name, instance in all_instances.items():
        result = run_one(name, instance, args, config)
        rows.append({
            'instance'    : name,
            'n_customers' : instance['n_customers'],
            'n_drones'    : instance['n_drones'],
            'best_wh'     : round(result['best_obj'], 4),
            'feasible'    : result['feasible'],
            'runtime_sec' : result['runtime_sec'],
            'iterations'  : result['iterations'],
            'nn_wh'       : round(instance['nn_energy'], 4),
            'gap_vs_nn_%' : round(
                100.0 * (result['best_obj'] - instance['nn_energy'])
                / max(instance['nn_energy'], 1e-9),
                2,
            ),
        })

    # ── Summary table ────────────────────────────────────────────────────
    print("\n\nSUMMARY — Simulated Annealing")
    hdr = (f"{'Name':>5} | {'n':>3} | {'k':>3} | "
           f"{'SA Wh':>9} | {'NN Wh':>9} | "
           f"{'Gap%':>7} | {'Feas':>5} | {'Time s':>7} | {'Iters':>7}")
    print(hdr)
    print("─" * len(hdr))
    for r in rows:
        print(f"{r['instance']:>5} | {r['n_customers']:>3} | {r['n_drones']:>3} | "
              f"{r['best_wh']:>9.4f} | {r['nn_wh']:>9.4f} | "
              f"{r['gap_vs_nn_%']:>7.2f} | {str(r['feasible']):>5} | "
              f"{r['runtime_sec']:>7.2f} | {r['iterations']:>7}")

    # ── Save CSV ──────────────────────────────────────────────────────────
    if args.csv:
        os.makedirs(
            os.path.dirname(os.path.abspath(args.csv))
            if os.path.dirname(args.csv) else '.',
            exist_ok=True,
        )
        with open(args.csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nResults saved to {args.csv}")


# ═══════════════════════════════════════════════════════════════════════════════
# Command-line interface  (mirrors GA CLI exactly)
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simulated Annealing — Drone Delivery Optimization"
    )

    # ── Instance selection ─────────────────────────────────────────────────
    parser.add_argument("--instance",  type=str,   default=None,
                        help="Benchmark name I01..I10")
    parser.add_argument("--json",      type=str,   default=None,
                        help="Path to a saved JSON instance")
    parser.add_argument("--all",       action="store_true",
                        help="Run all 10 benchmark instances")
    parser.add_argument("--customers", type=int,   default=10)
    parser.add_argument("--drones",    type=int,   default=3)
    parser.add_argument("--grid",      type=float, default=20.0)
    parser.add_argument("--nfz",       type=int,   default=1)
    parser.add_argument("--seed",      type=int,   default=101)

    # ── SA hyper-parameters ────────────────────────────────────────────────
    parser.add_argument("--t0",       type=float, default=0.0,
                        help="Initial temperature (0 = auto)")
    parser.add_argument("--alpha",    type=float, default=0.9995,
                        help="Geometric cooling rate")
    parser.add_argument("--tmin",     type=float, default=1e-4,
                        help="Stopping temperature")
    parser.add_argument("--maxiter",  type=int,   default=50_000,
                        help="Maximum number of iterations")
    parser.add_argument("--penalty",  type=float, default=5.0,
                        help="Penalty factor for infeasible solutions")
    parser.add_argument("--sa-seed",  type=int,   default=0,
                        help="SA random seed (0 = random)")

    # ── Output ────────────────────────────────────────────────────────────
    parser.add_argument("--plot", action="store_true",
                        help="Show convergence + route plots")
    parser.add_argument("--csv",  type=str, default=None,
                        help="Save results to CSV path")

    args = parser.parse_args()

    config = SA_Config(
        t0             = args.t0,
        alpha          = args.alpha,
        t_min          = args.tmin,
        max_iter       = args.maxiter,
        penalty_factor = args.penalty,
        seed           = args.sa_seed,
    )

    # ── Run mode ──────────────────────────────────────────────────────────
    if args.all:
        run_all(args, config)
        return

    # Single instance
    if args.json:
        instance = instance_from_json(args.json)
        name     = os.path.basename(args.json)

    elif args.instance:
        all_instances = generate_all_instances(verbose=False)
        if args.instance not in all_instances:
            raise ValueError(
                f"Unknown instance '{args.instance}'. Use I01..I10."
            )
        instance = all_instances[args.instance]
        name     = args.instance

    else:
        instance = generate_instance(
            n_customers    = args.customers,
            n_drones       = args.drones,
            grid_size      = args.grid,
            n_no_fly_zones = args.nfz,
            seed           = args.seed,
            verbose        = True,
        )
        name = "generated"

    run_one(name, instance, args, config)


if __name__ == "__main__":
    main()
