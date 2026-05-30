"""
Custom Branch and Bound for Drone-Based Delivery Optimization.

Put this file in the project root, next to:
    data/
    shared/

Examples:
    python branch_and_bound.py --customers 5 --drones 2 --nfz 0 --seed 101 --plot
    python branch_and_bound.py --customers 5 --drones 2 --nfz 1 --seed 101 --plot
    python branch_and_bound.py --customers 8 --drones 3 --nfz 2 --seed 10 --plot
    python branch_and_bound.py --instance I01 --plot
"""

import argparse
import heapq
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, Tuple, List, Optional, Any

from pulp import PULP_CBC_CMD, LpStatus, LpContinuous, value


# ----------------------------------------------------------------------
# Imports from project
# ----------------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))

for p in [ROOT, os.path.join(ROOT, "shared"), os.path.join(ROOT, "data")]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from shared.formulation import build_model
    from shared.utils import evaluate_solution
    from data.instance_generator import (
        generate_instance,
        generate_all_instances,
        instance_from_json,
        visualize_instance,
    )
except Exception:
    sys.path.insert(0, os.path.join(ROOT, "NMO_project-master"))
    sys.path.insert(0, os.path.join(ROOT, "NMO_project-master", "shared"))
    sys.path.insert(0, os.path.join(ROOT, "NMO_project-master", "data"))

    from shared.formulation import build_model
    from shared.utils import evaluate_solution
    from data.instance_generator import (
        generate_instance,
        generate_all_instances,
        instance_from_json,
        visualize_instance,
    )


XKey = Tuple[int, int, int]


@dataclass(order=True)
class BBNode:
    """Branch and Bound node. Lowest bound is explored first."""
    bound: float
    depth: int
    node_id: int = field(compare=False)
    fixed: Dict[XKey, int] = field(compare=False, default_factory=dict)


class BranchAndBoundSolver:
    def __init__(
        self,
        instance: Dict[str, Any],
        time_limit: float = 300.0,
        max_nodes: int = 10000,
        mip_gap_eps: float = 1e-6,
        integer_eps: float = 1e-5,
        msg: bool = False,
    ):
        self.instance = instance
        self.time_limit = time_limit
        self.max_nodes = max_nodes
        self.mip_gap_eps = mip_gap_eps
        self.integer_eps = integer_eps
        self.msg = msg

        self.best_obj = math.inf
        self.best_routes: Optional[List[List[int]]] = None
        self.best_x: Optional[Dict[XKey, float]] = None

        self.nodes_explored = 0
        self.nodes_pruned_bound = 0
        self.nodes_pruned_infeasible = 0
        self.integer_solutions = 0
        self.node_counter = 0
        self.start_time = 0.0

    # ------------------------------------------------------------------
    # Basic helpers
    # ------------------------------------------------------------------
    def distance(self, i: int, j: int) -> float:
        coords = self.instance["coords"]
        xi, yi = coords[i]
        xj, yj = coords[j]
        return math.sqrt((xi - xj) ** 2 + (yi - yj) ** 2)

    def route_energy(self, route: List[int]) -> float:
        """
        Dynamic energy of one drone route.

        Energy depends on:
        - distance
        - drone mass
        - remaining payload
        """
        if not route:
            return 0.0

        demands = self.instance["demands"]
        alpha = self.instance["alpha"]
        m_drone = self.instance["drone_mass"]

        full_route = [0] + route + [0]
        remaining_load = sum(demands[c] for c in route)
        energy = 0.0

        for i, j in zip(full_route[:-1], full_route[1:]):
            d = self.distance(i, j)
            energy += alpha * d * (m_drone + remaining_load)

            if j != 0:
                remaining_load -= demands[j]

        return energy

    def routes_energy(self, routes: List[List[int]]) -> float:
        return sum(self.route_energy(r) for r in routes)

    def partial_route_feasible(self, route: List[int]) -> bool:
        """
        Checks one drone route:
        - allowed arcs / no-fly zones
        - payload
        - battery
        """
        if not route:
            return True

        allowed = set(tuple(a) for a in self.instance["allowed_arcs"])
        demands = self.instance["demands"]
        max_w = self.instance["max_weight"]
        battery = self.instance["battery"]

        full_route = [0] + route + [0]

        for i, j in zip(full_route[:-1], full_route[1:]):
            if (i, j) not in allowed:
                return False

        load = sum(demands[c] for c in route)
        if load > max_w + 1e-6:
            return False

        energy = self.route_energy(route)
        if energy > battery + 1e-6:
            return False

        return True

    # ------------------------------------------------------------------
    # Improved heuristic upper bound
    # ------------------------------------------------------------------
    def greedy_insertion_heuristic(
        self,
        attempts: int = 400,
        seed: int = 123,
    ) -> Tuple[Optional[List[List[int]]], float]:
        """
        Multi-start greedy insertion heuristic.

        Purpose:
        Find a feasible solution before B&B starts.

        Why it matters:
        If B&B starts with UB = infinity, it cannot prune by bound.
        A good initial upper bound makes the search much faster.
        """
        rng = random.Random(seed)

        customers = list(self.instance["customers"])
        n_drones = self.instance["n_drones"]

        best_routes = None
        best_energy = math.inf

        for attempt in range(attempts):
            routes = [[] for _ in range(n_drones)]

            # Different customer orders for diversification
            if attempt % 4 == 0:
                order = sorted(customers, key=lambda c: -self.instance["demands"][c])
            elif attempt % 4 == 1:
                order = sorted(customers, key=lambda c: self.distance(0, c), reverse=True)
            else:
                order = customers[:]
                rng.shuffle(order)

            success = True

            for c in order:
                candidates = []

                for k in range(n_drones):
                    old_route = routes[k]
                    old_energy = self.route_energy(old_route)

                    for pos in range(len(old_route) + 1):
                        new_route = old_route[:pos] + [c] + old_route[pos:]

                        if not self.partial_route_feasible(new_route):
                            continue

                        new_energy = self.route_energy(new_route)
                        increase = new_energy - old_energy

                        noisy_score = increase + rng.random() * 1e-4
                        candidates.append((noisy_score, k, new_route))

                if not candidates:
                    success = False
                    break

                candidates.sort(key=lambda x: x[0])

                # Sometimes choose among top 3 to avoid always same route
                if attempt % 5 == 0:
                    chosen = rng.choice(candidates[: min(3, len(candidates))])
                else:
                    chosen = candidates[0]

                _, chosen_k, chosen_route = chosen
                routes[chosen_k] = chosen_route

            if not success:
                continue

            report = evaluate_solution(routes, self.instance)

            if report["feasible"] and report["total_energy"] < best_energy:
                best_energy = report["total_energy"]
                best_routes = routes

        return best_routes, best_energy

    def initialize_upper_bound(self):
        """
        Initial feasible solution:
        1. Try existing NN solution from generator.
        2. Try improved greedy insertion heuristic.
        """
        candidates = []

        nn_routes = self.instance.get("nn_routes")
        if nn_routes:
            report = evaluate_solution(nn_routes, self.instance)
            if report["feasible"]:
                candidates.append((report["total_energy"], nn_routes, "NN"))

        heuristic_routes, heuristic_energy = self.greedy_insertion_heuristic(
            attempts=400,
            seed=123,
        )

        if heuristic_routes is not None and heuristic_energy < math.inf:
            candidates.append((heuristic_energy, heuristic_routes, "Greedy insertion"))

        if candidates:
            candidates.sort(key=lambda x: x[0])
            self.best_obj, self.best_routes, source = candidates[0]

            print(
                f"Initial upper bound from {source} = "
                f"{self.best_obj:.4f} Wh, routes={self.best_routes}"
            )
        else:
            print("No feasible heuristic solution found, starting with UB = infinity")

    # ------------------------------------------------------------------
    # LP relaxation at B&B node
    # ------------------------------------------------------------------
    def solve_relaxation(self, fixed: Dict[XKey, int]):
        """
        Build the MILP, relax x variables to continuous [0,1],
        apply fixed branching decisions, then solve LP relaxation.
        """
        prob, x, u, L, P = build_model(self.instance)

        # Relax x variables
        for var in x.values():
            var.cat = LpContinuous
            var.lowBound = 0
            var.upBound = 1

        # Apply branching decisions
        c = 0
        for key, val in fixed.items():
            if key in x:
                i, j, k = key
                prob += (x[key] == val), f"BB_fix_x_{i}_{j}_{k}_{c}"
                c += 1

        remaining_time = max(1, int(self.time_limit - (time.time() - self.start_time)))
        solver = PULP_CBC_CMD(msg=self.msg, timeLimit=remaining_time)
        prob.solve(solver)

        status = LpStatus[prob.status]

        if status not in ("Optimal", "Integer Feasible"):
            return None, status, None

        obj = value(prob.objective)
        if obj is None:
            return None, status, None

        x_values = {key: (var.value() or 0.0) for key, var in x.items()}
        return obj, status, x_values

    # ------------------------------------------------------------------
    # Branching rule
    # ------------------------------------------------------------------
    def find_fractional_x(self, x_values: Dict[XKey, float]) -> Optional[XKey]:
        """
        Select fractional x closest to 0.5.

        This is better than choosing the first fractional variable because
        it usually creates more balanced branches.
        """
        best_key = None
        best_score = math.inf

        for key, val in x_values.items():
            if self.integer_eps < val < 1.0 - self.integer_eps:
                score = abs(val - 0.5)

                if score < best_score:
                    best_score = score
                    best_key = key

        return best_key

    # ------------------------------------------------------------------
    # Extract integer routes
    # ------------------------------------------------------------------
    def extract_routes(self, x_values: Dict[XKey, float]) -> List[List[int]]:
        drones = self.instance["drones"]
        customers = set(self.instance["customers"])
        routes: List[List[int]] = []

        for k in drones:
            successors = {}

            for (i, j, kk), val in x_values.items():
                if kk == k and val >= 1.0 - self.integer_eps:
                    successors[i] = j

            route = []
            current = 0
            seen = set()

            while current in successors:
                nxt = successors[current]

                if nxt == 0:
                    break

                if nxt in seen:
                    break

                if nxt in customers:
                    route.append(nxt)
                    seen.add(nxt)

                current = nxt

            routes.append(route)

        return routes

    # ------------------------------------------------------------------
    # Main B&B
    # ------------------------------------------------------------------
    def solve(self) -> Dict[str, Any]:
        self.start_time = time.time()
        self.initialize_upper_bound()

        root = BBNode(bound=0.0, depth=0, node_id=0, fixed={})
        pq: List[BBNode] = [root]
        heapq.heapify(pq)

        global_lower_bound = math.inf

        while pq:
            if time.time() - self.start_time >= self.time_limit:
                print("Stopped: time limit reached")
                break

            if self.nodes_explored >= self.max_nodes:
                print("Stopped: max node limit reached")
                break

            node = heapq.heappop(pq)
            self.nodes_explored += 1

            obj, status, x_values = self.solve_relaxation(node.fixed)

            if obj is None or x_values is None:
                self.nodes_pruned_infeasible += 1
                continue

            global_lower_bound = min(global_lower_bound, obj)

            # Bound pruning
            if self.best_obj < math.inf and obj >= self.best_obj - self.mip_gap_eps:
                self.nodes_pruned_bound += 1
                continue

            # Check integrality
            branch_var = self.find_fractional_x(x_values)

            if branch_var is None:
                routes = self.extract_routes(x_values)
                report = evaluate_solution(routes, self.instance)

                if report["feasible"] and report["total_energy"] < self.best_obj - self.mip_gap_eps:
                    self.best_obj = report["total_energy"]
                    self.best_routes = routes
                    self.best_x = x_values
                    self.integer_solutions += 1

                    print(
                        f"New incumbent: {self.best_obj:.4f} Wh "
                        f"at node {self.nodes_explored}, "
                        f"depth {node.depth}, routes={routes}"
                    )

                continue

            # Branching
            val = x_values[branch_var]
            branch_values = [1, 0] if val >= 0.5 else [0, 1]

            for bv in branch_values:
                child_fixed = dict(node.fixed)
                child_fixed[branch_var] = bv

                self.node_counter += 1

                child = BBNode(
                    bound=obj,
                    depth=node.depth + 1,
                    node_id=self.node_counter,
                    fixed=child_fixed,
                )

                heapq.heappush(pq, child)

            if self.nodes_explored % 25 == 0:
                best_str = "inf" if self.best_obj == math.inf else f"{self.best_obj:.4f}"
                print(
                    f"Nodes={self.nodes_explored}, open={len(pq)}, "
                    f"best={best_str}, last_LB={obj:.4f}"
                )

        runtime = time.time() - self.start_time

        gap = None
        if self.best_obj < math.inf and global_lower_bound < math.inf and self.best_obj > 0:
            gap = max(0.0, (self.best_obj - global_lower_bound) / self.best_obj)

        return {
            "best_obj": self.best_obj,
            "best_routes": self.best_routes,
            "nodes_explored": self.nodes_explored,
            "nodes_pruned_bound": self.nodes_pruned_bound,
            "nodes_pruned_infeasible": self.nodes_pruned_infeasible,
            "integer_solutions": self.integer_solutions,
            "runtime_sec": round(runtime, 3),
            "gap": gap,
        }


# ----------------------------------------------------------------------
# Verification after solving
# ----------------------------------------------------------------------
def verify_solution(instance: Dict[str, Any], routes: Optional[List[List[int]]]):
    print("\nVerification")
    print("------------")

    if routes is None:
        print("No routes to verify.")
        return

    allowed = set(tuple(a) for a in instance["allowed_arcs"])
    demands = instance["demands"]
    max_w = instance["max_weight"]
    battery = instance["battery"]
    alpha = instance["alpha"]
    m_drone = instance["drone_mass"]
    coords = instance["coords"]

    def dist(i, j):
        xi, yi = coords[i]
        xj, yj = coords[j]
        return math.sqrt((xi - xj) ** 2 + (yi - yj) ** 2)

    all_customers = []

    for k, route in enumerate(routes):
        print(f"\nDrone {k}: {route}")

        load = sum(demands[c] for c in route)
        print(f"Payload: {load:.4f} / {max_w:.4f}")

        if load <= max_w + 1e-6:
            print("Payload check: OK")
        else:
            print("Payload check: VIOLATION")

        full_route = [0] + route + [0]
        current_load = load
        energy = 0.0
        arc_ok = True

        for i, j in zip(full_route[:-1], full_route[1:]):
            if (i, j) not in allowed:
                arc_ok = False

            energy += alpha * dist(i, j) * (m_drone + current_load)

            if j != 0:
                current_load -= demands[j]

        print(f"Energy: {energy:.4f} / {battery:.4f}")

        if energy <= battery + 1e-6:
            print("Battery check: OK")
        else:
            print("Battery check: VIOLATION")

        if arc_ok:
            print("No-fly/allowed arcs check: OK")
        else:
            print("No-fly/allowed arcs check: VIOLATION")

        all_customers.extend(route)

    expected = set(instance["customers"])
    seen = set(all_customers)

    print("\nCustomer service check:")

    if len(all_customers) != len(seen):
        print("Duplicate customer detected.")
    elif seen != expected:
        print("Missing customers:", sorted(expected - seen))
        print("Unexpected customers:", sorted(seen - expected))
    else:
        print("Every customer served exactly once: OK")


# ----------------------------------------------------------------------
# Instance loading
# ----------------------------------------------------------------------
def load_or_generate_instance(args):
    if args.json:
        return instance_from_json(args.json)

    if args.instance:
        all_instances = generate_all_instances(verbose=False)

        if args.instance not in all_instances:
            raise ValueError(f"Unknown instance {args.instance}. Use I01..I10")

        return all_instances[args.instance]

    return generate_instance(
        n_customers=args.customers,
        n_drones=args.drones,
        grid_size=args.grid,
        n_no_fly_zones=args.nfz,
        seed=args.seed,
        verbose=True,
    )


def run_one(name: str, instance: Dict[str, Any], args):
    print("\n" + "=" * 70)
    print(f"Branch and Bound on {name}")
    print(
        f"n={instance['n_customers']} | "
        f"k={instance['n_drones']} | "
        f"NFZ={len(instance['no_fly_zones'])} | "
        f"B={instance['battery']} Wh | "
        f"W={instance['max_weight']} kg"
    )

    solver = BranchAndBoundSolver(
        instance,
        time_limit=args.time_limit,
        max_nodes=args.max_nodes,
        msg=args.msg,
    )

    result = solver.solve()

    print("\nResult")
    print("------")

    if result["best_routes"] is None or result["best_obj"] == math.inf:
        print("Best objective : No feasible solution found")
        print("Best routes    : None")
    else:
        print(f"Best objective : {result['best_obj']:.4f} Wh")
        print(f"Best routes    : {result['best_routes']}")

    print(f"Nodes explored : {result['nodes_explored']}")
    print(f"Pruned bound   : {result['nodes_pruned_bound']}")
    print(f"Pruned infeas. : {result['nodes_pruned_infeasible']}")
    print(f"Runtime        : {result['runtime_sec']} sec")

    if result["gap"] is not None:
        print(f"Final gap      : {100 * result['gap']:.3f}%")

    verify_solution(instance, result["best_routes"])

    if args.plot and result["best_routes"] is not None:
        visualize_instance(
            instance,
            routes=result["best_routes"],
            title=f"{name} — Custom B&B: {result['best_obj']:.2f} Wh",
        )

    return result


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--instance", type=str, default=None, help="Benchmark name I01..I10")
    parser.add_argument("--json", type=str, default=None, help="Path to saved instance JSON")
    parser.add_argument("--all-small", action="store_true", help="Run I01, I02, I03 only")

    parser.add_argument("--customers", type=int, default=5)
    parser.add_argument("--drones", type=int, default=2)
    parser.add_argument("--grid", type=float, default=15.0)
    parser.add_argument("--nfz", type=int, default=0)
    parser.add_argument("--seed", type=int, default=101)

    parser.add_argument("--time-limit", type=float, default=300.0)
    parser.add_argument("--max-nodes", type=int, default=10000)

    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--msg", action="store_true", help="Show CBC solver logs")

    args = parser.parse_args()

    if args.all_small:
        instances = generate_all_instances(verbose=False)

        for name in ["I01", "I02", "I03"]:
            run_one(name, instances[name], args)
    else:
        instance = load_or_generate_instance(args)
        name = args.instance or args.json or "generated"
        run_one(name, instance, args)


if __name__ == "__main__":
    main()