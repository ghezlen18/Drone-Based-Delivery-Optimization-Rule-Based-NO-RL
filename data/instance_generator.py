"""
instance_generator.py
=====================
Generates, validates, saves, and loads problem instances.

Every other file (MILP, B&B, GA, SA) loads instances from here.
Instances are saved as JSON so they are identical across all methods.

functionality:

- generate depot and customers positions on a grid
- generate package demands for each customer
- create no-fly zones and compute allowed arcs (A')
- compute all distances
- auto-sets battery and payload constraints
- run feasibility checks before accepting an instance
- provide a nearest-neighbor solution as upper bound / starting point
- save/load instances as JSON
- visualize instances

Assumptions built into the generator
--------------------------------------
A1  Depot is at the center of the grid
A2  Customers are placed uniformly at random, min 0.5 km apart
A3  Distances are Euclidean (straight-line flight paths)
A4  No-fly zones are axis-aligned rectangles
A5  Arcs crossing any no-fly zone are removed before solving
A6  Battery is set so the nearest-neighbor solution fits with 30% slack
A7  Max payload is set to (total demand / n_drones) * 1.2
A8  All drones are identical (same battery, payload, speed, mass)
A9  Each drone makes exactly one trip (single-trip model)
"""

import numpy as np
import json
import os
import math
import sys
import matplotlib.pyplot as plt
import matplotlib.patches as patches

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from shared.utils import euclidean, route_total_energy

### helper functions

#no-fly zone
#Liang-Barsky algorithm: does the arc i->j intersect rectangle
def _segment_intersects_rect(p1, p2, rect):

    x1, y1 = p1
    x2, y2 = p2
    rx1, ry1, rx2, ry2 = rect

    # Endpoints inside rectangle
    def inside(px, py):
        return rx1 <= px <= rx2 and ry1 <= py <= ry2

    if inside(x1, y1) or inside(x2, y2):
        return True

    dx, dy = x2 - x1, y2 - y1
    p_list = [-dx,  dx, -dy,  dy]
    q_list = [x1 - rx1, rx2 - x1, y1 - ry1, ry2 - y1]

    t_min, t_max = 0.0, 1.0
    for p, q in zip(p_list, q_list):
        if p == 0:
            if q < 0:
                return False
        elif p < 0:
            t_min = max(t_min, q / p)
        else:
            t_max = min(t_max, q / p)

    return t_min <= t_max


def generate_no_fly_zones(n_zones, grid_size, rng,
                          min_size=1.5, max_size=4.0):
    """
    place n_zones random non-overlapping rectangular no-fly zones

    Placement constraints:
    - No zone center within 2 km of depot (grid center) (buf_depot variable)
    - Zones do not overlap each other
    - 0.5 km margin from grid edges

    Parameters:
    n_zones   : int
    grid_size : float  km
    rng       : numpy Generator
    min_size  : float  minimum side length km
    max_size  : float  maximum side length km

    Returns:
    list of dicts, each with x_min, y_min, x_max, y_max, label
    """
    zones      = []
    depot      = (grid_size / 2, grid_size / 2)
    buf_depot  = 2.0
    margin     = 0.5

    for _ in range(5000):
        if len(zones) == n_zones:
            break

        w  = rng.uniform(min_size, max_size)
        h  = rng.uniform(min_size, max_size)
        x1 = rng.uniform(margin, grid_size - w - margin)
        y1 = rng.uniform(margin, grid_size - h - margin)
        x2, y2 = x1 + w, y1 + h

        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        if euclidean((cx, cy), depot) < buf_depot:
            continue

        overlap = any(
            not (x2 < z['x_min'] or x1 > z['x_max'] or
                 y2 < z['y_min'] or y1 > z['y_max'])
            for z in zones
        )
        if overlap:
            continue

        zones.append({
            'x_min': round(x1, 3), 'y_min': round(y1, 3),
            'x_max': round(x2, 3), 'y_max': round(y2, 3),
            'label': f'NFZ{len(zones)+1}'
        })

    if len(zones) < n_zones:
        print(f"  [Warning] Placed {len(zones)}/{n_zones} NFZ "
              f"(grid too crowded).")
    return zones


def check_feasibility(instance):
    """
    Verify the instance satisfies all necessary conditions for a feasible solution to exist

    Necessary conditions checked
    ----------------------------
    F1  Every customer reachable from depot via allowed arcs (BFS)
    F2  Every customer has a return path to depot (reverse BFS)
    F3  No single customer demand exceeds drone payload W
    F4  Total demand fits within entire fleet: sum(q) <= K * W
    F5  Minimum empty-drone round trip fits in battery per customer
    F6  Greedy bin-packing check (approximate combined check)

    F1-F5 are necessary conditions.
    F6 is a stronger heuristic check — not strictly necessary but
    catches cases where F1-F5 pass but no valid assignment exists.

    Parameters:
    instance : dict

    Returns:
    (feasible : bool, issues : list of str)
    """
    customers = instance['customers']
    allowed   = instance['allowed_arcs']
    demands   = instance['demands']
    alpha     = instance['alpha']
    m_drone   = instance['drone_mass']
    B         = instance['battery']
    W         = instance['max_weight']
    K         = instance['n_drones']
    dist      = instance['distances']
    issues    = []

    # F1: BFS from depot through allowed arcs
    reachable = {0}
    queue = [0]
    while queue:
        node = queue.pop()
        for (i, j) in allowed:
            if i == node and j not in reachable:
                reachable.add(j)
                queue.append(j)
    for c in customers:
        if c not in reachable:
            issues.append(f"F1: C{c} not reachable from depot")

    # F2: BFS on reversed arcs (can return to depot)
    can_return = {0}
    queue = [0]
    rev = {(j, i) for (i, j) in allowed}
    while queue:
        node = queue.pop()
        for (i, j) in rev:
            if i == node and j not in can_return:
                can_return.add(j)
                queue.append(j)
    for c in customers:
        if c not in can_return:
            issues.append(f"F2: C{c} cannot return to depot")

    # F3: individual demand fits one drone
    for c in customers:
        if demands[c] > W:
            issues.append(
                f"F3: C{c} demand {demands[c]:.2f} kg "
                f"> payload {W:.2f} kg"
            )

    # F4: total demand fits fleet
    total_d = sum(demands.values())
    if total_d > K * W:
        issues.append(
            f"F4: Total demand {total_d:.2f} kg "
            f"> fleet capacity {K*W:.2f} kg"
        )

    # F5: minimum round trip (empty drone) per customer
    for c in customers:
        if (0, c) in dist and (c, 0) in dist:
            min_e = alpha * (dist[(0,c)] + dist[(c,0)]) * m_drone
            if min_e > B:
                issues.append(
                    f"F5: C{c} empty round trip {min_e:.2f} Wh "
                    f"> battery {B:.2f} Wh"
                )

    # F6: greedy bin-packing (heaviest first)
    sorted_c = sorted(customers, key=lambda c: -demands[c])
    loads = [0.0] * K
    for c in sorted_c:
        placed = False
        for dk in range(K):
            if loads[dk] + demands[c] <= W:
                loads[dk] += demands[c]
                placed = True
                break
        if not placed:
            issues.append(
                f"F6: Cannot assign C{c} "
                f"(demand {demands[c]:.2f} kg) in greedy check"
            )

    return len(issues) == 0, issues



#initiailze parameters 
def nearest_neighbor_solution(instance):
    """
    Build a feasible solution using a greedy nearest-neighbor heuristic.

    Used for two purposes:
        1. Calibrating battery and payload constraints during generation
        2. Providing an initial solution / upper bound to all algorithms

    Strategy: assign drones one at a time. Each drone starts at depot,
    greedily picks the nearest unvisited customer that fits its remaining
    weight budget and can return to depot afterward. When no more fit,
    the drone returns to depot.

    Parameters:
    instance : dict

    Returns:
    list of lists : routes (one per drone, depot excluded)
    """
    customers    = instance['customers']
    coords       = instance['coords']
    demands      = instance['demands']
    max_w        = instance['max_weight']
    allowed      = instance['allowed_arcs']
    n_drones     = instance['n_drones']

    unvisited = set(customers)
    routes    = []

    for _ in range(n_drones):
        if not unvisited:
            routes.append([])
            continue

        route   = []
        current = 0
        load    = 0.0

        while unvisited:
            # Candidates: unvisited, fits weight, arcs exist
            candidates = [
                c for c in unvisited
                if load + demands[c] <= max_w
                and (current, c) in allowed
                and (c, 0) in allowed
            ]
            if not candidates:
                break

            nearest = min(
                candidates,
                key=lambda c: euclidean(coords[current], coords[c])
            )
            route.append(nearest)
            load += demands[nearest]
            unvisited.discard(nearest)
            current = nearest

        routes.append(route)

    # Assign any remaining unvisited to nearest drone by load
    # (only happens if NN ran out of drones)
    for c in list(unvisited):
        lightest = min(range(n_drones),
                       key=lambda k: sum(demands[x]
                                         for x in routes[k]))
        routes[lightest].append(c)

    return routes


# generate problem instance (nodes, demands, drones...)
def generate_instance(n_customers, n_drones,
                      grid_size=20.0, n_no_fly_zones=0,
                      battery=None, max_weight=None,
                      demand_min=0.5, demand_max=6.0,
                      drone_mass=2.0, alpha=0.1,
                      speed=50.0, service_time=1.0,
                      d_min=0.1, seed=42,
                      ensure_feasible=True, verbose=True):
    """
    Generate one complete problem instance.

    Parameters:
    n_customers     : int    number of delivery customers
    n_drones        : int    fleet size
    grid_size       : float  km, square grid side length
    n_no_fly_zones  : int    number of forbidden rectangles
    battery         : float  Wh per drone (auto-set if None)
    max_weight      : float  kg per drone (auto-set if None)
    demand_min/max  : float  kg range for package weights
    drone_mass      : float  kg, drone body mass
    alpha           : float  Wh/(km*kg), energy coefficient
                             Justified: DJI Matrice 300 specs give
                             ~0.1 Wh/(km*kg) at typical load and speed
    speed           : float  km/h, constant flight speed
                             50 km/h = conservative urban UAS limit
    service_time    : float  minutes at each customer stop
                             1 min = Wing/Zipline reported hover time
    d_min           : float  km, minimum safe separation
                             0.1 km = 100 m per FAA Advisory AC 107-2
    seed            : int    random seed, incremented on retry
    ensure_feasible : bool   retry with seed+1 if checks fail
    verbose         : bool

    Returns
    -------
    dict  complete instance with all keys needed by every algorithm

    Instance keys
    -------------
    n_customers, n_drones, grid_size, seed
    nodes          : list [0..n]       all node indices
    customers      : list [1..n]       customer indices
    drones         : list [0..k-1]     drone indices
    coords         : dict {node:(x,y)} km
    demands        : dict {customer:kg}
    distances      : dict {(i,j):km}   all pairwise distances
    allowed_arcs   : set  {(i,j)}      arcs not blocked by NFZ
    no_fly_zones   : list of zone dicts
    battery        : float Wh
    max_weight     : float kg
    drone_mass     : float kg
    alpha          : float Wh/(km*kg)
    speed          : float km/h
    service_time   : float min
    d_min          : float km
    nn_routes      : list  nearest-neighbor reference routes
    nn_energy      : float NN total energy (upper bound for solvers)
    """
    rng = np.random.default_rng(seed)

# 1. Nodes and coordinates
    # Depot at grid center. Customers placed uniformly at random
    # with a minimum 0.5 km separation to avoid degenerate instances
    # where two customers are so close the routing is trivial.

    coords = {0: (grid_size / 2, grid_size / 2)}
    placed, attempts = 0, 0

    while placed < n_customers and attempts < 30000:
        attempts += 1
        x = rng.uniform(0.5, grid_size - 0.5)
        y = rng.uniform(0.5, grid_size - 0.5)
        if all(euclidean((x, y), v) >= 0.5 for v in coords.values()):
            coords[placed + 1] = (round(x, 4), round(y, 4))
            placed += 1

    if placed < n_customers:
        raise RuntimeError(
            f"Could not place {n_customers} customers in "
            f"{grid_size}x{grid_size} km grid. Use larger grid."
        )

    nodes     = list(range(n_customers + 1))
    customers = list(range(1, n_customers + 1))
    drones    = list(range(n_drones))

#2. Demands
    # Uniform in [demand_min, demand_max]
    demands = {
        i: round(rng.uniform(demand_min, demand_max), 3)
        for i in customers
    }

#3. No-fly zones
    no_fly_zones = generate_no_fly_zones(
        n_no_fly_zones, grid_size, rng
    )

#4. Distances
    # Euclidean straight-line between all nodes
    distances = {
        (i, j): round(euclidean(coords[i], coords[j]), 6)
        for i in nodes for j in nodes if i != j
    }

#5. Allowed arcs
    # Any arc whose straight path intersects a no-fly zone is removed
    allowed_arcs = set()
    for i in nodes:
        for j in nodes:
            if i == j:
                continue
            blocked = any(
                _segment_intersects_rect(
                    coords[i], coords[j],
                    (z['x_min'], z['y_min'], z['x_max'], z['y_max'])
                )
                for z in no_fly_zones
            )
            if not blocked:
                allowed_arcs.add((i, j))

#6. Temporary instance for NN calibration
    # We need a temporary max_weight for the NN heuristic that is
    # loose enough to always find a solution
    temp_w = (sum(demands.values()) / n_drones) * 2

    temp_inst = {
        'customers': customers, 'coords': coords,
        'demands': demands, 'max_weight': temp_w,
        'allowed_arcs': allowed_arcs, 'n_drones': n_drones,
        'distances': distances, 'alpha': alpha,
        'drone_mass': drone_mass,
    }
    nn_routes = nearest_neighbor_solution(temp_inst)

    #7. Auto-calibrate constraints
    # Battery: set to max single-route NN energy * 1.3
    #   - The * 1.3 (30% slack) means the NN solution is always
    #     feasible, but the battery is tight enough to force the
    #     optimizer to find efficient routes.
    #   - If battery = infinity, any route is valid and the problem
    #     is trivially solved by the nearest-neighbor.
    #
    # Max weight: set to (total demand / n_drones) * 1.2
    #   - 20% buffer over the equal-share load.
    #   - Ensures the fleet can serve everyone but each drone
    #     cannot serve all customers alone.

    nn_energies = [
        route_total_energy(r, {**temp_inst,
                                'battery': 1e9,
                                'max_weight': temp_w})
        for r in nn_routes
    ]

    if battery is None:
        max_nn_e = max(nn_energies) if any(nn_energies) else 50.0
        battery  = round(max(max_nn_e * 1.3, 50.0), 2)

    if max_weight is None:
        total_d    = sum(demands.values())
        max_weight = round(
            max((total_d / n_drones) * 1.2, demand_max * 2.0), 2
        )

    # Recompute NN with final constraints
    final_inst_partial = {
        'customers': customers, 'coords': coords,
        'demands': demands, 'max_weight': max_weight,
        'allowed_arcs': allowed_arcs, 'n_drones': n_drones,
        'distances': distances, 'alpha': alpha,
        'drone_mass': drone_mass, 'battery': battery,
    }
    nn_routes  = nearest_neighbor_solution(final_inst_partial)
    nn_energy  = sum(
        route_total_energy(r, {**final_inst_partial,
                                'battery': 1e9,
                                'max_weight': 1e9})
        for r in nn_routes
    )

    #8. Final instance dict
    instance = {
        'n_customers':   n_customers,
        'n_drones':      n_drones,
        'grid_size':     grid_size,
        'seed':          seed,
        'nodes':         nodes,
        'customers':     customers,
        'drones':        drones,
        'coords':        coords,
        'demands':       demands,
        'distances':     distances,
        'allowed_arcs':  allowed_arcs,
        'no_fly_zones':  no_fly_zones,
        'battery':       battery,
        'max_weight':    max_weight,
        'drone_mass':    drone_mass,
        'alpha':         alpha,
        'speed':         speed,
        'service_time':  service_time,
        'd_min':         d_min,
        'nn_routes':     nn_routes,
        'nn_energy':     round(nn_energy, 4),
    }

    #9. Feasibility check
    feasible, issues = check_feasibility(instance)

    if not feasible:
        if verbose:
            print(f"  [Seed {seed}] {issues[0]} — retrying...")
        if ensure_feasible:
            return generate_instance(
                n_customers, n_drones, grid_size, n_no_fly_zones,
                battery, max_weight, demand_min, demand_max,
                drone_mass, alpha, speed, service_time, d_min,
                seed + 1, ensure_feasible, verbose
            )
        else:
            print(f"  [Warning] Instance may be infeasible: {issues}")

    if verbose:
        print(
            f"  n={n_customers} k={n_drones} "
            f"grid={grid_size} NFZ={len(no_fly_zones)} "
            f"B={battery:.1f}Wh W={max_weight:.1f}kg "
            f"|A'|={len(allowed_arcs)} "
            f"NN={nn_energy:.1f}Wh seed={instance['seed']}"
        )

    return instance



#benchmark instance generator
def generate_all_instances(verbose=True):
    """
    Generate the 10 standard benchmark instances.

    Tiers:
    Small  I01-I04   n=5-10 
    Medium I05-I08   n=12-20
    Large  I09-I10   n=30-40

    Returns:
    dict {name: instance}
    """
    specs = [
        #  name    n   k  grid  nfz  seed
        ('I01',  5,  2, 15.0,  0, 101),
        ('I02',  6,  2, 15.0,  1, 102),
        ('I03',  8,  2, 18.0,  1, 103),
        ('I04', 10,  3, 20.0,  2, 104),
        ('I05', 12,  3, 20.0,  2, 105),
        ('I06', 15,  3, 25.0,  2, 106),
        ('I07', 18,  4, 25.0,  3, 107),
        ('I08', 20,  4, 30.0,  3, 108),
        ('I09', 30,  5, 35.0,  3, 109),
        ('I10', 40,  5, 40.0,  4, 110),
    ]

    instances = {}
    for (name, n, k, grid, nfz, seed) in specs:
        if verbose:
            print(f"\n{name}:", end=' ')
        instances[name] = generate_instance(
            n_customers=n, n_drones=k, grid_size=grid,
            n_no_fly_zones=nfz, seed=seed, verbose=verbose
        )
    return instances


# SAVE / LOAD
def instance_to_json(instance, filepath):
    """
    Save instance to JSON.
    Converts Python types that JSON cannot handle:
        set          -> list of lists
        tuple keys   -> "i,j" strings
        int keys     -> string keys
    """
    data = {}
    for key, val in instance.items():
        if key == 'allowed_arcs':
            data[key] = [[i, j] for (i, j) in val]
        elif key == 'distances':
            data[key] = {f"{i},{j}": v for (i, j), v in val.items()}
        elif key == 'coords':
            data[key] = {str(k): list(v) for k, v in val.items()}
        elif key == 'demands':
            data[key] = {str(k): v for k, v in val.items()}
        else:
            data[key] = val

    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)


def instance_from_json(filepath):
    """
    Load instance from JSON. Restores all original Python types.
    """
    with open(filepath, 'r') as f:
        data = json.load(f)

    data['allowed_arcs'] = {(i, j) for i, j in data['allowed_arcs']}
    data['distances']    = {
        (int(s.split(',')[0]), int(s.split(',')[1])): v
        for s, v in data['distances'].items()
    }
    data['coords']  = {int(k): tuple(v) for k, v in data['coords'].items()}
    data['demands'] = {int(k): v for k, v in data['demands'].items()}
    return data


# VISUALIZATION
def visualize_instance(instance, routes=None,
                       title=None, save_path=None):
    """
    Plot instance. Optionally overlay routes from any algorithm.

    Parameters
    ----------
    instance  : dict
    routes    : list of lists or None  — drone routes to overlay
    title     : str or None
    save_path : str or None
    """
    fig, ax = plt.subplots(figsize=(9, 9))
    coords  = instance['coords']
    gs      = instance['grid_size']

    # No-fly zones
    for zone in instance['no_fly_zones']:
        ax.add_patch(patches.Rectangle(
            (zone['x_min'], zone['y_min']),
            zone['x_max'] - zone['x_min'],
            zone['y_max'] - zone['y_min'],
            linewidth=1.5, edgecolor='#C0392B',
            facecolor='#E74C3C', alpha=0.18
        ))
        ax.text(
            (zone['x_min'] + zone['x_max']) / 2,
            (zone['y_min'] + zone['y_max']) / 2,
            zone['label'], ha='center', va='center',
            fontsize=7, color='#922B21', fontweight='bold'
        )

    # Routes
    colors = ['#1D9E75','#7F77DD','#D85A30',
              '#D4537E','#2E86C1','#A569BD']
    if routes:
        for k, route in enumerate(routes):
            if not route:
                continue
            c    = colors[k % len(colors)]
            path = [0] + route + [0]
            for s in range(len(path) - 1):
                ax.annotate(
                    '', xy=coords[path[s+1]], xytext=coords[path[s]],
                    arrowprops=dict(arrowstyle='->',
                                    color=c, lw=2.0,
                                    connectionstyle='arc3,rad=0.07')
                )
        for k in range(len(routes)):
            ax.plot([], [], color=colors[k % len(colors)],
                    lw=2, label=f'Drone {k}')
        ax.legend(loc='upper right', fontsize=9)

    # Customers
    for i in instance['customers']:
        x_, y_ = coords[i]
        ax.scatter(x_, y_, s=90, c='#2E86C1',
                   zorder=5, edgecolors='white', linewidths=1)
        ax.annotate(
            f'C{i}\n{instance["demands"][i]:.1f}kg',
            (x_, y_), textcoords='offset points',
            xytext=(6, 5), fontsize=7.5, color='#1A5276'
        )

    # Depot
    dx, dy = coords[0]
    ax.scatter(dx, dy, s=250, c='#E74C3C', marker='*',
               zorder=6, edgecolors='white', linewidths=1)
    ax.annotate('Depot', (dx, dy),
                textcoords='offset points', xytext=(7, 7),
                fontsize=10, fontweight='bold', color='#922B21')

    ax.set_xlim(-0.5, gs + 0.5)
    ax.set_ylim(-0.5, gs + 0.5)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.2)
    ax.set_xlabel(
        f"x [km]    alpha={instance['alpha']} Wh/(km·kg)  "
        f"speed={instance['speed']} km/h  "
        f"NFZ={len(instance['no_fly_zones'])}",
        fontsize=8
    )
    ax.set_ylabel("y [km]", fontsize=9)
    ax.set_title(
        title or
        f"n={instance['n_customers']}  k={instance['n_drones']}  "
        f"B={instance['battery']:.1f} Wh  "
        f"W={instance['max_weight']:.1f} kg",
        fontsize=11
    )
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path))
                    if os.path.dirname(save_path) else '.', exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    return fig


# SUMMARY TABLE
def print_summary_table(instances):
    """Print a formatted summary of all instances."""
    cols = (f"{'Name':>5} | {'n':>3} | {'k':>3} | {'Grid':>5} | "
            f"{'NFZ':>3} | {'Bat Wh':>7} | {'W kg':>6} | "
            f"{'TotDem':>7} | {'|A\'|':>6} | {'NN Wh':>7}")
    print(cols)
    print("-" * len(cols))
    for name, inst in instances.items():
        td = sum(inst['demands'].values())
        print(
            f"{name:>5} | {inst['n_customers']:>3} | "
            f"{inst['n_drones']:>3} | {inst['grid_size']:>5.1f} | "
            f"{len(inst['no_fly_zones']):>3} | "
            f"{inst['battery']:>7.1f} | {inst['max_weight']:>6.1f} | "
            f"{td:>7.2f} | {len(inst['allowed_arcs']):>6} | "
            f"{inst['nn_energy']:>7.2f}"
        )



if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)

    print("Generating all benchmark instances...\n")
    instances = generate_all_instances(verbose=True)

    print("\n\nSUMMARY TABLE")
    print_summary_table(instances)

    # Save all
    for name, inst in instances.items():
        instance_to_json(inst, f"data/{name}.json")
    print(f"\nSaved {len(instances)} instances to data/")

    # Visualize one
    visualize_instance(instances['I06'],
                       title="I06",
                       save_path="data/I06_layout.png")
