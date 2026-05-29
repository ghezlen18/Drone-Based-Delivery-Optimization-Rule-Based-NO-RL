"""
utility functions:
    route_total_energy()   compute energy for one route
    evaluate_solution()   check all constraints, return metrics
    check_collisions()   post-solution safety simulation
"""

import math

def euclidean(p1, p2):
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)


#total energy consumed by one drone in one route with dynamic weights 
def route_total_energy(route, instance): 
    
    """
    The drone carries ALL assigned packages when it leaves the depot.
    After each delivery, that customer's package weight is removed.
    So energy decreases along the route as packages are delivered.

    Parameters:
    route    : list of int
               nodes in visit order, no depot
    instance : dict
               data generated

    Returns: total energy in Wh
    """
    if not route:
        return 0.0

    coords   = instance['coords'] #customer coordinates on the xy plane
    demands  = instance['demands'] #package weights 
    alpha    = instance['alpha']
    m_drone  = instance['drone_mass']

    full_route = [0] + route + [0] #add the depot at the beginning and end of the route

    #Load starts full at the beginning (all packages carried)
    #decreases by q_i after each customer delivery
    remaining = sum(demands[c] for c in route)
    total_energy = 0.0

    for step in range(len(full_route) - 1):
        i = full_route[step]
        j = full_route[step + 1]
        d = euclidean(coords[i], coords[j])
        total_energy += alpha * d * (m_drone + remaining)

        if j != 0:
            remaining -= demands[j]

    return total_energy


#check constraints and compute metrics (feasibility and validity of a solution)
def evaluate_solution(routes, instance):
    """
    Parameters:
    routes   : list of lists
               One list per drone, containing nodes visited in order
               Depot NOT included. Unused drones get empty list []
    instance : dict

    Returns:
    dict with keys:
        total_energy     : float   sum of all drone energies in Wh
        feasible         : bool    True only if zero violations
        violations       : list    strings describing each violation
        per_drone        : list    per-drone breakdown dicts
        collision_report : list    collision violations (if any)
    """
    customers    = instance['customers']
    demands      = instance['demands']
    allowed      = instance['allowed_arcs']
    battery      = instance['battery']
    max_w        = instance['max_weight']
    coords       = instance['coords']
    speed        = instance['speed']
    service_time = instance['service_time']
    d_min        = instance['d_min']

    violations = []
    per_drone  = []
    all_served = []
    total_energy = 0.0

    for k, route in enumerate(routes):
        if not route:
            per_drone.append({
                'drone':     k,
                'customers': [],
                'load_kg':   0.0,
                'energy_wh': 0.0,
            })
            continue

        #check every arc in this route is allowed (C7)
        full = [0] + route + [0]
        for seg in range(len(full) - 1):
            arc = (full[seg], full[seg + 1])
            if arc not in allowed:
                violations.append(f"Drone {k}: arc {arc} not in allowed arcs")

        #payload check (C6)
        load = sum(demands[c] for c in route)
        if load > max_w + 1e-6:
            violations.append(
                f"Drone {k}: load {load:.3f} kg "
                f"> limit {max_w:.3f} kg"
            )

        #battery check (C5)
        energy = route_total_energy(route, instance)
        if energy > battery + 1e-6:
            violations.append(
                f"Drone {k}: energy {energy:.3f} Wh "
                f"> battery {battery:.3f} Wh"
            )

        total_energy += energy
        all_served   += route
        per_drone.append({
            'drone':     k,
            'customers': route,
            'load_kg':   round(load, 4),
            'energy_wh': round(energy, 4),
        })

    #every customer served at least once (C1)
    served_set = set(all_served)
    for c in customers:
        if c not in served_set:
            violations.append(f"Customer {c} not served")

    #no customer served more than once (C1)
    if len(all_served) != len(set(all_served)):
        from collections import Counter
        counts = Counter(all_served)
        for c, cnt in counts.items():
            if cnt > 1:
                violations.append(
                    f"Customer {c} served {cnt} times"
                )

    # Collision check (simulation)
    collision_report = check_collisions(
        routes, coords, speed, service_time, d_min
    )

    return {
        'total_energy':     round(total_energy, 4),
        'feasible':         len(violations) == 0,
        'violations':       violations,
        'per_drone':        per_drone,
        'collision_report': collision_report,
    }



def check_collisions(routes, coords, speed,
                     service_time, d_min, dt=0.5):
    """
    Post-solution discrete-time simulation to detect unsafe proximity or collisions.
    reports violations if found

    Parameters:
    routes       : list of lists  (customer sequences)
    coords       : dict  node -> (x, y) coordinates
    speed        : float constant flight speed
    service_time : float minutes spent at each customer stop (1 min)
    d_min        : float km minimum safe separation (100m)
    dt           : float minutes between simulation steps (0.5 min)

    Returns:
    list of dicts, each with:
        time_min    : float  simulation time of violation
        drone_i     : int
        drone_j     : int
        distance_km : float  actual separation at that moment
    """

    def build_timeline(route):
        """
        Build list of (arrival_time_minutes, node) waypoints.
        Includes service time pauses at customer stops.
        """
        full = [0] + (route or []) + [0]
        timeline = [(0.0, 0)]
        t = 0.0
        for seg in range(len(full) - 1):
            i, j = full[seg], full[seg + 1]
            t += (euclidean(coords[i], coords[j]) / speed) * 60.0
            timeline.append((t, j))
            if j != 0:          # pause at customer, not at depot
                t += service_time
        return timeline

    def position_at(timeline, t_min):
        """
        Drone position at time t_min by linear interpolation.
        If done, stays at depot.
        """
        for seg in range(len(timeline) - 1):
            t0, n0 = timeline[seg]
            t1, n1 = timeline[seg + 1]

            if t0 <= t_min <= t1:
                if t1 == t0:
                    return coords[n1]
                frac = (t_min - t0) / (t1 - t0)
                x = coords[n0][0] + frac * (coords[n1][0] - coords[n0][0])
                y = coords[n0][1] + frac * (coords[n1][1] - coords[n0][1])
                return (x, y)

            # Hovering at customer between arrival and next departure
            if seg + 1 < len(timeline) - 1:
                t_next = timeline[seg + 2][0]
                if t1 <= t_min <= t_next and n1 != 0:
                    return coords[n1]

        return coords[0]    # finished route, back at depot

    timelines = [build_timeline(r) for r in routes]
    if not timelines:
        return []

    max_time = max(tl[-1][0] for tl in timelines)
    violations = []
    t = 0.0

    while t <= max_time + dt:
        positions = [position_at(tl, t) for tl in timelines]

        for i in range(len(positions)):
            for j in range(i + 1, len(positions)):
                dist = euclidean(positions[i], positions[j])
                if dist < d_min:
                    violations.append({
                        'time_min':    round(t, 2),
                        'drone_i':     i,
                        'drone_j':     j,
                        'distance_km': round(dist, 4),
                    })
        t += dt

    return violations
