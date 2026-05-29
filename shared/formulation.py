from pulp import (
    LpProblem, LpMinimize, LpVariable, lpSum, LpBinary
)


def build_model(instance):
    """
    Parameters:
    instance : data generated

        Required keys:
            n_customers  : int
            customers    : list[int]   [1..n]
            drones       : list[int]   [0..k-1]
            allowed_arcs : set of (i,j) tuples
            distances    : dict {(i,j): float}  km
            demands      : dict {customer: float}  kg
            battery      : float  Wh per drone
            max_weight   : float  kg per drone
            drone_mass   : float  kg
            alpha        : float  Wh/(km*kg)

    Returns:
    prob : LpProblem

    x : dict  {(i,j,k): LpVariable}
        Binary routing variables.
        x[i,j,k] = 1 means drone k flies from node i to node j.

    u : dict  {(i,k): LpVariable}
        MTZ position variables.
        u[i,k] = position of customer i in drone k's route sequence.

    L : dict  {(i,j,k): LpVariable}
        Remaining payload variables.
        L[i,j,k] = kg of payload drone k still carries when it
        departs node i toward node j.

    P : dict  {(i,j,k): LpVariable}
        Linearized product P[i,j,k] = x[i,j,k] * L[i,j,k].
        Needed because the objective contains the product of a
        binary variable and a continuous variable, which is
        nonlinear. P linearizes this exactly via constraints C9a-C9c.

    """

    # Unpack instance
    n         = instance['n_customers']
    customers = instance['customers']
    drones    = instance['drones']
    allowed   = instance['allowed_arcs']   # set of (i,j) tuples in A'
    dist      = instance['distances']
    demands   = instance['demands']
    battery   = instance['battery']
    max_w     = instance['max_weight']
    alpha     = instance['alpha']
    m_drone   = instance['drone_mass']

    # Decision variables

    # x[i,j,k] — primary routing variable
    # Binary: 1 if drone k flies arc (i→j), 0 otherwise.
    # Only created for arcs in A' (allowed_arcs).
    # Arcs crossing no-fly zones are not in A' and therefore have no
    # variable — this enforces C7 implicitly without adding constraints.
    x = {
        (i, j, k): LpVariable(f"x_{i}_{j}_{k}", cat=LpBinary)
        for (i, j) in allowed
        for k in drones
    }

    # u[i,k] — MTZ subtour elimination position variable
    # Continuous in [1, n]. Represents the order in which drone k
    # visits customer i. Only needed for customers (not depot).
    # Does not appear in objective — purely a structural variable.
    u = {
        (i, k): LpVariable(f"u_{i}_{k}", lowBound=1, upBound=n)
        for i in customers
        for k in drones
    }

    # L[i,j,k] — remaining payload variable
    # Continuous >= 0. The kg of packages drone k still carries
    # when it departs node i heading to node j.
    # At depot departure: L[0,j,k] = total load for that trip.
    # After each delivery at customer i: load decreases by demands[i].
    # On the final return arc to depot: L = 0.
    L = {
        (i, j, k): LpVariable(f"L_{i}_{j}_{k}", lowBound=0)
        for (i, j) in allowed
        for k in drones
    }

    # P[i,j,k] — linearized product of x[i,j,k] and L[i,j,k]
    # The energy objective requires alpha * d_ij * (m_drone + L_ijk)
    # only when x_ijk = 1. Writing this directly gives a bilinear term
    # x_ijk * L_ijk which is nonlinear and cannot go into a MILP.
    # P_ijk = x_ijk * L_ijk is the exact linearization, enforced by
    # constraints C9a, C9b, C9c below.
    P = {
        (i, j, k): LpVariable(f"P_{i}_{j}_{k}", lowBound=0)
        for (i, j) in allowed
        for k in drones
    }

    # ------------------------------------------------------------------
    # Problem definition
    # ------------------------------------------------------------------
    prob = LpProblem("Drone_Delivery_MILP", LpMinimize)

    # ------------------------------------------------------------------
    # Objective function
    # ------------------------------------------------------------------
    # Minimize total energy across all drones and all used arcs.
    #
    # Energy on arc (i→j) for drone k:
    #     alpha * d_ij * m_drone * x_ijk      ← drone body mass cost
    #   + alpha * d_ij * P_ijk               ← payload cost
    #
    # The m_drone term: drone always carries its own body mass whether
    # loaded or not. Multiplied by x_ijk so it is zero on unused arcs.
    #
    # The P_ijk term: P_ijk = x_ijk * L_ijk (via C9a-C9c).
    # When arc is used (x=1): P_ijk = L_ijk (actual remaining payload).
    # When arc not used (x=0): P_ijk = 0 (enforced by C9a).
    # So the full energy term is nonzero only on actually flown arcs.
    #
    # Why not write alpha * d_ij * x_ijk * (m_drone + L_ijk)?
    # Because x_ijk * L_ijk is a product of two variables — nonlinear.
    # P_ijk is the exact linear equivalent. See C9 below.

    prob += lpSum(
        alpha * dist[(i, j)] * (m_drone * x[(i, j, k)] + P[(i, j, k)])
        for (i, j) in allowed
        for k in drones
    ), "Objective_Total_Energy_Wh"

    # C1

    for i in customers:
        prob += (
            lpSum(
                x[(j, i, k)]
                for (j, ii) in allowed if ii == i
                for k in drones
            ) == 1
        ), f"C1_visit_{i}"

    # C2

    for k in drones:
        prob += (
            lpSum(
                x[(0, j, k)]
                for (zero, j) in allowed if zero == 0
            ) == 1
        ), f"C2_depart_{k}"

   
    # C3

    for k in drones:
        prob += (
            lpSum(
                x[(i, 0, k)]
                for (i, zero) in allowed if zero == 0
            ) == 1
        ), f"C3_return_{k}"

    # C4

    for i in customers:
        for k in drones:
            arrivals   = lpSum(
                x[(j, i, k)] for (j, ii) in allowed if ii == i
            )
            departures = lpSum(
                x[(i, j, k)] for (ii, j) in allowed if ii == i
            )
            prob += (arrivals == departures), f"C4_flow_{i}_{k}"

    # C5

    for k in drones:
        prob += (
            lpSum(
                alpha * dist[(i, j)] * (
                    m_drone * x[(i, j, k)] + P[(i, j, k)]
                )
                for (i, j) in allowed
            ) <= battery
        ), f"C5_battery_{k}"

    # C6

    for k in drones:
        prob += (
            lpSum(
                demands[i] * lpSum(
                    x[(i, j, k)]
                    for (ii, j) in allowed if ii == i
                )
                for i in customers
            ) <= max_w
        ), f"C6_payload_{k}"

    # C8

    for i in customers:
        for j in customers:
            if i != j and (i, j) in allowed:
                for k in drones:
                    prob += (
                        u[(i, k)] - u[(j, k)] + n * x[(i, j, k)] <= n - 1
                    ), f"C8_mtz_{i}_{j}_{k}"

    # C9

    for (i, j) in allowed:
        for k in drones:

            # C9a: P <= max_w * x  (forces P=0 when arc unused)
            prob += (
                P[(i, j, k)] <= max_w * x[(i, j, k)]
            ), f"C9a_{i}_{j}_{k}"

            # C9b: P <= L  (P cannot exceed actual load)
            prob += (
                P[(i, j, k)] <= L[(i, j, k)]
            ), f"C9b_{i}_{j}_{k}"

            # C9c: P >= L - max_w*(1-x)  (forces P=L when arc used)
            prob += (
                P[(i, j, k)] >= L[(i, j, k)] - max_w * (1 - x[(i, j, k)])
            ), f"C9c_{i}_{j}_{k}"

    # C10

    # C10a: initial load at depot departure
    for k in drones:
        # Total load assigned to drone k
        total_load_k = lpSum(
            demands[i] * lpSum(
                x[(i, j, k)]
                for (ii, j) in allowed if ii == i
            )
            for i in customers
        )
        for (zero, j) in allowed:
            if zero != 0:
                continue
            prob += (
                L[(0, j, k)] >= total_load_k
                - max_w * (1 - x[(0, j, k)])
            ), f"C10a_lo_{j}_{k}"

            prob += (
                L[(0, j, k)] <= total_load_k
                + max_w * (1 - x[(0, j, k)])
            ), f"C10a_hi_{j}_{k}"

    # C10b: load decreases by demands[j] after delivering at j
    for j in customers:
        incoming = [(i, jj) for (i, jj) in allowed if jj == j]
        outgoing = [(jj, l) for (jj, l) in allowed if jj == j]

        for (i, _) in incoming:
            for (_, l) in outgoing:
                for k in drones:
                    slack = 2 * max_w * (
                        2 - x[(i, j, k)] - x[(j, l, k)]
                    )
                    prob += (
                        L[(j, l, k)] >= L[(i, j, k)]
                        - demands[j] - slack
                    ), f"C10b_lo_{i}_{j}_{l}_{k}"

                    prob += (
                        L[(j, l, k)] <= L[(i, j, k)]
                        - demands[j] + slack
                    ), f"C10b_hi_{i}_{j}_{l}_{k}"

    return prob, x, u, L, P