# Drone-Based Delivery Optimization — Rule-Based (NO RL)

This project solves a drone delivery routing problem with multiple drones.
It uses deterministic and heuristic rule-based optimization methods; it does
not use reinforcement learning (RL).
The objective is to minimize total energy consumption while ensuring every
customer is served exactly once and all routes satisfy payload, battery,
no-fly-zone, and collision-separation constraints.

## Problem

A depot distributes packages to customers in a two-dimensional area. Each
drone starts and ends at the depot, carries a limited payload, and has a
finite battery. Customer demands are removed from the payload after each
delivery, so energy consumption depends on both distance and the remaining
payload.

The optimization minimizes:

```text
total energy = sum(alpha * distance * (drone mass + remaining payload))
```

The model also accounts for:

- Customer visit and route-flow constraints
- Maximum payload per drone
- Maximum battery energy per drone
- Forbidden arcs crossing no-fly zones
- Subtour elimination
- Safe separation between drones

## Solvers

The project contains three approaches:

- `branch_and_bound.py` - custom branch-and-bound solver using a MILP
  relaxation and a greedy upper-bound heuristic
- `genetic_algorithm.py` - genetic algorithm with permutation/separator
  encoding, crossover, mutation, elitism, and repair
- `simulated_annealing.py` - simulated annealing with relocate, swap, and
  2-opt neighborhood moves

The shared MILP formulation is in `shared/formulation.py`.

## Project Structure

```text
data/
  instance_generator.py       Instance generation and visualization
  I01.json ... I10.json       Committed benchmark instances
shared/
  formulation.py              PuLP MILP formulation
  utils.py                    Energy, feasibility, and collision utilities
tests/
  test_project.py             Focused regression tests
results/
  sa_results.csv              Example simulated-annealing results
branch_and_bound.py           Branch-and-bound solver
genetic_algorithm.py          Genetic-algorithm solver
simulated_annealing.py        Simulated-annealing solver
ga_results.csv                Example genetic-algorithm results
requirements.txt              Pinned runtime dependencies
```

## Requirements

- Python 3.10 or newer
- NumPy
- Matplotlib
- PuLP

Install the pinned dependencies:

```bash
python -m pip install -r requirements.txt
```

The requirements pin `pulp<4` because the branch-and-bound solver uses the
`PULP_CBC_CMD` API available in PuLP 3.x.

## Usage

Run one generated benchmark instance:

```bash
python genetic_algorithm.py --instance I01 --plot
python simulated_annealing.py --instance I01 --plot
python branch_and_bound.py --instance I01 --plot
```

Generate a custom instance:

```bash
python genetic_algorithm.py --customers 10 --drones 3 --nfz 1 --seed 42 --plot
python simulated_annealing.py --customers 10 --drones 3 --nfz 1 --seed 42 --plot
python branch_and_bound.py --customers 5 --drones 2 --nfz 1 --seed 101 --plot
```

Run all benchmark instances and write CSV results:

```bash
python genetic_algorithm.py --all --csv results/ga_results.csv
python simulated_annealing.py --all --csv results/sa_results.csv
```

The ten benchmark instances are also committed as JSON files under `data/`.
Regenerate them with:

```bash
python -c "from data.instance_generator import generate_all_instances, instance_to_json; instances=generate_all_instances(verbose=False); [instance_to_json(inst, f'data/{name}.json') for name,inst in instances.items()]"
```

Use `--help` with any solver for its complete command-line options.

## Testing

Run the focused regression suite:

```bash
python -m unittest discover -s tests -v
```

The tests cover dynamic-payload energy, feasible-incumbent tracking, I07 GA
repair, JSON round-trip serialization, collision-report semantics, and
Windows `cp1252` console compatibility.

## Output

Solvers report the best feasible route assignment, total energy in Wh,
constraint violations, runtime, and comparison with the nearest-neighbor
reference solution. Plotting can visualize customer locations, no-fly zones,
and drone routes.

Collision separation is reported as a post-solution safety metric. It does
not change the optimization feasibility result, matching the report's
post-solution collision-check design.

## License

This project is licensed under the [MIT License](LICENSE).
