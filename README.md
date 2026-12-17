# Drone-Based Delivery Optimization

This project solves a drone delivery routing problem with multiple drones.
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
shared/
  formulation.py              PuLP MILP formulation
  utils.py                    Energy, feasibility, and collision utilities
results/
  sa_results.csv              Example simulated-annealing results
branch_and_bound.py           Branch-and-bound solver
genetic_algorithm.py          Genetic-algorithm solver
simulated_annealing.py        Simulated-annealing solver
ga_results.csv                Example genetic-algorithm results
```

## Requirements

- Python 3.10 or newer
- NumPy
- Matplotlib
- PuLP

Install the dependencies:

```bash
python -m pip install numpy matplotlib pulp
```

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

Use `--help` with any solver for its complete command-line options.

## Output

Solvers report the best feasible route assignment, total energy in Wh,
constraint violations, runtime, and comparison with the nearest-neighbor
reference solution. Plotting can visualize customer locations, no-fly zones,
and drone routes.
