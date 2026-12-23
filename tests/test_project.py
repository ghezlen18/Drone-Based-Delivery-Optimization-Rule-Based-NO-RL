import math
import os
import random
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from data.instance_generator import (
    generate_instance,
    instance_from_json,
    instance_to_json,
)
from genetic_algorithm import (
    GA_Config,
    GeneticAlgorithmSolver,
    decode,
    encode,
    repair,
)
from shared.utils import evaluate_solution, route_total_energy


class UtilityTests(unittest.TestCase):
    def test_dynamic_payload_energy(self):
        instance = {
            'coords': {0: (0.0, 0.0), 1: (3.0, 4.0), 2: (0.0, 5.0)},
            'demands': {1: 2.0, 2: 3.0},
            'alpha': 1.0,
            'drone_mass': 2.0,
        }
        expected = 45.0 + 5.0 * math.sqrt(10.0)
        self.assertAlmostEqual(
            route_total_energy([1, 2], instance),
            expected,
        )

    def test_collision_report_is_post_solution_metric(self):
        instance = generate_instance(
            n_customers=5,
            n_drones=2,
            grid_size=15.0,
            n_no_fly_zones=0,
            seed=101,
            verbose=False,
        )
        result = evaluate_solution(instance['nn_routes'], instance)
        self.assertTrue(result['feasible'])
        self.assertTrue(result['collision_report'])


class GeneticAlgorithmTests(unittest.TestCase):
    def test_only_feasible_solution_updates_incumbent(self):
        instance = generate_instance(
            n_customers=5,
            n_drones=2,
            grid_size=15.0,
            n_no_fly_zones=0,
            seed=101,
            verbose=False,
        )
        solver = GeneticAlgorithmSolver(
            instance,
            GA_Config(population_size=2, n_generations=1, seed=1),
            verbose=False,
        )

        bad_chrom = encode(
            [instance['customers'], []],
            len(instance['customers']),
            instance['n_drones'],
        )
        solver._update_best([bad_chrom])
        self.assertIsNone(solver.best_routes)

        valid_chrom = encode(
            instance['nn_routes'],
            len(instance['customers']),
            instance['n_drones'],
        )
        solver._update_best([valid_chrom])
        self.assertIsNotNone(solver.best_routes)
        self.assertTrue(
            evaluate_solution(solver.best_routes, instance)['feasible']
        )

    def test_repair_returns_feasible_i07_routes(self):
        instance = generate_instance(
            n_customers=18,
            n_drones=4,
            grid_size=25.0,
            n_no_fly_zones=3,
            seed=107,
            verbose=False,
        )
        bad_chrom = encode(
            [instance['customers'], [], [], []],
            len(instance['customers']),
            instance['n_drones'],
        )
        repaired = repair(bad_chrom, instance, random.Random(1))
        routes = decode(repaired, instance['n_drones'])
        self.assertTrue(evaluate_solution(routes, instance)['feasible'])


class SerializationTests(unittest.TestCase):
    def test_instance_json_round_trip(self):
        instance = generate_instance(
            n_customers=5,
            n_drones=2,
            grid_size=15.0,
            n_no_fly_zones=0,
            seed=101,
            verbose=False,
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, 'I01.json')
            instance_to_json(instance, path)
            loaded = instance_from_json(path)

        self.assertEqual(loaded['allowed_arcs'], instance['allowed_arcs'])
        self.assertEqual(loaded['distances'], instance['distances'])
        self.assertEqual(loaded['coords'], instance['coords'])
        self.assertEqual(loaded['demands'], instance['demands'])
        self.assertEqual(loaded['nn_routes'], instance['nn_routes'])


class ConsoleTests(unittest.TestCase):
    def test_ga_runs_with_cp1252_output(self):
        env = os.environ.copy()
        env['PYTHONIOENCODING'] = 'cp1252'
        result = subprocess.run(
            [
                sys.executable,
                os.path.join(ROOT, 'genetic_algorithm.py'),
                '--instance',
                'I01',
                '--pop',
                '2',
                '--gen',
                '1',
                '--ga-seed',
                '1',
            ],
            cwd=ROOT,
            env=env,
            capture_output=True,
            encoding='cp1252',
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
