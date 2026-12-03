import json
import math
from pathlib import Path
import tempfile
import unittest

from app.src.cli import main, solve
from app.src.model import Problem


DATA = Path(__file__).resolve().parents[1] / 'data' / 'example.json'


class SolverTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(DATA.read_text())
        self.problem = Problem.from_json(self.data)

    def test_expected_analytic(self):
        self.assertAlmostEqual(solve(self.problem, 'lagrange', 'expected')['order'],
                               math.sqrt(32 / 1.75))

    def test_worst_analytic(self):
        result = solve(self.problem, 'lagrange', 'worst')
        self.assertEqual((result['order'], result['reserve'], result['criterion']), (4, 8, 12))

    def test_methods_agree_and_plans_are_feasible(self):
        for mode in ('expected', 'worst'):
            exact = solve(self.problem, 'lagrange', mode)
            approximate = solve(self.problem, 'broken-lines', mode)
            self.assertTrue(all(approximate['checks'].values()))
            self.assertLessEqual(abs(approximate['criterion'] - exact['criterion']),
                                 approximate['gap'] + 1e-10)
            self.assertEqual(approximate['status'], 'tolerance_met')

    def test_rejects_bad_probabilities(self):
        self.data['scenarios'][0]['prob'] = 1
        with self.assertRaisesRegex(ValueError, 'суммироваться'):
            Problem.from_json(self.data)

    def test_reports_limit_instead_of_claiming_accuracy(self):
        result = solve(self.problem, 'broken-lines', 'expected', limit=0)
        self.assertEqual(result['status'], 'limit')
        self.assertGreater(result['gap'], 0.001)

    def test_export(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'result.json'
            main([str(DATA), str(output)])
            self.assertEqual(len(json.loads(output.read_text())['runs']), 4)

    def test_more_capacity(self):
        self.data['capacity'] = 14
        for mode in ('expected', 'worst'):
            self.assertAlmostEqual(solve(Problem.from_json(self.data), 'lagrange', mode)
                                   ['order'], math.sqrt(32))
