import unittest
import numpy as np
from sklearn.model_selection import GroupKFold
from benchmark import Panel, candidates, evaluate, partitions, simulate, tune_once


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.data = simulate()
        self.svr = candidates(71)[2]

    def test_balanced(self):
        self.assertEqual(self.data.inputs.shape, (300, 3))
        self.assertTrue((self.data.uptake > 0).all())
        np.testing.assert_array_equal(np.bincount(self.data.compound), np.full(12, 25))

    def test_seed_changes_measurements(self):
        np.testing.assert_array_equal(self.data.uptake, simulate().uptake)
        self.assertFalse(np.allclose(self.data.uptake, simulate(72).uptake))

    def test_coverage_and_training_budget(self):
        for protocol in [True, False]:
            seen = []
            for train, test in partitions(self.data, 71, protocol):
                self.assertEqual((len(train), len(test)), (275, 25))
                self.assertTrue(set(train).isdisjoint(test))
                seen.extend(test)
            self.assertEqual(sorted(seen), list(range(300)))

    def test_distinct_questions(self):
        g = self.data.compound
        for protocol in [True, False]:
            for train, test in partitions(self.data, 71, protocol):
                if protocol:
                    self.assertTrue(set(g[train]).isdisjoint(g[test]))
                else:
                    self.assertTrue(set(g[test]) <= set(g[train]))

    def test_nested_folds(self):
        for train, test in partitions(self.data, 71, True):
            g = self.data.compound[train]
            for fit, tune in GroupKFold(3).split(g, groups=g):
                self.assertTrue(set(g[fit]).isdisjoint(g[tune]))
                self.assertTrue(set(train[tune]).isdisjoint(test))

    def test_no_target_leakage(self):
        train, test = next(partitions(self.data, 71, True))
        shifted = self.data.uptake.copy()
        shifted[test] += 1000
        other = Panel(self.data.inputs, shifted, self.data.compound)
        first, a = tune_once(self.data, train, test, self.svr)
        second, b = tune_once(other, train, test, self.svr)
        np.testing.assert_allclose(first, second)
        self.assertEqual(a, b)

    def test_end_to_end(self):
        data = simulate(size=5, levels=7)
        forecasts, choices = evaluate(data, 71, [self.svr])
        self.assertEqual(len(choices), 10)
        self.assertEqual(len(forecasts), 2)
        for prediction in forecasts.values():
            self.assertEqual(len(prediction), 35)
            self.assertTrue(np.isfinite(prediction).all())

    def test_reject_unbalanced_input(self):
        shorter = Panel(self.data.inputs[:-1], self.data.uptake[:-1], self.data.compound[:-1])
        with self.assertRaises(ValueError):
            list(partitions(shorter, 71, True))


if __name__ == "__main__":
    unittest.main()
