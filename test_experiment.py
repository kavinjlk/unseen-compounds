import unittest

import numpy as np

from experiment import folds, measurements, predict_oof


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.x, self.y, self.groups = measurements(5, compounds=6)

    def test_balanced_folds_and_exactly_once_coverage(self):
        for holdout in (True, False):
            counts = np.zeros(len(self.groups), dtype=int)
            for train, test in folds(self.groups, holdout, 7):
                self.assertEqual(len(test), 48)
                self.assertEqual(len(train), 240)
                self.assertFalse(set(train) & set(test))
                counts[test] += 1
            self.assertTrue((counts == 1).all())

    def test_holdout_has_no_compounds_in_common(self):
        for train, test in folds(self.groups, True, 7):
            self.assertFalse(set(self.groups[train]) & set(self.groups[test]))
            self.assertEqual(len(set(self.groups[test])), 1)

    def test_predictions_do_not_use_held_out_targets(self):
        changed = self.y.copy()
        mask = self.groups == 0
        changed[mask] += 500
        original = predict_oof(self.x, self.y, self.groups, True, 7, trees=6)
        perturbed = predict_oof(self.x, changed, self.groups, True, 7, trees=6)
        np.testing.assert_allclose(original[mask], perturbed[mask])

    def test_repeatable_measurements(self):
        np.testing.assert_array_equal(self.y, measurements(5, compounds=6)[1])
        self.assertTrue((self.y >= 0).all())


if __name__ == '__main__':
    unittest.main()
