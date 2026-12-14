import unittest

import numpy as np

from speech_tasks.budget import (
    reference_and_gain_at_k2,
    select_independent_budgets,
    select_task_set,
)


class BudgetSelectionTests(unittest.TestCase):
    def test_single_task_tie_uses_fixed_column_order(self):
        probabilities = np.full((6, 3), 0.5)
        labels = np.array([0, 1, 0, 1, 0, 1])
        result = select_task_set(probabilities, labels, 1)
        self.assertEqual(result["indices"], (0,))
        self.assertEqual(result["tie_break"], "AUROC, then fixed task order")

    def test_pair_tie_uses_lower_median_training_burden_then_order(self):
        probabilities = np.full((6, 3), 0.5)
        labels = np.array([0, 1, 0, 1, 0, 1])
        counts = np.array(
            [
                [1, 4, 2],
                [1, 4, 2],
                [1, 4, 2],
                [1, 4, 2],
                [1, 4, 2],
                [1, 4, 2],
            ]
        )
        result = select_task_set(probabilities, labels, 2, counts)
        # All pair AUROCs tie; (task 0, task 2) has burden 3 versus 5 and 6.
        self.assertEqual(result["indices"], (0, 2))
        self.assertEqual(result["median_summed_token_burden"], 3.0)

    def test_budgets_are_independent_and_full_budget_is_prespecified(self):
        labels = np.array([0, 0, 0, 1, 1, 1])
        probabilities = np.array(
            [
                [0.01062651, 0.32461023, 0.97261946],
                [0.22577341, 0.36046038, 0.16713547],
                [0.84143022, 0.17726169, 0.39221395],
                [0.34441989, 0.21243653, 0.55481606],
                [0.36037756, 0.94178833, 0.45813167],
                [0.71719275, 0.02743994, 0.83808271],
            ]
        )
        results = select_independent_budgets(probabilities, labels, [1, 2, 3])
        # The best single task is column 0 (fixed order breaks its tie with 2),
        # while the best pair is (1, 2): selections are not a nested path.
        self.assertEqual(results[1]["indices"], (0,))
        self.assertEqual(results[2]["indices"], (1, 2))
        self.assertEqual(results[3]["indices"], (0, 1, 2))
        self.assertEqual(results[3]["selection_basis"], "prespecified full battery")

    def test_reference_and_gain_uses_training_only_and_ties_by_task_order(self):
        labels = np.array([0, 0, 1, 1])
        probabilities = np.array(
            [
                [0.1, 0.2, 0.9],
                [0.2, 0.1, 0.8],
                [0.8, 0.9, 0.2],
                [0.9, 0.8, 0.1],
            ]
        )
        result = reference_and_gain_at_k2(probabilities, labels, (0, 1))
        self.assertEqual(result["reference_index"], 0)
        self.assertAlmostEqual(result["reference_auroc"], 1.0)
        self.assertAlmostEqual(result["pair_auroc"], 1.0)
        self.assertAlmostEqual(result["gain"], 0.0)

    def test_invalid_inputs_are_rejected(self):
        labels = np.array([0, 1, 0, 1])
        probabilities = np.full((4, 2), 0.5)
        with self.assertRaises(ValueError):
            select_task_set(probabilities, labels, 0)
        with self.assertRaises(ValueError):
            select_task_set(probabilities, labels, 2, np.ones((4, 1)))
        with self.assertRaises(ValueError):
            reference_and_gain_at_k2(probabilities, labels, (0, 0))


if __name__ == "__main__":
    unittest.main()
