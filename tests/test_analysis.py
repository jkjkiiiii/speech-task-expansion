"""Synthetic checks of selection and the direction and scale of paired contrasts."""

import unittest
import numpy as np
from speech_tasks.analysis import predict_budgets, expansion_contrasts


class AnalysisTests(unittest.TestCase):
    def test_held_out_reference(self):
        y = np.array([0, 0, 1, 1])
        train = np.array(
            [[0.1, 0.8, 0.3], [0.2, 0.7, 0.2], [0.9, 0.3, 0.2], [0.7, 0.1, 0.1]]
        )
        test = 1 - train
        by_budget, pairs = predict_budgets(train, test, y, np.ones_like(train))
        self.assertEqual(pairs[(0, 1)]["reference_index"], 0)
        np.testing.assert_allclose(pairs[(0, 1)]["reference"], test[:, 0])
        np.testing.assert_allclose(by_budget[1], test[:, 0])
        np.testing.assert_allclose(by_budget[3], test.mean(1))

    def test_paired_direction(self):
        y = np.array([0, 1, 0, 1, 0, 1])
        better = np.column_stack([y, y])[:, None, :]
        worse = np.column_stack([y, 1 - y])[:, None, :]
        pred = {k: worse for k in ("convex", "stacking", "fixed_025")}
        pred["score_only"] = better
        out = expansion_contrasts(pred, y, n_boot=40)
        for result in out.values():
            self.assertAlmostEqual(result["final_auroc"]["estimate"], 1)
            self.assertAlmostEqual(result["peak_to_final_decline"]["estimate"], -1)
            np.testing.assert_allclose(
                result["peak_to_final_decline"]["interval"], [-1, -1]
            )
