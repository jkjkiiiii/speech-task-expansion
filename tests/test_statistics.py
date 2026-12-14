"""Synthetic tests for the public-safe trajectory statistics API."""

import sys
import unittest
from pathlib import Path

import numpy as np


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from speech_tasks.statistics import paired_stratified_bootstrap, trajectory_summary


class StatisticsTests(unittest.TestCase):
    def setUp(self):
        self.labels = np.array([1, 1, 1, 0, 0, 0])
        # Six synthetic participants, three repeated paths, and four budgets.
        self.control = np.array(
            [
                [
                    [0.80, 0.75, 0.70, 0.65],
                    [0.70, 0.70, 0.65, 0.60],
                    [0.90, 0.85, 0.80, 0.75],
                ],
                [
                    [0.70, 0.65, 0.60, 0.55],
                    [0.80, 0.75, 0.70, 0.65],
                    [0.85, 0.80, 0.75, 0.70],
                ],
                [
                    [0.90, 0.85, 0.80, 0.75],
                    [0.85, 0.80, 0.75, 0.70],
                    [0.75, 0.70, 0.65, 0.60],
                ],
                [
                    [0.20, 0.25, 0.30, 0.35],
                    [0.30, 0.30, 0.35, 0.40],
                    [0.15, 0.20, 0.25, 0.30],
                ],
                [
                    [0.30, 0.35, 0.40, 0.45],
                    [0.20, 0.25, 0.30, 0.35],
                    [0.25, 0.30, 0.35, 0.40],
                ],
                [
                    [0.10, 0.15, 0.20, 0.25],
                    [0.15, 0.20, 0.25, 0.30],
                    [0.35, 0.30, 0.25, 0.20],
                ],
            ],
            dtype=float,
        )

    def test_ties_receive_half_credit(self):
        scores = np.zeros((4, 1, 2), dtype=float)
        labels = np.array([1, 1, 0, 0])
        summary = trajectory_summary(scores, labels)
        self.assertEqual(summary["mean_auroc"].tolist(), [0.5, 0.5])
        self.assertEqual(summary["final_auroc"], 0.5)
        self.assertEqual(summary["peak_to_final_decline"], 0.0)

    def test_decline_is_calculated_within_each_repeat(self):
        scores = np.array(
            [
                [[0.9, 0.9, 0.2], [0.9, 0.2, 0.2], [0.9, 0.9, 0.9]],
                [[0.8, 0.8, 0.3], [0.8, 0.3, 0.3], [0.8, 0.8, 0.8]],
                [[0.2, 0.2, 0.8], [0.2, 0.8, 0.8], [0.2, 0.2, 0.2]],
                [[0.1, 0.1, 0.7], [0.1, 0.7, 0.7], [0.1, 0.1, 0.1]],
            ],
            dtype=float,
        )
        summary = trajectory_summary(scores, np.array([1, 1, 0, 0]))
        np.testing.assert_allclose(summary["mean_auroc"], [1.0, 2.0 / 3.0, 1.0 / 3.0])
        np.testing.assert_allclose(summary["decline_by_repeat"], [1.0, 1.0, 0.0])
        self.assertAlmostEqual(summary["peak_to_final_decline"], 2.0 / 3.0)

    def test_identical_candidate_has_zero_paired_contrast(self):
        result = paired_stratified_bootstrap(
            self.control,
            {"same": self.control.copy()},
            self.labels,
            n_boot=200,
            seed=7,
        )
        contrast = result["contrasts"]["same"]
        self.assertEqual(contrast["final_auroc"]["estimate"], 0.0)
        self.assertEqual(contrast["final_auroc"]["interval"], [0.0, 0.0])
        self.assertEqual(contrast["peak_to_final_decline"]["estimate"], 0.0)
        self.assertEqual(contrast["peak_to_final_decline"]["interval"], [0.0, 0.0])

    def test_candidate_improvement_is_reported_in_expected_direction(self):
        weak_control = self.control.copy()
        weak_control[:, :, -1] = np.array(
            [
                [0.20, 0.20, 0.20],
                [0.30, 0.30, 0.30],
                [0.40, 0.40, 0.40],
                [0.50, 0.50, 0.50],
                [0.60, 0.60, 0.60],
                [0.70, 0.70, 0.70],
            ]
        )
        candidate = weak_control.copy()
        # Make the last budget a strictly better ranking for every repeat.
        candidate[:, :, -1] = np.array(
            [
                [0.95, 0.90, 0.85],
                [0.85, 0.80, 0.75],
                [0.75, 0.70, 0.65],
                [0.25, 0.20, 0.15],
                [0.15, 0.10, 0.05],
                [0.05, 0.00, -0.05],
            ]
        )
        result = paired_stratified_bootstrap(
            weak_control,
            {"improved": candidate},
            self.labels,
            n_boot=300,
            seed=11,
        )
        contrast = result["contrasts"]["improved"]
        self.assertGreater(contrast["final_auroc"]["estimate"], 0.0)
        self.assertGreaterEqual(
            contrast["final_auroc"]["interval"][1],
            contrast["final_auroc"]["interval"][0],
        )

    def test_validation_rejects_nonbinary_labels(self):
        with self.assertRaises(ValueError):
            trajectory_summary(self.control, [0, 1, 2, 0, 1, 0])


if __name__ == "__main__":
    unittest.main()
