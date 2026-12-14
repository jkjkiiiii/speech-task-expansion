import unittest
import numpy as np
from scipy.special import expit
from speech_tasks import evaluate_split
from speech_tasks.fusion import technical_checks, replay_raw, choose_pair, Adoption
from examples.demo import fixture


class ExpansionTests(unittest.TestCase):
    def test_contract_replay_and_fixed_weights(self):
        for k in (3, 6):
            data = fixture(k)
            p, state, check = evaluate_split(**data)
            self.assertEqual(len(p), 11)
            self.assertLess(check["max_replay_error"], 1e-12)
            self.assertEqual(p["hold"].shape, (14, k - 1))
            np.testing.assert_array_equal(p["hold"][:, 0], p["hold"][:, -1])
            np.testing.assert_allclose(p["equal"][:, -1], data["test"].mean(1))
            raw = replay_raw(data["test"], state["original"])
            np.testing.assert_allclose(
                p["fixed_025"], expit(0.75 * raw[:, [0]] + 0.25 * raw)
            )
            np.testing.assert_allclose(p["residual_full"], expit(raw))
            for a in p.values():
                np.testing.assert_array_equal(a[:, 0], p["hold"][:, 0])
            self.assertEqual(
                [h["seed"] for h in state["adopters"]["score_only"]],
                list(range(123, 123 + k - 2)),
            )

    def test_invalid_folds(self):
        d = fixture()
        d["middle"][0]["train_index"][0] = d["middle"][0]["validation_index"][0]
        with self.assertRaises(ValueError):
            evaluate_split(**d)
        d = fixture()
        d["middle"].pop()
        with self.assertRaises(ValueError):
            evaluate_split(**d)

    def test_invalid_probabilities_and_pair(self):
        d = fixture()
        with self.assertRaises(ValueError):
            evaluate_split(**d, pair=[1, 1])
        d["test"][0, 1] = np.nan
        with self.assertRaises(ValueError):
            evaluate_split(**d)

    def test_ties_and_rejection(self):
        p = np.full((4, 3), 0.5)
        y = np.array([1, 0, 1, 0])
        self.assertEqual(choose_pair(p, y, p), [0, 1])
        self.assertEqual(choose_pair(p, y, np.tile([3, 1, 2], (4, 1))), [1, 2])
        self.assertEqual(Adoption().fit(p[:, 0], np.zeros(4), y, 12).alpha, 0)

    def test_gradients(self):
        self.assertLess(technical_checks()["gradient_max_error"], 1e-7)
