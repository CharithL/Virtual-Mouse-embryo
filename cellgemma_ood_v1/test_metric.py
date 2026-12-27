"""Checks on the scorer. These run anywhere; no GPU, no model, no data."""
import unittest
import numpy as np
from metric import (true_delta, mean_shift_baseline, pearson_delta,
                    evaluate, verdict)


class TestMetric(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_true_delta(self):
        ctrl = np.zeros((10, 5))
        pert = np.ones((10, 5)) * 3
        np.testing.assert_allclose(true_delta(pert, ctrl), np.full(5, 3.0))

    def test_baseline_excludes_held_out(self):
        deltas = np.array([[100.0, 100.0], [1.0, 1.0], [1.0, 1.0]])
        # the outlier must not inform its own baseline
        np.testing.assert_allclose(mean_shift_baseline(deltas, 0), [1.0, 1.0])
        # but it does inform the others'
        self.assertGreater(mean_shift_baseline(deltas, 1)[0], 50.0)

    def test_baseline_needs_two(self):
        with self.assertRaises(ValueError):
            mean_shift_baseline(np.array([[1.0, 2.0]]), 0)

    def test_perfect_and_null_prediction(self):
        true = self.rng.normal(size=200)
        self.assertAlmostEqual(pearson_delta(true, true), 1.0, places=10)
        self.assertLess(abs(pearson_delta(self.rng.normal(size=200), true)), 0.25)

    def test_constant_vector_is_nan(self):
        self.assertTrue(np.isnan(pearson_delta(np.ones(10), np.arange(10.0))))

    def test_shared_response_inflates_baseline(self):
        """The case the test must survive: a strong shared response.

        If every perturbation moves the same genes, the mean shift alone
        scores well and the model must beat it on the residual, not on the
        shared part. A metric that cannot show this would pass CellGemma
        on the common signal.
        """
        shared = self.rng.normal(size=300) * 5.0
        resid = self.rng.normal(size=(12, 300)) * 1.0
        deltas = shared + resid
        baseline_only = np.tile(shared, (12, 1))          # knows shared, not residual
        with_residual = deltas.copy()                      # knows both
        s_base = evaluate(deltas, baseline_only)
        s_full = evaluate(deltas, with_residual)
        self.assertGreater(s_base["median_baseline_r"], 0.8)   # baseline is strong
        self.assertGreater(s_full["median_margin"], s_base["median_margin"])
        self.assertLess(abs(s_base["median_margin"]), 0.1)     # shared signal earns ~nothing

    def test_verdict_thresholds(self):
        self.assertEqual(verdict({"median_margin": -0.1}, 0.001), "FAIL")
        self.assertEqual(verdict({"median_margin": 0.0}, 0.001), "FAIL")
        self.assertEqual(verdict({"median_margin": 0.03}, 0.001), "WEAK")
        self.assertEqual(verdict({"median_margin": 0.13}, 0.001), "WEAK")
        self.assertEqual(verdict({"median_margin": 0.14}, 0.001), "PASS")
        self.assertEqual(verdict({"median_margin": 0.20}, 0.40), "WEAK")
        self.assertEqual(verdict({"median_margin": 0.20}, 0.001), "PASS")
        self.assertEqual(verdict({"median_margin": float("nan")}, 0.001), "FAIL")


if __name__ == "__main__":
    unittest.main(verbosity=2)
