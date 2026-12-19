import unittest
import numpy as np

from benchmark import DESIGN, PLANE, REFERENCE, estimate, label
from forward import fit_shape
from synthetic import SCENARIOS, simulate


class TestInverse(unittest.TestCase):
    def test_recover_shape_and_tilt_with_missing_points(self):
        weights = np.array([.7, .1, .2, .4])
        tilt = np.array([.2, -.05, .09])
        y = DESIGN @ weights
        y[REFERENCE] = 0
        y += PLANE @ tilt
        y[:50] = np.nan
        w, offset, _ = fit_shape(DESIGN, PLANE, y, REFERENCE)
        np.testing.assert_allclose(w, weights, atol=1e-9)
        np.testing.assert_allclose(offset, tilt, atol=1e-9)

    def test_missing_reference(self):
        with self.assertRaises(ValueError):
            fit_shape(DESIGN, PLANE, np.ones(len(PLANE)), np.zeros_like(REFERENCE))

    def test_unreadable_references(self):
        z = np.ones(len(PLANE))
        z[REFERENCE] = np.nan
        with self.assertRaises(ValueError):
            fit_shape(DESIGN, PLANE, z, REFERENCE)

    def test_thresholds(self):
        self.assertEqual([label(q) for q in [.39, .4, .6, .61]],
                         ["down", "balanced", "balanced", "up"])

    def test_missing_noisy(self):
        case = simulate("test", SCENARIOS.index("missing_noisy"), 0)
        pred, coef = estimate(case["raw"], case["anchors"], "direction")
        self.assertTrue(np.isnan(case["raw"]).any())
        self.assertTrue(np.isfinite(pred).all())
        self.assertTrue((coef >= 0).all())

    def test_history_is_ambiguous(self):
        surface = DESIGN @ np.array([.53, .25, .46, .23])
        def wear(years, daily):
            return surface * years * daily * 365.25 / 1e6
        np.testing.assert_allclose(wear(240, 25), wear(60, 100))


if __name__ == "__main__":
    unittest.main()
