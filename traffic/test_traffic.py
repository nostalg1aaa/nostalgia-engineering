import unittest
import numpy as np
from demo import solve
from routegraph import Graph
from traffic_fw import assign


class TestAssignment(unittest.TestCase):
    def test_known_solution(self):
        # With demand 2, solve t_A=t_B or marginal_A=marginal_B analytically.
        slope = 2 / 100000
        for mode, intercept in [("UE", 1), ("SO", 0.5)]:
            s = solve(mode)
            self.assertTrue(s["converged"])
            self.assertAlmostEqual(
                s["flow"][0], (intercept + 2 * slope) / (1 + slope), places=5
            )
            self.assertAlmostEqual(s["flow"].sum(), 2)
            self.assertLessEqual(s["log"][-1][2], 1e-6)

    def test_aon(self):
        s = solve("AON")
        np.testing.assert_equal(s["flow"], [2, 0])
        self.assertFalse(s["converged"])

    def test_unsorted_parallel(self):
        g = Graph(4, [1, 0, 0, 0], [2, 1, 2, 1])
        t, p = g.paths([2, 1, 6, 0.5], [(0, 2), (2, 0), (3, 3)])
        self.assertEqual(p, [(3, 0), None, ()])
        self.assertEqual(t[0], 2.5)
        self.assertEqual(g.paths([1, 1, 6, 3], [(0, 2)])[1][0], (1, 0))

    def test_missing(self):
        s = assign(Graph(3, [0], [1]), [(0, 1), (0, 2)], [4, 7], [2], [5])
        self.assertEqual(s["unserved"].sum(), 7)
        self.assertEqual(s["flow"][0], 4)
        self.assertFalse(s["converged"])

    def test_parallel_congestion(self):
        g = Graph(2, [0, 0], [1, 1])
        q = assign(g, [(0, 1)], [10], [1, 1], [5, 5], tol=1.0e-6)
        np.testing.assert_allclose(q["flow"], [5, 5], atol=1e-4)

    def test_closure(self):
        g = Graph(2, [0, 0], [1, 1])
        self.assertEqual(g.paths([np.inf, 2], [(0, 1)])[1], [(1,)])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            assign(Graph(2, [0], [1]), [(0, 1)], [1], [1], [0])


if __name__ == "__main__":
    unittest.main()
