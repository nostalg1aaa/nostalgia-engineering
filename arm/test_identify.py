import shutil
import tempfile
import unittest

import numpy as np
from identify import dataset, experiment, physics, signals, trial
from verify import run


class Identification(unittest.TestCase):
    def test_noiseless_inverse(self):
        mass = np.linspace(0.7, 2.0, 32)
        x = signals(mass, np.deg2rad(30.0), np.random.default_rng(1), noise=False)
        np.testing.assert_allclose(physics(x), mass, atol=1e-12)

    def test_zero_excitation(self):
        with self.assertRaises(ValueError):
            physics(np.zeros((1, 4)))

    def test_splits(self):
        _, train = dataset(101, 1024, 0.7, 1.5)
        _, test = dataset(202, 256, 0.7, 1.5)
        _, heavy = dataset(303, 256, 1.55, 2.0)
        self.assertFalse(np.intersect1d(train, test).size)
        self.assertGreater(heavy.min(), train.max())

    @unittest.skipUnless(shutil.which("gcc"), "C parity check needs GCC")
    def test_match_original_c_trajectories(self):
        with tempfile.TemporaryDirectory() as folder:
            traces = run(folder)
        for name, rows in traces.items():
            mass = np.array([1.0 if name[1] == "1" else 1.5])
            history, _ = trial(mass, np.deg2rad(30.0), float(name[0] == "B"), 900)
            expected = [
                [r[k] for k in ("angle_rad", "velocity_rad_s", "applied_torque_Nm")]
                for r in rows[100:]
            ]
            np.testing.assert_allclose(history[:, :, 0], expected, atol=1e-8, rtol=0)

    def test_frozen_metrics(self):
        scores = {(band, name): (err, angle) for band, name, err, angle in experiment()}
        for band, expected in [
            ("in-range", [0.007380, 0.051832]),
            ("heavier", [0.049385, 0.341062]),
        ]:
            np.testing.assert_allclose(scores[band, "MLP-mean"], expected, atol=2e-5)
        np.testing.assert_allclose(
            scores["heavier", "physics"], [0.016698, 0.117321], atol=2e-6
        )


if __name__ == "__main__":
    unittest.main()
