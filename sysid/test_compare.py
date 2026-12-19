import unittest
from pathlib import Path
import numpy as np
from compare import load_scores, paired_effect


class PairedTest(unittest.TestCase):
    def test_identical(self):
        x = np.arange(1, 13).reshape(3, 4)
        effect, interval = paired_effect(x, x, 100)
        np.testing.assert_allclose([effect, *interval], 0)

    def test_constant_ratio(self):
        x = np.arange(1, 13).reshape(3, 4)
        effect, interval = paired_effect(x / 2, x, 100)
        np.testing.assert_allclose([effect, *interval], 0.5)

    def test_misaligned(self):
        with self.assertRaises(ValueError):
            paired_effect(np.ones((2, 4)), np.ones((3, 4)))

    def test_archived_summary(self):
        data = load_scores(Path(__file__).with_name("scores.csv"))
        effect, interval = paired_effect(data["GRU"], data["Transformer"])
        np.testing.assert_allclose(
            [effect, *interval], [0.20133039, 0.10520287, 0.29942308], atol=1e-7
        )


if __name__ == "__main__":
    unittest.main()
