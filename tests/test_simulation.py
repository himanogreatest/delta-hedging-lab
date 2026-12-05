from dataclasses import replace
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from delta_hedging_lab.data import SNAPSHOT
from delta_hedging_lab.simulation import PathSpec, generate_paths


class SimulationTests(unittest.TestCase):
    def test_shapes_seed_positive_spot_and_stress(self):
        for model in ("bootstrap", "gbm", "merton", "heston"):
            with self.subTest(model=model):
                spec = PathSpec(model=model, count=300)
                paths = generate_paths(100, spec, SNAPSHOT)
                assert_array_equal(paths.spot, generate_paths(100, spec, SNAPSHOT).spot)
                self.assertEqual(paths.spot.shape, (300, 22))
                self.assertTrue(np.all(paths.spot > 0))
                assert_allclose(paths.spot[:, 0], 100)
                assert_allclose(paths.stressed(.2).spot[:, 11:], 1.2 * paths.spot[:, 11:])
                if model == "heston":
                    self.assertTrue(np.all(paths.variance >= 0))

    def test_zero_jump_intensity_matches_gbm(self):
        gbm = PathSpec(model="gbm", count=128)
        merton = replace(gbm, model="merton", jump_intensity=0)
        assert_array_equal(generate_paths(100, gbm).spot, generate_paths(100, merton).spot)

    def test_merton_drift_compensator_preserves_mean_in_large_sample(self):
        spec = PathSpec(model="merton", count=60000, steps=1, years=1, drift=.06,
                        dividend=.02, jump_intensity=5, jump_mean=-.12, jump_vol=.08)
        paths = generate_paths(100, spec)
        self.assertAlmostEqual(paths.spot[:, -1].mean(), 100*np.exp(.04), delta=.65)
