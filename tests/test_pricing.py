import unittest

import numpy as np
from numpy.testing import assert_allclose

from delta_hedging_lab.pricing import black_scholes, payoff


class PricingTests(unittest.TestCase):
    def test_expiry_spot_limit_and_delta(self):
        spots = np.array([0, 80., 100., 120.])
        for option in ("call", "put", "straddle"):
            with self.subTest(option=option):
                actual = black_scholes(spots, 100, 0, .04, .2, .015, option)
                assert_allclose(actual.value, payoff(spots, 100, option))
        call = black_scholes(spots, 100, .25, .04, .2, .015)
        put = black_scholes(spots, 100, .25, .04, .2, .015, "put")
        self.assertEqual(call.value[0], 0)
        self.assertAlmostEqual(put.value[0], 100 * np.exp(-.04 * .25))
        self.assertTrue(((0 <= call.delta) & (call.delta <= 1)).all())
        near_expiry = black_scholes(spots, 100, 1e-10, .04, .2)
        assert_allclose(near_expiry.value, payoff(spots, 100, "call"), atol=.0001)

    def test_put_call_parity_and_straddle(self):
        spots = np.array([45., 90., 100., 130.])
        args = (spots, 100, .4, .04, .31, .018)
        call = black_scholes(*args, "call")
        put = black_scholes(*args, "put")
        combo = black_scholes(*args, "straddle")
        assert_allclose(call.value - put.value, spots * np.exp(-.018 * .4) - 100 * np.exp(-.04 * .4))
        for greek in ("value", "delta", "gamma", "vega", "theta"):
            assert_allclose(getattr(combo, greek), getattr(call, greek) + getattr(put, greek))

    def test_greeks_against_finite_differences(self):
        h = 1e-4
        for kind in ("call", "put", "straddle"):
            def price(s=103., tau=.4, sigma=.31):
                return black_scholes(s, 100, tau, .04, sigma, .018, kind)
            exact = price()
            self.assertAlmostEqual((price(s=103+h).value - price(s=103-h).value) / (2*h), exact.delta, places=7)
            self.assertAlmostEqual((price(s=103+h).delta - price(s=103-h).delta) / (2*h), exact.gamma, places=7)
            self.assertAlmostEqual((price(sigma=.31+h).value - price(sigma=.31-h).value) / (2*h), exact.vega, places=5)
            self.assertAlmostEqual((price(tau=.4-h).value - price(tau=.4+h).value) / (2*h), exact.theta, places=6)
