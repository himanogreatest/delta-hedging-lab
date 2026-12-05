from dataclasses import replace
import unittest

import numpy as np
from numpy.testing import assert_allclose

from delta_hedging_lab.hedging import HedgeSpec, POLICIES, _trade, run_hedge, ww_half_band
from delta_hedging_lab.simulation import PathSpec, Paths, generate_paths


class HedgingTests(unittest.TestCase):
    def test_whalley_wilmott_band_and_edge_execution(self):
        s = np.array([100., 100., 100.])
        gamma = np.array([2., 2., 2.])
        width = ww_half_band(s, gamma, .0005, .001)
        assert_allclose(width, np.cbrt(300))
        assert_allclose(ww_half_band(s, gamma, .004, .001), 2 * width)
        assert_allclose(ww_half_band(s, gamma, 0, .001), 0)
        target = np.full(3, 50.)
        shares = target + np.array([-20., 1., 20.])
        trade = _trade(shares, target, s, gamma, 0., 1, HedgeSpec(100, policy="ww"))
        assert_allclose(shares + trade, target + [-width[0], 1, width[2]])

    def test_pathwise_reconciliation_including_dividends_jumps_and_vega(self):
        paths = generate_paths(100, PathSpec(model="heston", count=256, steps=21, dividend=.02)).stressed(.20)
        settings = HedgeSpec(100, option="straddle", dividend=.02, stochastic_marks=True)
        for strategy in POLICIES:
            with self.subTest(strategy=strategy):
                result = run_hedge(paths, replace(settings, policy=strategy))
                assert_allclose(sum(result.attribution.values()), result.pnl, atol=1e-9)
                assert_allclose(result.attribution["fees"], -result.fees)
                self.assertGreater(np.max(np.abs(result.attribution["vega"])), 0)
                if strategy == "none":
                    assert_allclose(result.fees, 0)
                    assert_allclose(result.attribution["dividends"], 0)

    def test_frictionless_hedge_converges_on_coupled_gbm_paths(self):
        fine = generate_paths(100, PathSpec(model="gbm", years=.25, steps=128, count=4500, drift=.03, vol=.25))
        spec = HedgeSpec(100, iv=.25, rate=.03, borrow_spread=0, fee_bps=0)
        errors = []
        for stride in (16, 4, 1):
            result = run_hedge(Paths(fine.spot[:, ::stride], fine.dt * stride), spec)
            errors.append(np.sqrt(np.mean(result.pnl**2)))
        self.assertGreater(errors[0], errors[1])
        self.assertGreater(errors[1], errors[2])
        self.assertLess(errors[-1], errors[0] * .36)

    def test_atm_flat_path_without_costs(self):
        paths = Paths(np.full((3, 5), 100.), .25 / 4)
        result = run_hedge(paths, HedgeSpec(100, iv=.3, rate=0, borrow_spread=0, fee_bps=0))
        assert_allclose(result.pnl, result.attribution["vol_mismatch"] + result.attribution["taylor_residual"])

    def test_stock_borrow_is_charged_only_on_short_share_inventory(self):
        spots = Paths(np.full((4, 2), 100.), .25)
        free = HedgeSpec(100, option="put", iv=.25, rate=0, borrow_spread=0, fee_bps=0)
        baseline = run_hedge(spots, free)
        short_shares = run_hedge(spots, replace(free, stock_borrow_bps=200))
        cost = -short_shares.attribution["stock_borrow"]
        self.assertTrue(np.all(cost > 0))
        assert_allclose(short_shares.pnl, baseline.pnl - cost)
        assert_allclose(sum(short_shares.attribution.values()), short_shares.pnl, atol=1e-10)
        for settings in (replace(free, option="call"), replace(free, policy="none")):
            result = run_hedge(spots, replace(settings, stock_borrow_bps=200))
            assert_allclose(result.attribution["stock_borrow"], 0)

    def test_whole_share_targets_stay_integer_including_ww_empty_band(self):
        positions = np.array([4., 7., -3.])
        target = np.array([5.4, 5.6, -2.6])
        spots = np.full(3, 100.)
        gamma = np.ones(3)
        for policy in ("daily", "weekly", "threshold", "ww"):
            settings = HedgeSpec(100, policy=policy, fee_bps=0, round_shares=True)
            after = positions + _trade(positions, target, spots, gamma, 0., 0, settings)
            assert_allclose(after, [5, 6, -3])
        cost = HedgeSpec(100, policy="ww", round_shares=True)
        lower = np.ceil(target - ww_half_band(spots, gamma, .0005, .001))
        after = positions - 20 + _trade(positions - 20, target, spots, gamma, 0., 0, cost)
        assert_allclose(after, lower)
