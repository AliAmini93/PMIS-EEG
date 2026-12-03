"""R40 estimator, calibration and inference on hand-made numbers (no data)."""

import math
import unittest

import numpy as np
from scipy import optimize

from experiments.pmis_r40 import aggregate as agg
from experiments.pmis_r40 import calibration as cal
from experiments.pmis_r40 import config as cfg
from experiments.pmis_r40 import estimator as est
from experiments.pmis_r40 import oracle


def sig(x):
    return 1.0 / (1.0 + math.exp(-x))


class UnitsAndSigns(unittest.TestCase):
    def test_hand_example_in_probability_points(self):
        e = est.pair_endpoints(mAA=1.0, mAB=0.0, mBA=-0.5, mBB=0.5)
        self.assertAlmostEqual(e["d_prob"], 100 * 0.5 * ((sig(1.0) - 0.5) + (sig(0.5) - sig(-0.5))), places=12)
        self.assertAlmostEqual(e["d_logit"], 0.5 * ((1.0 - 0.0) + (0.5 + 0.5)), places=15)
        # decisions: AA correct, AB tie -> incorrect, BB correct, BA incorrect
        self.assertEqual(e["ba"], 100.0)
        self.assertEqual((e["gain"], e["loss"], e["disagree"]), (100.0, 0.0, 100.0))
        self.assertEqual((e["own_acc"], e["partner_acc"]), (100.0, 0.0))

    def test_sign_is_own_minus_partner(self):
        e = est.pair_endpoints(0.0, 2.0, 2.0, 0.0)  # the partner copy helps more: negative contrast
        self.assertLess(e["d_prob"], 0)
        self.assertEqual(e["ba"], -100.0)
        self.assertEqual((e["gain"], e["loss"]), (0.0, 100.0))

    def test_tie_counts_as_incorrect_in_both_arms(self):
        e = est.pair_endpoints(0.0, 0.0, 0.0, 0.0)
        self.assertEqual((e["ba"], e["disagree"], e["own_acc"]), (0.0, 0.0, 0.0))

    def test_signed_ba_can_cancel_while_disagreement_does_not(self):
        e = est.pair_endpoints(mAA=1.0, mAB=-1.0, mBA=1.0, mBB=-1.0)  # a gains, b loses
        self.assertEqual(e["ba"], 0.0)
        self.assertEqual((e["gain"], e["loss"], e["disagree"]), (50.0, 50.0, 100.0))
        self.assertEqual(e["ba"], e["gain"] - e["loss"])

    def test_probability_margin_round_trip_and_saturation(self):
        for p in (0.01, 0.3, 0.5, 0.97):
            self.assertAlmostEqual(est.prob_points(est.margin_from_probability(p)), 100 * p, places=10)
        self.assertEqual(est.margin_from_probability(1.0), math.inf)
        e = est.pair_endpoints(math.inf, 1.0, 0.2, 0.3)
        self.assertTrue(math.isnan(e["d_logit"]) and not e["margins_finite"])
        self.assertEqual(e["ba"], 0.0)  # decisions and probability points stay defined
        self.assertAlmostEqual(e["d_prob"], 100 * 0.5 * ((1.0 - sig(1.0)) + (sig(0.3) - sig(0.2))), places=10)
        with self.assertRaises(ValueError):
            est.pair_endpoints(float("nan"), 0, 0, 0)

    def test_archived_probabilities_are_used_verbatim(self):
        p = {"AA": 71.0, "AB": 60.0, "BA": 55.0, "BB": 58.0}
        m = {k: est.margin_from_probability(v / 100) for k, v in p.items()}
        e = est.pair_endpoints(m["AA"], m["AB"], m["BA"], m["BB"], p_points=p)
        self.assertEqual(e["d_prob"], 0.5 * ((71.0 - 60.0) + (58.0 - 55.0)))

    def test_placebo_sign_and_absolute_floor(self):
        a = est.placebo_endpoints(+1, 1.0, 0.2, -0.4, 0.3)
        b = est.placebo_endpoints(-1, 1.0, 0.2, -0.4, 0.3)
        for k in ("d_prob", "d_logit", "ba"):
            self.assertEqual(a[k], -b[k])
        self.assertEqual(a["abs_prob"], b["abs_prob"])
        self.assertEqual(a["disagree"], b["disagree"])
        self.assertEqual((a["gain"], a["loss"]), (b["loss"], b["gain"]))
        with self.assertRaises(ValueError):
            est.placebo_endpoints(0, 1, 1, 1, 1)


class Calibration(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.s = np.where(rng.random(60) < 0.5, 1.0, -1.0)
        self.z = 2.5 * (0.8 * self.s + rng.standard_normal(60))

    def test_beta_matches_an_independent_optimiser(self):
        b, st = cal.fit_beta(self.s * self.z)
        self.assertEqual(st, cal.INTERIOR)
        r = optimize.minimize_scalar(lambda x: np.sum(np.logaddexp(0, -x * self.s * self.z)), bounds=(1e-3, 1e3),
                                     method="bounded", options={"xatol": 1e-12})
        self.assertAlmostEqual(b, r.x, places=5)
        self.assertAlmostEqual(b, oracle._beta(self.s * self.z, cfg.BETA_BOUNDS), places=11)
        self.assertLess(abs(cal.nll_grad(b, self.s * self.z)), 1e-9)

    def test_bounds_and_degenerate_cases(self):
        self.assertEqual(cal.fit_beta(np.abs(self.z) + 0.1), (cfg.BETA_BOUNDS[1], cal.UPPER))   # separable: not identified
        self.assertEqual(cal.fit_beta(-np.abs(self.z) - 0.1), (cfg.BETA_BOUNDS[0], cal.LOWER))  # anti-informative
        self.assertEqual(cal.fit_beta(np.zeros(5)), (1.0, cal.FLAT))
        with self.assertRaises(ValueError):
            cal.fit_beta(np.array([np.inf, 1.0]))

    def test_scale_has_no_epsilon(self):
        self.assertTrue(math.isnan(cal.scale_sd(np.full(10, 0.3))))
        self.assertTrue(math.isnan(cal.scale_sd(np.array([1.0]))))
        self.assertAlmostEqual(cal.scale_sd(self.z), float(np.std(self.z, ddof=1)), places=15)
        e = est.pair_endpoints(1.0, 0.5, 0.2, 0.4, np.full(60, 0.3), self.z, self.s)
        self.assertTrue(math.isnan(e["d_std"]) and not e["std_defined"])

    def test_calibration_uses_validation_only(self):
        vA, vB = self.z, 0.9 * self.z + 0.1
        e1 = est.pair_endpoints(1.0, 0.5, 0.2, 0.4, vA, vB, self.s)
        e2 = est.pair_endpoints(3.0, -2.5, 1.2, 0.1, vA, vB, self.s)       # other scored margins: same temperatures
        self.assertEqual((e1["beta_A"], e1["beta_B"], e1["scale_A"]), (e2["beta_A"], e2["beta_B"], e2["scale_A"]))
        e3 = est.pair_endpoints(1.0, 0.5, 0.2, 0.4, 2.0 * vA, vB, self.s)  # other validation logits: raw d unchanged
        self.assertEqual(e1["d_prob"], e3["d_prob"])
        self.assertNotEqual(e1["d_cal"], e3["d_cal"])
        with self.assertRaises(ValueError):
            est.pair_endpoints(1.0, 0.5, 0.2, 0.4, vA[:10], vB, self.s)

    def test_narrow_bounds_are_the_clipped_optimum(self):
        e = est.pair_endpoints(0.01, 0.005, 0.002, 0.004, 0.01 * self.z, 0.01 * self.z, self.s)
        self.assertGreater(e["beta_A"], cfg.BETA_BOUNDS_NARROW[1])
        self.assertTrue(e["cal_identified"] and not e["cal_identified_narrow"])
        q = lambda m: est.prob_points(cfg.BETA_BOUNDS_NARROW[1] * m)  # noqa: E731
        self.assertAlmostEqual(e["d_cal_narrow"], 0.5 * ((q(0.01) - q(0.005)) + (q(0.004) - q(0.002))), places=12)


class Rescaling(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        s = np.where(np.arange(60) % 2 == 0, 1.0, -1.0)
        self.rec = {"mAA": 0.9, "mAB": -0.2, "mBA": 0.4, "mBB": 1.3, "s_val": s,
                    "valA": 1.5 * (0.7 * s + rng.standard_normal(60)), "valB": 1.4 * (0.7 * s + rng.standard_normal(60))}
        self.e = est.endpoints_of(self.rec)

    def test_common_positive_rescaling(self):
        for c in cfg.RESCALE_FACTORS:
            e = est.endpoints_of(est.rescaled(self.rec, c, c))
            for k in ("ba", "gain", "loss", "disagree", "own_acc", "partner_acc"):
                self.assertEqual(e[k], self.e[k])                          # decisions: exactly invariant
            self.assertAlmostEqual(e["d_std"], self.e["d_std"], delta=cfg.TOL_RESCALE_STD * abs(self.e["d_std"]))
            self.assertAlmostEqual(e["d_cal"], self.e["d_cal"], delta=cfg.TOL_RESCALE_CAL_PP)
            self.assertAlmostEqual(e["beta_A"] * c, self.e["beta_A"], delta=1e-9 * self.e["beta_A"])
            if c != 1.0:
                self.assertGreater(abs(e["d_prob"] - self.e["d_prob"]), 1.0)    # raw probability scale: not invariant
                self.assertGreater(abs(e["d_logit"] - self.e["d_logit"]), 0.1)  # raw logit scale: not invariant

    def test_calibrated_scale_is_not_invariant_once_a_bound_binds(self):
        e = est.endpoints_of(est.rescaled(self.rec, 1e-5, 1e-5))
        self.assertFalse(e["cal_identified"])
        self.assertGreater(abs(e["d_cal"] - self.e["d_cal"]), 1.0)
        self.assertAlmostEqual(e["d_std"], self.e["d_std"], delta=1e-9)          # the standardised scale has no bound

    def test_arm_asymmetric_rescaling(self):
        cA, cB = cfg.RESCALE_ASYMMETRIC
        e = est.endpoints_of(est.rescaled(self.rec, cA, cB))
        self.assertEqual(e["ba"], self.e["ba"])
        self.assertAlmostEqual(e["d_std"], self.e["d_std"], delta=1e-9)          # arm-specific conventions: invariant
        self.assertAlmostEqual(e["d_cal"], self.e["d_cal"], delta=cfg.TOL_RESCALE_CAL_PP)
        self.assertGreater(abs(e["d_std_shared"] - self.e["d_std_shared"]), 1e-3)   # shared conventions: not invariant
        self.assertGreater(abs(e["d_cal_common"] - self.e["d_cal_common"]), 1e-3)
        with self.assertRaises(ValueError):
            est.rescaled(self.rec, -1.0, 1.0)


class Inference(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.part = np.repeat(np.arange(1, 13), 10)
        self.lab = np.tile(np.r_[np.ones(4, int), 2 * np.ones(6, int)], 12)  # unequal class counts
        self.val = rng.standard_normal(120) + 0.5 * (self.lab == 2)

    def test_class_balanced_aggregation_matches_the_explicit_oracle(self):
        s = agg.summarise(self.part, self.lab, self.val)
        o = oracle.participant_summary(self.part.tolist(), self.lab.tolist(), self.val.tolist())
        self.assertAlmostEqual(s["mean"], o["mean"], places=13)
        self.assertAlmostEqual(s["ci95"][0], o["ci95"][0], places=12)
        self.assertAlmostEqual(s["sd_between_participants"], o["sd_between_participants"], places=13)
        self.assertNotAlmostEqual(s["mean"], float(self.val.mean()), places=3)  # not the pooled pair mean

    def test_undefined_pairs_are_excluded_and_counted(self):
        v = self.val.copy()
        v[:3] = np.nan                       # three pairs of participant 1
        v[self.part == 2] = np.nan           # participant 2 entirely undefined
        v[(self.part == 3) & (self.lab == 1)] = np.inf   # participant 3 loses one class -> no class-balanced value
        s = agg.summarise(self.part, self.lab, v)
        self.assertEqual((s["n_pairs_undefined_excluded"], s["n_participants"], s["n_participants_total"]), (17, 10, 12))
        self.assertEqual(agg.summarise(self.part, self.lab, np.full(120, np.nan))["n_participants"], 0)

    def test_margin_tests_three_way(self):
        a = 0.05 / 3
        tight, wide = np.linspace(-0.05, 0.05, 36), np.linspace(-3, 3, 36)
        self.assertEqual(agg.equivalence_test(tight, -0.25, 0.25, a)["status"], agg.PASS)
        self.assertEqual(agg.equivalence_test(wide, -0.25, 0.25, a)["status"], agg.INCONCLUSIVE)
        self.assertEqual(agg.equivalence_test(tight + 5, -0.25, 0.25, a)["status"], agg.FAIL)
        self.assertEqual(agg.upper_margin_test(tight + 1, 2.0, a)["status"], agg.PASS)
        self.assertEqual(agg.upper_margin_test(tight + 9, 2.0, a)["status"], agg.FAIL)
        self.assertEqual(agg.upper_margin_test(wide + 2, 2.0, a)["status"], agg.INCONCLUSIVE)
        self.assertEqual(agg.noninferiority_test(tight - 1, 3.0, a)["status"], agg.PASS)
        self.assertEqual(agg.noninferiority_test(tight - 6, 3.0, a)["status"], agg.FAIL)
        self.assertEqual(agg.noninferiority_test(np.array([1.0]), 3.0, a)["status"], agg.NOT_EVALUABLE)
        # a wide interval around zero is NOT equivalence, and a mean inside the margin is not enough
        self.assertEqual(agg.equivalence_test(np.linspace(-1, 1, 6), -0.25, 0.25, a)["status"], agg.INCONCLUSIVE)

    def test_gate_is_an_intersection_union(self):
        P, F, I, N = ({"status": s} for s in (agg.PASS, agg.FAIL, agg.INCONCLUSIVE, agg.NOT_EVALUABLE))
        self.assertEqual(agg.gate({"a": P, "b": P}), "ESTABLISHED")
        self.assertEqual(agg.gate({"a": P, "b": I}), "INCONCLUSIVE")
        self.assertEqual(agg.gate({"a": P, "b": F, "c": N}), "REJECTED")
        self.assertEqual(agg.gate({"a": P, "b": N}), "NOT_EVALUABLE")

    def test_one_sided_bounds(self):
        v = np.linspace(-1, 1, 36)
        s = agg.summary_from_values(v, cfg.ALPHA_ONE_SIDED)
        self.assertLess(s["ci95"][1], s["upper_one_sided"])  # alpha' = 0.05/3 one-sided is wider than a 95 % interval
        self.assertAlmostEqual(s["upper_one_sided"] - s["mean"], s["mean"] - s["lower_one_sided"], places=14)


if __name__ == "__main__":
    unittest.main()
