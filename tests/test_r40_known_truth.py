"""Known-truth cases, oracles and deliberate defects (SYNTHETIC only; small instances of the frozen study)."""

import unittest

import numpy as np

from experiments.pmis_r40 import config as cfg
from experiments.pmis_r40 import estimator as est
from experiments.pmis_r40 import known_truth as kt
from experiments.pmis_r40 import mutations as mut
from experiments.pmis_r40 import oracle, swap
from experiments.pmis_r40 import synthetic as syn


class LinearCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = kt.linear_study(n_participants=4, n_folds=1)
        cls.cases = cls.res["cases"]

    def test_zero_cases_are_zero_for_trained_learners(self):
        for name, c in self.cases.items():
            if name.startswith("Z"):
                self.assertTrue(c["all_within_tolerance"], name)
                self.assertEqual(max(c["max_abs_error"].values()), 0.0, name)      # exact, not merely small
                self.assertTrue(c["all_pairs_distinct_identity"] and c["all_pairs_identical_under_phi"], name)

    def test_positive_cases_recover_the_independent_oracle(self):
        for name, c in self.cases.items():
            if name.startswith("P"):
                self.assertTrue(c["all_within_tolerance"], (name, c["max_abs_error"]))
                self.assertTrue(c["all_pairs_distinct_identity"], name)
        self.assertGreater(self.cases["P1_ridge_phi_ordinary"]["summary"]["d_prob"]["mean"], 0.5)

    def test_response_is_graded_in_the_memory_strength(self):
        g = sorted(cfg.SYN_GAMMAS)
        d = [self.cases[f"P2_memory_gamma_{x:g}_ordinary"]["summary"]["d_prob"]["mean"] for x in g]
        self.assertTrue(d[0] < d[1] < d[2])
        for x in g:  # pure memory on twins: the logit contrast is exactly gamma
            s = self.cases[f"P3_memory_gamma_{x:g}_twins"]["summary"]["d_logit"]
            self.assertAlmostEqual(s["mean"], x, places=10)
            self.assertAlmostEqual(s["truth_mean"], x, places=10)

    def test_aggregation_matches_the_explicit_loop_oracle(self):
        for name, c in self.cases.items():
            for k in ("d_prob", "d_cal", "ba"):
                self.assertLess(c["summary"][k]["aggregation_oracle_max_abs_difference"], 1e-9, (name, k))

    def test_repeated_fit_is_bit_identical(self):
        self.assertTrue(self.res["repeated_fit_bit_identical"])

    def test_every_deliberate_defect_is_detected(self):
        self.assertTrue(self.res["all_mutations_detected"])
        m = self.res["mutations"]
        for name in ("arm_sign_flip", "swapped_class_sign", "one_arm_only", "unit_error_fraction_not_points",
                     "one_direction_only", "temperature_fitted_on_scored_trials", "additive_bias_5pp"):
            self.assertTrue(m[name]["detected_by_positive_cases"], name)
        # zero cases alone are blind to most defects: both kinds of known truth are needed
        self.assertFalse(m["one_arm_only"]["detected_by_zero_cases"])
        self.assertFalse(m["unit_error_fraction_not_points"]["detected_by_zero_cases"])
        self.assertTrue(m["additive_bias_5pp"]["detected_by_zero_cases"])

    def test_correct_estimator_passes_where_mutants_fail(self):
        cases = kt.linear_items(n_participants=2, n_folds=1, placebo=False)
        c = cases["P1_ridge_phi_ordinary"]
        self.assertTrue(kt.score(c["items"], False)["all_within_tolerance"])
        self.assertFalse(kt.score(c["items"], False, mut.one_arm_only)["all_within_tolerance"])


class PlaceboIsNotABiasControl(unittest.TestCase):
    def test_sign_randomised_placebo_has_zero_mean_under_a_biased_estimator(self):
        rng = np.random.default_rng(11)
        signs = rng.choice([-1, 1], 4000)
        recs = [{"mAA": 0.3 + 0.2 * rng.standard_normal(), "mAB": 0.3 + 0.2 * rng.standard_normal(),
                 "mBA": 0.1 + 0.2 * rng.standard_normal(), "mBB": 0.1 + 0.2 * rng.standard_normal()} for _ in signs]
        # a biased estimator that adds +5 points to every contrast: far from the truth, yet its placebo mean is ~0
        def biased(r):
            e = est.endpoints_of(r)
            return dict(e, d_prob=e["d_prob"] + 5.0, d_cal=float("nan"))
        plc = np.array([mut.placebo_under(biased, int(s), r)["d_prob"] for s, r in zip(signs, recs)])
        raw = np.array([biased(r)["d_prob"] for r in recs])
        self.assertGreater(raw.mean(), 4.5)                          # the bias is there
        self.assertLess(abs(plc.mean()), 4 * plc.std() / np.sqrt(plc.size))  # the signed placebo does not see it
        self.assertLess(abs(plc.mean()), 0.5)


class Memory(unittest.TestCase):
    def test_memory_uses_training_rows_only_and_handles_ties(self):
        X = np.array([[1.0, 2.0], [1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [5.0, 6.0], [5.0, 6.0]])
        y = np.array([0, 1, 1, 0, 0, 1])
        m = syn.ExactMatchMemory().fit(X, y)
        np.testing.assert_array_equal(m.mu(np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [9.0, 9.0]])), [0.0, 1.0, -1.0, 0.0])
        self.assertEqual(m.mu(np.array([[3.0, 4.0 + 1e-12]]))[0], 0.0)  # exact identity, not similarity

    def test_keyed_on_the_feature_map_twins_collide_by_design(self):
        f = syn.FeatureMap(1)
        m = syn.ExactMatchMemory(f).fit(np.array([[1.0, 7.0]]), np.array([1]))
        self.assertEqual(m.mu(np.array([[1.0, -3.0]]))[0], 1.0)
        self.assertEqual(syn.ExactMatchMemory().fit(np.array([[1.0, 7.0]]), np.array([1])).mu(np.array([[1.0, -3.0]]))[0], 0.0)

    def test_plumbing_fault_added_copy_dropped_reads_zero_on_a_positive_case(self):
        fold = syn.make_fold(1, 1, 0, 60, 20, 2, cfg.SYN_P_KEEP, cfg.SYN_P_NUISANCE, cfg.SYN_SIGNAL)
        pr = next(p for p in fold["pairs"] if p["kind"] == "ordinary")
        fm = syn.FeatureMap(cfg.SYN_P_KEEP)
        good = est.endpoints_of(swap.run_pair(lambda: syn.RidgeLogit(1.0, 2.0, fm), fold["XS"], fold["yS"], pr["a"], pr["b"],
                                              pr["label"], fold["XW"], fold["yW"]))
        bad = est.endpoints_of(swap.run_pair(lambda: syn.LastRowDropped(syn.RidgeLogit(1.0, 2.0, fm)), fold["XS"], fold["yS"],
                                             pr["a"], pr["b"], pr["label"], fold["XW"], fold["yW"]))
        self.assertGreater(abs(good["d_prob"]), 1e-3)
        self.assertEqual(bad["d_prob"], 0.0)


class Oracle(unittest.TestCase):
    def test_rank_one_update_equals_a_direct_solve(self):
        rng = np.random.default_rng(2)
        D, t, z = rng.standard_normal((40, 5)), rng.choice([-1.0, 1.0], 40), rng.standard_normal(5)
        w0, Ginv = oracle.ridge_base(D, t, 0.7)
        w = oracle.ridge_added_row(w0, Ginv, z, 1.0)
        D2, t2 = np.vstack([D, z]), np.append(t, 1.0)
        np.testing.assert_allclose(w, np.linalg.solve(D2.T @ D2 + 0.7 * np.eye(5), D2.T @ t2), rtol=1e-11, atol=1e-12)

    def test_oracle_module_does_not_import_the_estimator(self):
        from pathlib import Path
        src = Path(oracle.__file__).read_text()
        for name in ("estimator", "calibration", "aggregate", "synthetic", "config"):
            self.assertNotIn(f"import {name}", src)
            self.assertNotIn(f"from .{name}", src)
            self.assertNotIn(f"from . import {name}", src)


class SwapDesign(unittest.TestCase):
    def test_matching_and_leakage_assertions(self):
        S, W, T = [1, 2, 3, 4], [5, 6], [7, 8, 9]
        swap.assert_swap_design(7, 8, 1, 1, S, W, T)
        for bad in (dict(a=7, b=7), dict(y_b=2), dict(ids_S=S + [7]), dict(ids_W=W + [8]), dict(ids_S=S + [5]),
                    dict(ids_S=S + [1]), dict(a=10)):
            kw = dict(a=7, b=8, y_a=1, y_b=1, ids_S=S, ids_W=W, ids_T=T)
            kw.update(bad)
            with self.assertRaises(AssertionError):
                swap.assert_swap_design(**kw)
        swap.assert_placebo_design(1, 2, 1, 1, 1, S)
        for args in ((1, 1, 1, 1, 1, S), (1, 7, 1, 1, 1, S), (1, 2, 1, 2, 1, S), (1, 2, 2, 2, 1, S)):
            with self.assertRaises(AssertionError):
                swap.assert_placebo_design(*args)

    def test_identity_audit_catches_a_leaked_copy(self):
        rng = np.random.default_rng(0)
        XS, XW, a, b = rng.standard_normal((5, 3)), rng.standard_normal((3, 3)), rng.standard_normal(3), rng.standard_normal(3)
        self.assertTrue(swap.identity_audit(XS, XW, a, b)["clean"])
        self.assertTrue(swap.identity_audit(np.vstack([XS, a]), XW, a, b)["a_in_S"])
        self.assertTrue(swap.identity_audit(XS, np.vstack([XW, b]), a, b)["b_in_W"])
        self.assertTrue(swap.identity_audit(XS, XW, a, a.copy())["a_equals_b"])
        with self.assertRaises(AssertionError):
            swap.run_pair(lambda: syn.RidgeLogit(1.0, 1.0), np.vstack([XS, a]), np.zeros(6), a, b, 1, XW, np.ones(3))

    def test_arms_differ_only_in_the_last_row(self):
        XS, yS = np.arange(12.0).reshape(4, 3), np.array([0, 1, 0, 1])
        XA, yA = swap.build_arm(XS, yS, np.ones(3), 1)
        XB, yB = swap.build_arm(XS, yS, np.zeros(3), 1)
        np.testing.assert_array_equal(XA[:-1], XB[:-1])
        np.testing.assert_array_equal(yA, yB)
        self.assertEqual(XA.shape, (5, 3))


class TslrCodePath(unittest.TestCase):
    def test_polarity_twins_are_exactly_zero_and_implementations_agree(self):
        r = kt.tslr_study(n_participants=2, pairs_per_class=1)
        z, p = r["Z4_tslr_polarity_twins"], r["P4_tslr_ordinary_pairs"]
        self.assertTrue(z["all_within_tolerance"] and z["all_pairs_distinct_identity"] and z["all_pairs_identical_under_phi"])
        self.assertEqual(max(z["max_abs_error"].values()), 0.0)
        self.assertTrue(p["within_tolerance"], p["max_abs_difference_between_implementations_pp"])
        self.assertGreater(abs(p["summary"]["d_prob"]["mean"]), 0.1)


if __name__ == "__main__":
    unittest.main()
