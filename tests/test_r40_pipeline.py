"""R40 plan, TS+LR runner, cell records, gate and aggregate privacy on SYNTHETIC Lee2019-shaped data (no project data)."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import r40_fixtures as fx  # noqa: E402
from models.tslr import arm_multiset
from experiments.pmis_r6 import c3
from experiments.pmis_r40 import aggregate as agg
from experiments.pmis_r40 import cells
from experiments.pmis_r40 import config as cfg
from experiments.pmis_r40 import plan as plan_mod
from experiments.pmis_r40 import report, runners
from experiments.pmis_r40 import tslr as tslr_mod


class Split(unittest.TestCase):
    def test_split_is_deterministic_metadata_only_and_18_36(self):
        a, b = plan_mod.split(range(1, 55)), plan_mod.split(list(range(54, 0, -1)))
        self.assertEqual(a, b)
        self.assertEqual((len(a["dev"]), len(a["confirm"])), (18, 36))
        self.assertFalse(set(a["dev"]) & set(a["confirm"]))
        self.assertEqual(sorted(a["dev"] + a["confirm"]), list(range(1, 55)))
        self.assertRegex(a["commitment"], r"^[0-9a-f]{64}$")
        with self.assertRaises(RuntimeError):
            plan_mod.split(range(1, 54))
        self.assertEqual(plan_mod.phase_participants("dev", range(1, 55)), a["dev"])
        self.assertEqual(plan_mod.phase_participants("confirm", range(1, 55)), a["confirm"])
        self.assertEqual(plan_mod.phase_participants("all", range(1, 55)), list(range(1, 55)))

    def test_split_depends_on_the_frozen_seed(self):
        a = plan_mod.split(range(1, 55))
        old = cfg.SPLIT_SEED
        try:
            cfg.SPLIT_SEED = old + 1
            self.assertNotEqual(plan_mod.split(range(1, 55))["dev"], a["dev"])
        finally:
            cfg.SPLIT_SEED = old


class PlanAndLadder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta, cls.labels, cls.plan = fx.fake_plan(1)

    def test_matched_base_and_arm_structure(self):
        for g in self.plan["groups"]:
            self.assertEqual((len(g["train"]), len(g["val"]), len(g["T"]), len(g["pairs"]), len(g["arms"])), (240, 60, 100, 5, 21))
            self.assertTrue(runners.leakage_audit(g)["index_level_clean"])
            self.assertEqual(sorted(np.bincount(self.labels[g["val"]])[1:].tolist()), [30, 30])
            for p in g["pairs"]:
                self.assertEqual(self.labels[p["a"]], self.labels[p["b"]])
                self.assertEqual((self.meta["run"][p["a"]], self.meta["session"][p["a"]]),
                                 (self.meta["run"][p["b"]], self.meta["session"][p["b"]]))

    def test_leakage_audit_fails_closed(self):
        g = dict(self.plan["groups"][0])
        bad = dict(g, train=g["train"] + [g["T"][0]])
        self.assertFalse(runners.leakage_audit(bad)["index_level_clean"])
        bad = dict(g, val=g["val"][:-1] + [g["train"][0]])
        self.assertFalse(runners.leakage_audit(bad)["index_level_clean"])
        arms = [dict(a) for a in g["arms"]]
        arms[2]["extra"] = g["T"][5]                     # a "placebo" arm that secretly carries a scored trial
        self.assertFalse(runners.leakage_audit(dict(g, arms=arms))["index_level_clean"])
        x = np.arange(400, dtype=float)[:, None] * np.ones((1, 3))
        self.assertTrue(runners.leakage_audit(g, lambda t: x[t])["content_level_clean"])
        x[g["train"][0]] = x[g["T"][0]]                  # same content under a different index
        self.assertFalse(runners.leakage_audit(g, lambda t: x[t])["content_level_clean"])

    def test_n_ladder_is_nested_balanced_and_deterministic(self):
        for g in self.plan["groups"]:
            s = plan_mod.n_ladder_subsets(g, self.labels)
            self.assertEqual({k: v.size for k, v in s.items()}, {60: 60, 120: 120, 240: 240})
            self.assertTrue(set(s[60]) <= set(s[120]) <= set(s[240]) == set(g["train"]))
            for n in (60, 120):
                self.assertEqual(np.bincount(self.labels[s[n]])[1:].tolist(), [n // 2, n // 2])
            np.testing.assert_array_equal(s[60], plan_mod.n_ladder_subsets(g, self.labels)[60])


class TslrRunner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta, cls.labels, cls.plan = fx.fake_plan(2)
        cls.covs = fx.fake_covs(cls.labels)
        cls.groups = cls.plan["groups"][:2] + cls.plan["groups"][4:6]
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name) / "tslr"
        cls.info = runners.run_tslr(cls.groups, cls.covs, cls.labels, cls.dir, cls.plan["commitment"], workers=2, log=lambda m: None)
        cls.recs, cls.diag = runners.load_tslr_cells(cls.groups, cls.labels, cls.dir)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_outputs_and_determinism(self):
        self.assertEqual(self.info["groups_fitted"], 4)
        self.assertEqual(self.diag["aa_max_abs_logit"], 0.0)        # A/A repeat: bit-identical
        for c, d in self.diag["cells"].items():
            self.assertEqual((d["fits_not_converged"], d["solver"]), (0, "CONVERGED"), c)
            self.assertLess(d["max_gradient_sup_norm_final"], cfg.TSLR_GRAD_TOL, c)
            self.assertLessEqual(d["max_gradient_sup_norm_final"], d["max_gradient_sup_norm_frozen_solver"], c)
            self.assertEqual(d["one_step_base_fits_not_usable"], 0, c)
        again = runners.run_tslr(self.groups, self.covs, self.labels, self.dir, self.plan["commitment"], workers=2, log=lambda m: None)
        self.assertEqual((again["groups_fitted"], again["groups_reused"]), (0, 4))   # finished groups are never refitted
        with self.assertRaises(RuntimeError):
            runners.run_tslr(self.groups, self.covs, self.labels, self.dir, "0" * 64, workers=1, log=lambda m: None)

    def test_standard_cell_equals_the_frozen_exact_optimum(self):
        g = self.groups[0]
        c3.G["covs"], c3.G["y"] = self.covs, self.labels
        T, train = np.asarray(g["T"]), np.sort(np.asarray(g["train"]))
        with np.load(self.dir / f"g_{g['subject']}_{g['fold']}.npz") as z:
            zT = z["zT_n240"]
        sT = np.where(self.labels[T] == 2, 1.0, -1.0)
        for m in (0, 1, 2):  # arms A, B, C of pair 0
            arm = g["arms"][m]
            if arm["arm"] in ("A", "B"):
                u, cnt = arm_multiset(train, np.ones(240, dtype=np.int64), arm["extra"])
            else:
                from models.tslr import arm_extra_copy
                u, cnt = arm_extra_copy(train, np.ones(240, dtype=np.int64), arm["extra"])
            p_frozen, _ = c3.opt_pc(u, cnt, T)
            np.testing.assert_allclose(1.0 / (1.0 + np.exp(-sT * zT[m, 0])), p_frozen, rtol=0, atol=1e-8)  # refined fits: same optimum

    def test_refinement_leaves_converged_fits_untouched_and_repairs_a_perturbed_optimum(self):
        from models.vendor_r4 import r4_models as rm
        from models.indep_tslr import logreg_newton
        g = self.groups[0]
        train = np.sort(np.asarray(g["train"]))
        u, cnt = arm_multiset(train, np.ones(240, dtype=np.int64), g["arms"][0]["extra"])
        y01, sw = (self.labels[u] == 2).astype(float), cnt.astype(float)
        m = tslr_mod.TSLRExact((1e-2,)).fit(self.covs[u], y01, cnt)
        f = rm.tangent_space_b(self.covs[u], m.ref)
        xt = np.hstack([f, np.ones((f.shape[0], 1))])
        th0, it = logreg_newton(f, y01, sw, C=1e-2)
        its, g0, steps, g1 = m.fit_diag[0]
        self.assertEqual(its, it)
        if g0 < cfg.TSLR_REFINE_TRIGGER:                       # frozen solve met its own target: returned bit for bit
            self.assertEqual(steps, 0)
            self.assertTrue(np.array_equal(m.thetas[0], th0))
        bad = m.thetas[0] + 1e-4 * np.random.default_rng(0).standard_normal(th0.size)
        th, ga, gb, st = tslr_mod.refine(xt, y01, sw, 1e-2, bad)
        self.assertGreater(ga, 1e-6)
        self.assertGreater(st, 0)
        self.assertLess(gb, cfg.TSLR_GRAD_TOL)
        self.assertLess(np.max(np.abs(th - m.thetas[0])), 1e-8)

    def test_cells_and_regularisation_ladder(self):
        names = runners.tslr_cell_names()
        self.assertEqual(set(self.recs), set(names))
        for c, r in self.recs.items():
            self.assertEqual(len(r), 20, c)
        std = runners.STANDARD["TSLR"]
        self.assertIn(std, self.recs)
        ab = lambda c: float(np.mean([r["abs_logit"] for r in self.recs[c]]))  # noqa: E731
        c_of = lambda C: runners.cell_name("TSLR", f"C={C:g}|n=240")           # noqa: E731
        self.assertTrue(ab(c_of(1e-4)) < ab(c_of(1e-2)) < ab(c_of(1.0)) < ab(c_of(1e2)))   # raw logit shrinks with L2
        self.assertIn("plc_d_prob", self.recs[std][0])
        self.assertNotIn("plc_d_prob", self.recs[runners.cell_name("TSLR", "C=1|n=60")][0])
        self.assertTrue(all(np.isfinite(r["nt_d_prob"]) for r in self.recs[std]))
        self.assertEqual(runners.candidate_cells("TSLR"), [c_of(1e-2), c_of(1e-4)])

    def test_rescaling_check_on_the_same_predictions(self):
        std = runners.STANDARD["TSLR"]
        scaled = {}
        for c in (0.1, 10.0):
            scaled[f"x{c:g}"] = runners.load_tslr_cells(self.groups, self.labels, self.dir, {a: c for a in "ABCE"})[0][std]
        scaled["A x0.1, B x10"] = runners.load_tslr_cells(self.groups, self.labels, self.dir,
                                                         {"A": 0.1, "B": 10.0, "C": 0.1, "E": 10.0})[0][std]
        rep = report.rescale_report(self.recs[std], scaled)
        for name, row in rep.items():
            for k in ("ba", "gain", "loss", "disagree", "clean_ba"):
                self.assertTrue(row[k]["bit_identical"], (name, k))
            self.assertLess(row["d_std"]["max_abs_change_over_pairs"], 1e-9, name)
            self.assertLess(row["d_cal_interior_at_both"]["max_abs_change_over_pairs"], cfg.TOL_RESCALE_CAL_PP, name)
            self.assertGreater(row["d_logit"]["max_abs_change_over_pairs"], 1e-3, name)
        self.assertGreater(rep["A x0.1, B x10"]["d_std_shared"]["max_abs_change_over_pairs"], 1e-3)

    def test_summary_gate_selection_and_privacy_of_aggregates(self):
        std = self.recs[runners.STANDARD["TSLR"]]
        cands = {c: self.recs[c] for c in runners.candidate_cells("TSLR")}
        out = {"cell": report.cell_summary(std, alpha=cfg.ALPHA_ONE_SIDED),
               "cand": report.cell_summary(next(iter(cands.values())), std, cfg.ALPHA_ONE_SIDED),
               "select": report.dev_select(cands, std), "gate": report.low_response_gate(next(iter(cands.values())), std),
               "one_step": report.one_step_agreement(std), "compare": report.compare_cells(std, next(iter(cands.values())))}
        text = json.dumps(out, default=float)            # serialisable
        self.assertEqual(out["cell"]["n_pairs"], 20)
        self.assertEqual(out["cell"]["endpoints"]["d_prob"]["n_participants"], 2)
        self.assertIn(out["gate"]["gate"], ("ESTABLISHED", "REJECTED", "INCONCLUSIVE", "NOT_EVALUABLE"))
        self.assertIn(out["select"]["status"], ("SELECTED", "NO_ELIGIBLE_CANDIDATE"))
        self.assertEqual(set(out["gate"]["criteria"]), {"calibrated_signed_d_within_margin", "signed_ba_contrast_within_margin",
                                                        "absolute_disagreement_below_margin",
                                                        "calibrated_absolute_response_below_margin",
                                                        "clean_ba_noninferior_to_standard", "calibration_identified"})

        def walk(x, path=""):
            if isinstance(x, dict):
                for k, v in x.items():
                    self.assertNotIn(str(k).lower(), ("subject", "participant", "k", "fold", "a", "b"), path)
                    walk(v, f"{path}/{k}")
            elif isinstance(x, list):
                self.assertLessEqual(len(x), 8, path)    # no per-pair or per-participant vectors
                for v in x:
                    walk(v, path)
        walk(out)
        self.assertNotIn("sub-", text)

    def test_dev_selection_rule(self):
        def recs(u, dba, ident=True, n=6):
            out = []
            for s in range(1, n + 1):
                for lab in (1, 2):
                    out.append({"subject": s, "label": lab, "disagree": u, "abs_cal": u / 2, "d_cal": 0.0, "ba": 0.0,
                                "clean_ba": 70.0 + dba, "cal_identified": ident})
            return out
        std = recs(20.0, 0.0)
        sel = report.dev_select({"c1": recs(5.0, -1.0), "c2": recs(2.0, -1.0), "c3": recs(0.1, -9.0),
                                 "c4": recs(0.0, 0.0, ident=False)}, std)
        self.assertEqual(sel["selected"], "c2")                      # c3 fails clean decoding, c4 is not identified
        self.assertFalse(sel["candidates"]["c3"]["eligible"] or sel["candidates"]["c4"]["eligible"])
        self.assertEqual(report.dev_select({"x": recs(1.0, -1.0), "y": recs(1.0, -1.0)}, std)["selected"], "x")  # declared order
        none = report.dev_select({"c3": recs(0.1, -9.0)}, std)
        self.assertEqual((none["selected"], none["status"]), (None, "NO_ELIGIBLE_CANDIDATE"))

    def test_gate_outcomes_on_constructed_cells(self):
        rng = np.random.default_rng(0)

        def recs(u_mean, dcal_sd, dba, n=36):
            out = []
            for s in range(1, n + 1):
                for lab in (1, 2):
                    out.append({"subject": s, "label": lab, "disagree": max(0.0, u_mean + 0.2 * rng.standard_normal()),
                                "abs_cal": 0.3 + 0.05 * rng.standard_normal(), "d_cal": dcal_sd * rng.standard_normal(),
                                "ba": 0.3 * rng.standard_normal(), "clean_ba": 70.0 + dba + rng.standard_normal(),
                                "cal_identified": True})
            return out
        std = recs(20.0, 5.0, 0.0)
        self.assertEqual(report.low_response_gate(recs(0.5, 0.1, -0.5), std)["gate"], "ESTABLISHED")
        g = report.low_response_gate(recs(12.0, 0.1, -0.5), std)
        self.assertEqual(g["gate"], "REJECTED")
        self.assertEqual(g["criteria"]["absolute_disagreement_below_margin"]["status"], agg.FAIL)
        self.assertEqual(report.low_response_gate(recs(0.5, 3.0, -0.5), std)["gate"], "INCONCLUSIVE")
        self.assertEqual(report.low_response_gate(recs(0.5, 0.1, -8.0), std)["gate"], "REJECTED")   # not a useful decoder
        bad = [dict(r, cal_identified=False) for r in recs(0.5, 0.1, -0.5)]
        self.assertEqual(report.low_response_gate(bad, std)["gate"], "NOT_EVALUABLE")


class CalibrationRule(unittest.TestCase):
    def test_exactly_five_percent_not_identified_is_identified(self):
        recs = [{"cal_identified": i >= 18} for i in range(360)]            # 18 / 360 = 5 % exactly
        self.assertEqual(report.calibration_status(recs)["status"], "IDENTIFIED")
        self.assertEqual(report.calibration_status(recs)["fraction_pairs_not_identified"], 0.05)
        recs = [{"cal_identified": i >= 19} for i in range(360)]            # 5.3 %
        self.assertEqual(report.calibration_status(recs)["status"], "NOT_IDENTIFIED")
        self.assertEqual(report.calibration_status([])["status"], "NOT_IDENTIFIED")


class AmendmentOneFloatingPoint(unittest.TestCase):
    """Amendment 1: the written rule is 'at most 5 % of pairs at a bound'; 1 - mean(flags) broke it at exactly 5 %."""

    def test_one_minus_mean_exceeds_the_limit_at_exactly_18_of_360_but_count_over_size_does_not(self):
        flags = np.array([i >= 18 for i in range(360)])
        old = 1.0 - float(np.mean(flags))                                   # the pre-amendment computation
        self.assertEqual(old, 0.050000000000000044)
        self.assertGreater(old, cfg.CAL_BOUND_HIT_MAX_FRACTION)
        new = report.calibration_status([{"cal_identified": bool(f)} for f in flags])
        self.assertEqual(new["fraction_pairs_not_identified"], 18 / 360)
        self.assertLessEqual(new["fraction_pairs_not_identified"], cfg.CAL_BOUND_HIT_MAX_FRACTION)
        self.assertEqual(new["status"], "IDENTIFIED")

    def test_the_rule_is_inclusive_at_other_exact_five_percent_sizes(self):
        for n in (20, 100, 360, 1080, 2160):
            k = n // 20
            recs = [{"cal_identified": i >= k} for i in range(n)]
            self.assertEqual(report.calibration_status(recs)["status"], "IDENTIFIED", n)
            recs = [{"cal_identified": i >= k + 1} for i in range(n)]
            self.assertEqual(report.calibration_status(recs)["status"], "NOT_IDENTIFIED", n)


class ArchivedRecords(unittest.TestCase):
    def test_archived_probabilities_give_the_frozen_d_and_no_calibrated_endpoint(self):
        r = {"subject": 1, "fold": 0, "k": 3, "label": 2, "sign": -1, "final_pAA": 0.9, "final_pAB": 0.6, "final_pBA": 0.4,
             "final_pBB": 0.7, "final_pAC": 0.61, "final_pAE": 0.6, "final_pBC": 0.5, "final_pBE": 0.52}
        e = cells.archived_pair_record(r, "final_")
        self.assertAlmostEqual(e["d_prob"], 100 * 0.5 * ((0.9 - 0.6) + (0.7 - 0.4)), places=12)
        self.assertEqual((e["ba"], e["gain"], e["loss"]), (50.0, 50.0, 0.0))
        self.assertTrue(np.isnan(e["d_cal"]) and np.isnan(e["d_std"]) and not e["cal_identified"])
        self.assertAlmostEqual(e["plc_d_prob"], -100 * 0.5 * ((0.61 - 0.6) + (0.52 - 0.5)), places=12)

    def test_balanced_accuracy(self):
        z, s = np.array([1.0, -1.0, 2.0, 0.5, 0.0]), np.array([1.0, 1.0, -1.0, -1.0, -1.0])
        self.assertAlmostEqual(cells.balanced_accuracy(z, s), 100 * 0.5 * (0.5 + 0.0))
        self.assertEqual(cells.balanced_accuracy(7 * z, s), cells.balanced_accuracy(z, s))


if __name__ == "__main__":
    unittest.main()
