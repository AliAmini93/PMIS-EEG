"""R40 network trainer on SYNTHETIC epochs: identity with the frozen R7-C6 trainer, known-truth twins, runner.

Every test runs on CPU and, when CUDA is present, again on the GPU, which is the code path of every network outcome.
Bit-identity of two identical member networks of one grouped model is a property of the deterministic GPU path. On CPU the vectorised kernels are not bit-reproducible across
member positions: identical members can drift apart by float32 rounding amplified through training (about 1e-5 in logit
after three epochs here). The CPU tests therefore bound that noise (config.TOL_CPU_GROUP_NOISE_LOGIT) instead of asserting
equality; the GPU tests assert exact equality.
"""

import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import torch  # noqa: E402

import r40_fixtures as fx  # noqa: E402
from models import deep_group as dg  # noqa: E402
from experiments.pmis_r40 import cells  # noqa: E402
from experiments.pmis_r40 import config as cfg  # noqa: E402
from experiments.pmis_r40 import deep, runners  # noqa: E402
from experiments.pmis_r40 import known_truth as kt  # noqa: E402

torch.set_num_threads(2)
EPOCHS = 3
CUDA = torch.cuda.is_available()


class _Trainer:
    device = "cpu"

    @classmethod
    def tearDownClass(cls):
        torch.use_deterministic_algorithms(False)

    @classmethod
    def setUpClass(cls):
        global DEV
        DEV = torch.device(cls.device)
        cls.dev = DEV
        if cls.device == "cuda":
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
        cls.meta, cls.labels, cls.plan = fx.fake_plan(1)
        cls.X = torch.as_tensor(runners.standardise_eeg(fx.fake_eeg(cls.labels)), device=cls.dev)
        cls.y = torch.as_tensor(cls.labels - 1, device=cls.dev)
        cls.g = cls.plan["groups"][0]
        train = np.asarray(cls.g["train"], dtype=np.int64)
        cls.args = (np.stack([np.concatenate([train, [a["extra"]]]) for a in cls.g["arms"]]).astype(np.int64),
                    np.array([a["pair"] for a in cls.g["arms"]], dtype=np.int64), [p["seed"] for p in cls.g["pairs"]],
                    cls.g["group_seed"], cls.dev, np.asarray(cls.g["T"], dtype=np.int64), np.asarray(cls.g["val"], dtype=np.int64))
        cls.out = {m: deep.train_logits(m, cls.X, cls.y, *cls.args, epochs=EPOCHS) for m in ("EEGNet", "Shallow")}

    def test_weight_decay_zero_is_bit_identical_to_the_frozen_trainer(self):
        for m, klass in deep.MODEL_CLASSES.items():
            frozen = dg.train_generic(klass, self.X, self.y, *self.args, epochs=EPOCHS)
            for k in ("p_final", "p_es", "es_epoch", "val_loss_min"):
                self.assertTrue(np.array_equal(frozen[k], self.out[m][k]), (m, k))

    def test_group_runner_uses_the_frozen_composition(self):
        o = runners.run_deep_group("Shallow", self.g, self.X, self.y, self.dev, 0.0, epochs=EPOCHS)
        for k in ("z_final_score", "z_final_val", "z_es_score", "p_final"):
            self.assertTrue(np.array_equal(o[k], self.out["Shallow"][k]), k)

    def test_logits_map_to_the_archived_probability(self):
        sT = np.where(self.labels[self.g["T"]] == 2, 1.0, -1.0)
        for m, o in self.out.items():
            self.assertEqual(o["z_final_score"].shape, (21, 100))
            self.assertEqual(o["z_final_val"].shape, (21, 60))
            for ro in ("final", "es"):
                p = 50.0 * (1.0 + np.tanh(0.5 * sT[None] * o[f"z_{ro}_score"]))
                self.assertLess(np.max(np.abs(p - 100.0 * o[f"p_{ro}"])), cfg.TOL_PROB_MAPPING_F32_PP, (m, ro))

    def test_repeated_fit_inside_the_group_is_bit_identical(self):
        for m, o in self.out.items():
            aa = cells.aa_max_abs(self.g, o["z_final_score"], o["z_final_val"], o["z_es_score"], o["z_es_val"])
            if self.device == "cuda":
                self.assertEqual(aa, 0.0, m)                              # the path of every network outcome
            else:
                self.assertLess(aa, cfg.TOL_CPU_GROUP_NOISE_LOGIT, m)     # CPU kernels: rounding noise only

    def test_early_stopping_readout_is_the_minimum_validation_loss_epoch(self):
        for o in self.out.values():
            self.assertTrue(np.all((o["es_epoch"] >= 1) & (o["es_epoch"] <= EPOCHS)))
            self.assertTrue(np.all(o["val_loss_min"] <= o["val_loss_final"] + 1e-12))
            last = o["es_epoch"] == EPOCHS
            self.assertTrue(np.array_equal(o["z_es_score"][last], o["z_final_score"][last]))

    def test_weight_decay_is_applied_to_weights_only_and_changes_the_fit(self):
        for m, klass in deep.MODEL_CLASSES.items():
            model = klass(2, 4, 128)
            names = dict(model.named_parameters())
            self.assertTrue(set(deep.DECAY_PARAMS[m]) <= set(names), m)
            opt = deep._optimizer(model, m, 1e-3, 10.0)
            self.assertEqual([g["weight_decay"] for g in opt.param_groups], [10.0, 0.0])
            self.assertEqual(sum(len(g["params"]) for g in opt.param_groups), len(names))
            decayed = {id(p) for p in opt.param_groups[0]["params"]}
            for k, p in names.items():
                self.assertEqual(id(p) in decayed, k in deep.DECAY_PARAMS[m], (m, k))
                if "bn" in k or k.endswith("_b") or k.endswith("b_time"):
                    self.assertNotIn(id(p), decayed, (m, k))
            self.assertIsInstance(deep._optimizer(model, m, 1e-3, 0.0), torch.optim.Adam)
            self.assertNotIsInstance(deep._optimizer(model, m, 1e-3, 0.0), torch.optim.AdamW)
            # one optimiser step with zero gradients: decayed tensors shrink by exactly (1 - lr * wd), the rest stay put
            before = {k: p.detach().clone() for k, p in names.items()}
            for p_ in names.values():
                p_.grad = torch.zeros_like(p_)
            torch.nn.init.normal_(names[deep.DECAY_PARAMS[m][0]])
            before = {k: p.detach().clone() for k, p in names.items()}
            opt.step()
            for k, p_ in names.items():
                want = before[k] * (1.0 - 1e-3 * 10.0) if k in deep.DECAY_PARAMS[m] else before[k]
                self.assertTrue(torch.allclose(p_.detach(), want, rtol=1e-6, atol=1e-12), (m, k))
        o = deep.train_logits("Shallow", self.X, self.y, *self.args, epochs=EPOCHS, weight_decay=100.0)
        self.assertFalse(np.array_equal(o["z_final_score"], self.out["Shallow"]["z_final_score"]))
        self.assertTrue(np.all(np.isfinite(o["z_final_score"])))

    def test_runner_round_trip_and_archive_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, arch = Path(tmp) / "new", Path(tmp) / "arch"
            info = runners.run_deep("Shallow", 0.0, [self.g], self.X, self.y, self.dev, out, self.plan["commitment"],
                                    log=lambda m: None, content_rows=lambda t: self.X[t].cpu().numpy(), epochs=EPOCHS)
            self.assertEqual(info["groups_fitted"], 1)
            again = runners.run_deep("Shallow", 0.0, [self.g], self.X, self.y, self.dev, out, self.plan["commitment"],
                                     log=lambda m: None, epochs=EPOCHS)
            self.assertEqual(again["groups_fitted"], 0)              # never refitted
            recs, diag = runners.load_deep_cells("Shallow", 0.0, [self.g], self.labels, out)
            self.assertEqual(set(recs), {"Shallow|wd=0|final", "Shallow|wd=0|es"})
            self.assertEqual(len(recs["Shallow|wd=0|final"]), 5)
            self.assertEqual(diag["decision_mismatch_vs_softmax_rule"], 0)
            self.assertLess(diag["aa_max_abs_logit"], cfg.TOL_CPU_GROUP_NOISE_LOGIT if self.device == "cpu" else 1e-300)
            self.assertLess(diag["max_abs_prob_mapping_pp"], cfg.TOL_PROB_MAPPING_F32_PP)
            r = recs["Shallow|wd=0|final"][0]
            self.assertTrue(np.isfinite(r["d_cal"]) and np.isfinite(r["d_std"]) and "plc_d_prob" in r)
            arch.mkdir()
            frozen = dg.train_generic(dg.GroupShallow, self.X, self.y, *self.args, epochs=EPOCHS)
            np.savez(arch / f"Shallow_{self.g['subject']}_{self.g['fold']}.npz", commitment=np.array("x"), **frozen)
            cmp_ = runners.compare_with_archive("Shallow", [self.g], out, arch)
            self.assertEqual((cmp_["status"], cmp_["groups_bit_identical"], cmp_["max_abs_probability_difference_pp"]),
                             ("BIT_IDENTICAL", 1, 0.0))
            self.assertEqual(runners.candidate_cells("Shallow", (10.0,)),
                             ["Shallow|wd=0|es", "Shallow|wd=10|final", "Shallow|wd=10|es"])


class TrainerCPU(_Trainer, unittest.TestCase):
    device = "cpu"


@unittest.skipUnless(CUDA, "CUDA not available")
class TrainerCUDA(_Trainer, unittest.TestCase):
    device = "cuda"


class NetworkKnownTruth(unittest.TestCase):
    def _run(self, device):
        for m in ("EEGNet", "Shallow"):
            r = kt.network_study(torch.device(device), m, n_participants=1, epochs=3)
            z, p = r["Z5_network_channel_twins"], r["P5_memory_on_trained_network_twins"]
            self.assertTrue(z["distinct_identity_and_identical_under_phi"], m)
            if device == "cuda":
                self.assertEqual(z["max_abs_endpoint"], 0.0, m)          # exact zero on the GPU path
                self.assertTrue(z["within_tolerance"] and p["within_tolerance"] and r["repeated_fit_bit_identical"], m)
            else:
                self.assertLess(z["max_abs_endpoint"], 25.0 * cfg.TOL_CPU_GROUP_NOISE_LOGIT, m)
                self.assertLess(p["max_abs_error"], 25.0 * cfg.TOL_CPU_GROUP_NOISE_LOGIT, m)

    def test_channel_twins_and_memory_on_a_trained_base_cpu(self):
        self._run("cpu")

    @unittest.skipUnless(CUDA, "CUDA not available")
    def test_channel_twins_and_memory_on_a_trained_base_cuda(self):
        torch.use_deterministic_algorithms(True)
        try:
            self._run("cuda")
        finally:
            torch.use_deterministic_algorithms(False)


if __name__ == "__main__":
    unittest.main()
