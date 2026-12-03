"""Command line, imports, distributed protocol record and the outcome-free `plan` stage of the Lee2019 validation.

Synthetic metadata only (54 fake participants with the Lee2019 layout); no EEG array, no fit, no outcome.
"""

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import r40_fixtures as fx
from experiments.pmis_r40 import config as cfg
from experiments.pmis_r40 import runners

ROOT = Path(__file__).resolve().parents[1]
SUBCOMMANDS = ("plan", "known-truth", "archive-check", "tslr", "deep", "select", "analyse", "gate", "ledger")
MODULES = ["experiments.pmis_r40." + m for m in ("aggregate", "calibration", "cells", "config", "data", "deep", "estimator",
                                                 "known_truth", "mutations", "oracle", "plan", "report", "resources",
                                                 "runners", "swap", "synthetic", "tslr")] + ["experiments.r40_run",
                                                                                             "evaluation.r40_tables"]


def cli(*args, work=None):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    pre = ["--work-dir", str(work)] if work else []
    return subprocess.run([sys.executable, "-m", "experiments", *pre, *args], cwd=ROOT, env=env, capture_output=True,
                          text=True, timeout=600)


@pytest.mark.parametrize("module", MODULES)
def test_modules_import(module):
    importlib.import_module(module)


@pytest.mark.parametrize("args", [("lee-validation", "--help"), ("lee-validation-tables", "--help")]
                         + [("lee-validation", s, "--help") for s in SUBCOMMANDS])
def test_help(args):
    r = cli(*args)
    assert r.returncode == 0, r.stderr
    assert "usage:" in r.stdout


def test_listed_in_the_command_line():
    r = cli("--help")
    assert r.returncode == 0 and "lee-validation " in r.stdout and "lee-validation-tables" in r.stdout


def test_distributed_protocol_record_matches_the_code():
    p = json.loads((ROOT / "configs" / "R40_PROTOCOL.json").read_text())
    assert (p["status"], p["protocol_id"]) == ("FROZEN", cfg.PROTOCOL_ID)
    assert p["plan"]["commitment"] is None and p["split"]["assignment_commitment_sha256"] is None
    assert set(p["inputs_sha256"].values()) == {None}
    assert p["cells"]["standard"] == runners.STANDARD
    assert p["cells"]["candidates_declared_order"] == {k: runners.candidate_cells(k) for k in cfg.PIPELINES}
    assert sorted(p["cells"]["descriptive"]) == sorted(set(runners.tslr_cell_names()) - set(runners.STANDARD.values())
                                                       - set(runners.candidate_cells("TSLR")))
    m = p["low_response_gate"]["margins"]
    assert (m["calibrated_signed_d_pp"], m["signed_ba_points"], m["abs_disagreement_pct"], m["calibrated_abs_response_pp"],
            m["clean_ba_noninferiority_points"]) == (cfg.MARGIN_CAL_SIGNED_PP, cfg.MARGIN_BA_SIGNED, cfg.MARGIN_DISAGREE_PCT,
                                                     cfg.MARGIN_CAL_ABS_PP, cfg.NI_CLEAN_BA)
    assert p["low_response_gate"]["alpha_one_sided_per_criterion"] == cfg.ALPHA_ONE_SIDED
    c = p["calibration"]
    assert (tuple(c["inverse_temperature_bounds_primary"]), tuple(c["bounds_sensitivity"]), c["bisection_rel_tol"],
            c["identified_if_fraction_at_bound_at_most"]) == (cfg.BETA_BOUNDS, cfg.BETA_BOUNDS_NARROW,
                                                              cfg.BETA_BISECTION_REL_TOL, cfg.CAL_BOUND_HIT_MAX_FRACTION)
    t = p["tolerances"]
    assert (t["zero_f64_pp"], t["oracle_f64_pp"], t["oracle_calibrated_pp"], t["zero_f32_network_pp"],
            t["tslr_gradient_sup_norm"]) == (cfg.TOL_ZERO_F64_PP, cfg.TOL_ORACLE_F64_PP, cfg.TOL_ORACLE_CAL_PP,
                                             cfg.TOL_ZERO_F32_PP, cfg.TSLR_GRAD_TOL)
    s = p["synthetic"]
    assert (s["seed"], s["participants"], s["folds"], s["n_base"], s["n_val"], tuple(s["gammas"])) == (
        cfg.SYN_SEED, cfg.SYN_N_PARTICIPANTS, cfg.SYN_N_FOLDS, cfg.SYN_N_BASE, cfg.SYN_N_VAL, cfg.SYN_GAMMAS)
    assert p["split"]["seed"] == cfg.SPLIT_SEED and (p["split"]["n_dev"], p["split"]["n_confirm"]) == (18, 36)
    assert p["cells"]["networks"]["weight_decay_grid_used"] == list(cfg.NET_WD_CANDIDATES)


def test_plan_stage_runs_on_synthetic_metadata_without_fitting(tmp_path):
    meta = fx.fake_meta(54, seed=3)
    (tmp_path / "data" / "r6_c3").mkdir(parents=True)
    np.savez(tmp_path / "data" / "r6_c3" / "lee2019_meta.npz", **meta)
    r = cli("lee-validation", "plan", work=tmp_path)
    assert r.returncode == 0, r.stderr + r.stdout
    out = json.loads((tmp_path / "results" / "R40_plan.json").read_text())
    assert (out["plan"]["n_groups"], out["plan"]["n_pairs"], out["plan"]["arms_per_group"], out["plan"]["train"],
            out["plan"]["clean_validation"], out["plan"]["scored_per_group"]) == (216, 1080, 21, 240, 60, 100)
    assert (out["split"]["n_dev"], out["split"]["n_confirm"]) == (18, 36)
    assert out["inputs_present"]["data/r6_c3/lee2019_meta.npz"] and not out["inputs_present"]["data/r6_c3/lee2019_covs_8_30.npy"]
    assert not out["outputs_present"]["local_second_lock"] and out["outputs_present"]["tslr_groups"] == 0
    assert not any((tmp_path / "data" / "r40").glob("**/g_*.npz"))


def test_tables_refuse_without_local_outputs(tmp_path):
    r = cli("lee-validation-tables", work=tmp_path)
    assert r.returncode == 2 and "missing" in r.stderr


def test_confirmation_stage_refuses_without_the_local_second_lock(tmp_path):
    meta = fx.fake_meta(54, seed=3)
    (tmp_path / "data" / "r6_c3").mkdir(parents=True)
    np.savez(tmp_path / "data" / "r6_c3" / "lee2019_meta.npz", **meta)
    r = cli("lee-validation", "analyse", work=tmp_path)
    assert r.returncode == 2 and "second lock" in r.stdout + r.stderr
