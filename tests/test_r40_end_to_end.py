"""End-to-end dry run of `python -m experiments lee-validation` and `lee-validation-tables` on a SYNTHETIC world.

Fake Lee2019-shaped metadata for 6 participants (split 2 development / 4 confirmation), fabricated group files with the
exact layout of the TS+LR and network runners, and fake earlier outputs with the layout of `lee-swap-tslr` and
`lee-convnet-comparison`. The real stage functions run (protocol and integrity checks, local second lock, Stage 0,
selection, gates, table and figure data); only the plan builder, the participant count and the workspace paths are
replaced. This tests the plumbing, the enforced order of the stages and the privacy of the summary files; the fabricated
numbers mean nothing.
"""

import argparse
import json
import re
from functools import partial
from pathlib import Path

import numpy as np
import pytest

import r40_fixtures as fx
from evaluation import r40_tables
from experiments import r40_run as r40
from experiments.pmis_r40 import cells
from experiments.pmis_r40 import config as cfg
from experiments.pmis_r40 import known_truth as kt
from experiments.pmis_r40 import plan as plan_mod
from experiments.pmis_r40 import resources as rs
from experiments.pmis_r40 import runners
from experiments.pmis_r40 import tslr as tslr_mod
from experiments.pmis_r6 import lee2019
from experiments.pmis_r7 import c6

N_SUBJ = 6
NET_BONUS = {0.0: 2.0, 1.0: 1.5, 10.0: 0.4, 100.0: 0.02}
NET_SCALE = {0.0: 1.0, 1.0: 0.9, 10.0: 0.5, 100.0: 0.05}
TSLR_BONUS = {1.0: 1.0, 1e-2: 0.2, 1e-4: 0.002, 1e2: 1.4}
TSLR_SCALE = {1.0: 1.0, 1e-2: 0.1, 1e-4: 0.001, 1e2: 1.5}


def arm_logits(g, labels, rng, bonus, scale):
    T, W = np.asarray(g["T"]), np.asarray(g["val"])
    sT, sW = np.where(labels[T] == 2, 1.0, -1.0), np.where(labels[W] == 2, 1.0, -1.0)
    bT, bW = sT + rng.standard_normal(T.size), sW + rng.standard_normal(W.size)
    pos = {int(t): i for i, t in enumerate(T)}
    zT, zW = np.empty((len(g["arms"]), T.size)), np.empty((len(g["arms"]), W.size))
    for m, arm in enumerate(g["arms"]):
        z = bT + 0.05 * rng.standard_normal(T.size)
        if arm["extra"] in pos:
            z[pos[arm["extra"]]] += sT[pos[arm["extra"]]] * bonus
        zT[m], zW[m] = scale * z, scale * (bW + 0.05 * rng.standard_normal(W.size))
    ix = cells.arm_index(g)
    zT[ix[(0, "AA")]], zW[ix[(0, "AA")]] = zT[ix[(0, "A")]], zW[ix[(0, "A")]]
    return zT, zW


def write_tslr(g, labels, commitment):
    rng = np.random.default_rng([1, g["subject"], g["fold"]])
    K = len(tslr_mod.C_GRID)
    zz = [arm_logits(g, labels, np.random.default_rng([2, g["subject"], g["fold"]]), TSLR_BONUS[C], TSLR_SCALE[C])
          for C in tslr_mod.C_GRID]
    a = {"zT_n240": np.stack([z[0] for z in zz], axis=1), "zW_n240": np.stack([z[1] for z in zz], axis=1),
         "fitdiag_n240": np.tile([5.0, 1e-12, 0.0, 1e-12], (21, K, 1)), "nt_n240": rng.uniform(0.3, 0.9, (K, 5, 4)),
         "nt_grad_n240": np.full(K, 1e-12)}
    ix = cells.arm_index(g)
    rows = [ix[(p, x)] for p in range(5) for x in ("A", "B")]
    for n in (60, 120):
        zT, zW = arm_logits(g, labels, rng, 2.0 * 240 / n, 1.0)
        a.update({f"zT_n{n}": zT[rows][:, None], f"zW_n{n}": zW[rows][:, None],
                  f"fitdiag_n{n}": np.tile([5.0, 1e-12, 0.0, 1e-12], (10, 1, 1)),
                  f"nt_n{n}": rng.uniform(0.3, 0.9, (1, 5, 4)), f"nt_grad_n{n}": np.full(1, 1e-12)})
    d = cfg.SCRATCH / "tslr"
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / f"g_{g['subject']}_{g['fold']}.npz", commitment=np.array(commitment), seconds=np.array(1.0),
             audit_scored_content_in_train_or_val=np.array(0), pid=np.array(1), **a)


def net_result(model, wd, g, labels):
    rng = np.random.default_rng([3, int(wd * 10), len(model), g["subject"], g["fold"]])
    sT = np.where(labels[np.asarray(g["T"])] == 2, 1.0, -1.0)
    out = {}
    for ro, f in (("final", 1.0), ("es", 0.6)):
        zT, zW = arm_logits(g, labels, rng, f * NET_BONUS[wd], NET_SCALE[wd])
        out[f"z_{ro}_score"], out[f"z_{ro}_val"] = zT, zW
        out[f"p_{ro}"] = 1.0 / (1.0 + np.exp(-sT[None] * zT))
    out.update({"es_epoch": rng.integers(1, 101, 21), "val_loss_min": rng.uniform(0.4, 0.6, 21),
                "val_loss_final": rng.uniform(0.6, 0.8, 21)})
    return out


def write_net(model, wd, g, labels, commitment):
    d = cfg.SCRATCH / "deep" / model / runners.wd_tag(wd)
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / f"g_{g['subject']}_{g['fold']}.npz", commitment=np.array(commitment), seconds=np.array(2.0),
             **net_result(model, wd, g, labels))


def write_earlier_outputs(ws, tasks, plan, labels):
    """Fake outputs with the layout of `lee-convnet-comparison` (data/r7_c6) and `lee-swap-tslr` (data/r6_c3)."""
    gd = ws / "data" / "r7_c6" / "groups"
    gd.mkdir(parents=True)
    for model in ("EEGNet", "Shallow"):
        res = {}
        for g in plan["groups"]:
            r = net_result(model, 0.0, g, labels)
            res[(model, g["subject"], g["fold"])] = r
            np.savez(gd / f"{model}_{g['subject']}_{g['fold']}.npz", commitment=np.array(plan["commitment"]),
                     p_final=r["p_final"], p_es=r["p_es"], es_epoch=r["es_epoch"], val_loss_min=r["val_loss_min"])
        recs, _ = c6.pair_records(plan, res, model)
        np.savez(ws / "data" / "r7_c6" / f"R7_C6_{model}_pair_records_PRIVATE.npz",
                 **{k: np.array([x[k] for x in recs]) for k in recs[0]})
    rng = np.random.default_rng(9)
    rows = [{"k": p["k"], "subject": t["subject"], "fold": t["fold"], "label": p["label"], "sign": p["sign"]}
            for t in tasks for p in t["pairs"]]
    keys = ["pAA", "pAB", "pBA", "pBB", "pAC", "pAE", "pBC", "pBE", "nt_pAA", "nt_pAB", "nt_pBA", "nt_pBB"]
    (ws / "data" / "r6_c3").mkdir(parents=True)
    np.savez(ws / "data" / "r6_c3" / "R6_C3a_pair_records_PRIVATE.npz",   # floats, as `lee-swap-tslr` stores them
             **{k: np.array([float(r[k]) for r in rows]) for k in rows[0]},
             **{k: rng.uniform(0.2, 0.95, len(rows)) for k in keys})


@pytest.fixture
def world(tmp_path, monkeypatch):
    meta, labels, plan = fx.fake_plan(N_SUBJ)
    tasks = lee2019.build_tasks(meta)
    ws = tmp_path / "ws"
    write_earlier_outputs(ws, tasks, plan, labels)
    results = ws / "results"
    monkeypatch.setattr(plan_mod, "build", lambda: (meta, tasks, plan))
    monkeypatch.setattr(cfg, "N_PARTICIPANTS", N_SUBJ)
    monkeypatch.setattr(cfg, "N_DEV", 2)
    monkeypatch.setattr(cfg, "RUN_ROOT", ws)
    monkeypatch.setattr(cfg, "SCRATCH", ws / "data" / "r40")
    monkeypatch.setattr(cfg, "REPORTS", results)
    monkeypatch.setattr(cfg, "LOCK2_JSON", results / "R40_LOCK2_LOCAL.json")
    monkeypatch.setattr(r40, "KT_JSON", results / "R40_known_truth_aggregate.json")
    monkeypatch.setattr(r40, "EEG_JSON", results / "R40_matched_eeg_aggregate.json")
    monkeypatch.setattr(r40, "PLAN_JSON", results / "R40_plan.json")
    monkeypatch.setattr(r40, "STAGE0_JSON", {"dev": results / "dev.json", "all": results / "all.json"})
    monkeypatch.setattr(r40_tables, "RESULTS", results)
    monkeypatch.setattr(kt, "linear_study", partial(kt.linear_study, n_participants=3, n_folds=1))
    return meta, labels, plan, results


def test_all_stages_in_protocol_order_and_private_free_summaries(world):
    meta, labels, plan, results = world
    ns = argparse.Namespace
    sp = plan_mod.split(range(1, N_SUBJ + 1))
    dev_g, conf_g = runners.groups_of(plan, sp["dev"]), runners.groups_of(plan, sp["confirm"])
    r40.cmd_archive_check(ns(phase="dev"))
    for stage in (lambda: r40.cmd_archive_check(ns(phase="all")), lambda: r40.cmd_analyse(ns()),
                  lambda: r40.cmd_tslr(ns(phase="confirm", workers=1)),
                  lambda: r40.cmd_deep(ns(phase="confirm", model="Shallow", wd="0"))):
        with pytest.raises(rs.R40Stop, match="second lock"):
            stage()                                       # confirmation stays sealed before the local second lock
    with pytest.raises(rs.R40Stop, match="incomplete"):
        r40.cmd_select(ns())                              # no development fits yet
    for g in dev_g:
        write_tslr(g, labels, plan["commitment"])
        for model in ("EEGNet", "Shallow"):
            for wd in (0.0, 10.0, 100.0):
                write_net(model, wd, g, labels, plan["commitment"])
    with pytest.raises(rs.R40Stop, match="incomplete"):
        r40.cmd_select(ns())                              # wd = 1 development fits missing
    for g in dev_g:
        for model in ("EEGNet", "Shallow"):
            write_net(model, 1.0, g, labels, plan["commitment"])
    r40.cmd_select(ns())
    lock2 = json.loads(cfg.LOCK2_JSON.read_text())
    assert lock2["status"] == "LOCKED" and lock2["weight_decay_grid"] == [1.0, 10.0, 100.0]
    with pytest.raises(rs.R40Stop, match="never rewritten"):
        r40.cmd_select(ns())
    for p in cfg.PIPELINES:
        assert lock2["selection"][p]["status"] in ("SELECTED", "NO_ELIGIBLE_CANDIDATE")
    with pytest.raises(rs.R40Stop, match="frozen grid"):
        r40.cmd_deep(ns(phase="dev", model="EEGNet", wd="5"))
    for m in ("EEGNet", "Shallow"):
        sel = lock2["selection"][m]["selected"] or ""
        for wd in ("1", "10", "100"):
            if f"wd={wd}|" not in sel:
                with pytest.raises(rs.R40Stop, match="locally locked candidate"):
                    r40.cmd_deep(ns(phase="confirm", model=m, wd=wd))
    for g in conf_g:
        write_tslr(g, labels, plan["commitment"])
        for model in ("EEGNet", "Shallow"):
            write_net(model, 0.0, g, labels, plan["commitment"])
            sel = lock2["selection"][model]["selected"]
            if sel and "wd=0|" not in sel:
                write_net(model, float(sel.split("wd=")[1].split("|")[0]), g, labels, plan["commitment"])
    r40.cmd_archive_check(ns(phase="all"))
    r40.cmd_analyse(ns())
    r40.cmd_gate(ns())
    r40.cmd_known_truth(ns(cpu_only=True))
    r40.cmd_plan(ns())
    r40_tables.main(["--figure", str(results / "fig_S8.pdf")])

    out = json.loads((results / "R40_matched_eeg_aggregate.json").read_text())
    assert out["participants"] == {"dev": 2, "confirm": 4, "all": 6}
    assert out["low_response_status"].split(":")[0] in ("NO_EMPIRICAL_LOW_RESPONSE_ESTABLISHED",
                                                         "EMPIRICAL_LOW_RESPONSE_ESTABLISHED")
    for p in cfg.PIPELINES:
        assert out["low_response"][p]["gate"] in ("ESTABLISHED", "REJECTED", "INCONCLUSIVE", "NOT_EVALUABLE")
    assert {m: v["status"] for m, v in out["archive_reproduction"].items()} == {"EEGNet": "BIT_IDENTICAL", "Shallow": "BIT_IDENTICAL"}
    for m in ("EEGNet", "Shallow"):
        for ro in ("final", "es"):
            row = out["new_vs_archived_same_fits_max_abs_pair_difference"][f"{m}|{ro}"]
            assert row["d_prob"] < 1e-10                   # sigmoid of the logit vs the stored probability
            assert (row["ba"], row["disagree"], row["clean_ba"]) == (0.0, 0.0, 0.0)
    for cell, rows in out["rescaling_check_all_participants"].items():
        for v, row in rows.items():
            assert row["ba"]["bit_identical"] and row["disagree"]["bit_identical"], (cell, v)
    assert out["cells"][runners.STANDARD["TSLR"]]["sets"]["all"]["n_participants"] == 6
    n_dev_only = 0
    for m in ("EEGNet", "Shallow"):                       # settings not selected at lock 2 are never fitted on confirmation
        sel = lock2["selection"][m]["selected"] or ""
        for wd in (1.0, 10.0, 100.0):
            if f"wd={wd:g}|" not in sel:
                for ro in ("final", "es"):
                    assert set(out["cells"][f"{m}|wd={wd:g}|{ro}"]["sets"]) == {"dev"}
                    n_dev_only += 1
    assert n_dev_only > 0
    ktj = json.loads((results / "R40_known_truth_aggregate.json").read_text())
    assert ktj["network_code_path_gpu"]["status"] == "NOT_RUN" and ktj["known_truth_status"] == "FAILED"  # rule kept
    assert ktj["checks"]["linear_zero_and_oracle_cases_within_tolerance"] and ktj["checks"]["all_deliberate_defects_detected"]
    items = json.loads((results / "R40_manuscript_items.json").read_text())["items"]
    assert {"Table 3c", "Table S44", "Table S45", "Table S46", "Table S47", "Table S48", "Table S49", "Table S50",
            "Table S51", "Section 3.9 and S9"} <= set(items)
    assert not [r for r in items["Table 3c"] if r.get("missing")]
    fd = json.loads((results / "R40_fig_S8_data.json").read_text())
    assert (len(fd["a_known_truth"]), len(fd["b_disagreement_own_vs_placebo"]), len(fd["c_tslr_penalty_ladder"])) == (10, 5, 4)
    assert (results / "fig_S8.pdf").read_bytes()[:5] == b"%PDF-"
    plan_out = json.loads((results / "R40_plan.json").read_text())
    assert plan_out["plan"]["n_groups"] == len(plan["groups"]) and plan_out["split"]["n_dev"] == 2
    for f in results.glob("*.json"):
        text = f.read_text()
        json.loads(text, parse_constant=lambda c: pytest.fail(f"non-strict JSON constant {c} in {f.name}"))
        assert re.search(r"\bsub-\d", text) is None

        def walk(x, path=""):
            if isinstance(x, dict):
                for k, v in x.items():
                    assert str(k).lower() not in ("subject", "participant", "participants_list", "k", "fold"), (f.name, path)
                    walk(v, f"{path}/{k}")
            elif isinstance(x, list):
                if not all(isinstance(v, dict) and "source" in v for v in x):   # labelled table items scale with cells
                    assert len(x) <= 16, f"{f.name}{path}"
                for v in x:
                    walk(v, path)
        walk(json.loads(text))
