"""Lee2019 validation runners: matched-base TS+LR (CPU) and grouped networks (GPU), and the loaders that turn their
per-group outputs into cell records. Data are passed in, so the same functions run on synthetic arrays in the tests.

Outputs (workspace data/r40, never distributed): one .npz per participant x held-out run and per setting, holding arm
logits on the scored trials and on the clean validation trials. Each file carries the plan commitment and is never
overwritten: a finished group is read back, never refitted.
"""

from __future__ import annotations

import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from . import cells
from . import config as cfg
from . import plan as plan_mod
from . import tslr as tslr_mod
from .swap import digest

READOUTS = cfg.NET_READOUTS


def standardise_eeg(x: np.ndarray) -> np.ndarray:
    """Per-trial, per-channel z-score: exactly the frozen R7-C6 preprocessing of the network input."""
    return (x - x.mean(axis=2, keepdims=True)) / (x.std(axis=2, keepdims=True) + 1e-8)


def wd_tag(wd: float) -> str:
    return f"wd_{wd:g}"


def cell_name(pipeline: str, setting: str, readout: str | None = None) -> str:
    return f"{pipeline}|{setting}" + (f"|{readout}" if readout else "")


def tslr_cell_names() -> dict:
    """{cell name: (array suffix, index along the C axis, placebo arms present)}"""
    out = {}
    for i, C in enumerate(tslr_mod.C_GRID):
        out[cell_name("TSLR", f"C={C:g}|n=240")] = ("n240", i, True)
    for n in cfg.TSLR_N_LADDER:
        if n != 240:
            out[cell_name("TSLR", f"C={cfg.TSLR_C_STANDARD:g}|n={n}")] = (f"n{n}", 0, False)
    return out


STANDARD = {"TSLR": cell_name("TSLR", f"C={cfg.TSLR_C_STANDARD:g}|n=240"),
            "EEGNet": cell_name("EEGNet", "wd=0", "final"), "Shallow": cell_name("Shallow", "wd=0", "final")}


def candidate_cells(pipeline: str, wds=cfg.NET_WD_CANDIDATES) -> list[str]:
    """Declared order of the candidate low-response cells of a pipeline."""
    if pipeline == "TSLR":
        return [cell_name("TSLR", f"C={C:g}|n=240") for C in cfg.TSLR_C_CANDIDATES]
    out = [cell_name(pipeline, "wd=0", "es")]
    for wd in wds:
        out += [cell_name(pipeline, f"wd={wd:g}", ro) for ro in READOUTS]
    return out


def groups_of(plan: dict, participants) -> list[dict]:
    keep = set(int(p) for p in participants)
    return [g for g in plan["groups"] if int(g["subject"]) in keep]


def leakage_audit(g: dict, content_rows=None) -> dict:
    """Index-level and (optionally) content-level audit of one group: the only scored-trial content in any arm's training
    rows is that arm's intended copy; validation and training are disjoint; scored trials are in neither."""
    T, W, S = set(g["T"]), set(g["val"]), set(g["train"])
    ok = not (T & (S | W)) and not (S & W) and len(S) == len(g["train"])
    for a in g["arms"]:
        if a["arm"] in ("A", "B", "AA"):
            ok &= a["extra"] in T and a["extra"] not in S
        else:
            ok &= a["extra"] in S
    out = {"index_level_clean": bool(ok)}
    if content_rows is not None:
        dT = {digest(content_rows(t)) for t in g["T"]}
        dSW = {digest(content_rows(t)) for t in list(g["train"]) + list(g["val"])}
        out["scored_content_in_train_or_val"] = len(dT & dSW)
        out["content_level_clean"] = bool(len(dT & dSW) == 0 and len(dT) == len(g["T"]))
    return out


# ------------------------------------------------------------------ TS+LR (CPU)
def _tslr_worker(g):
    return tslr_mod.run_group(g)


def run_tslr(groups: list[dict], covs: np.ndarray, labels: np.ndarray, out_dir: Path, commitment: str, workers: int = 4,
             log=print) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = []
    for g in groups:
        f = out_dir / f"g_{g['subject']}_{g['fold']}.npz"
        if f.exists():
            with np.load(f) as z:
                if str(z["commitment"]) != commitment:
                    raise RuntimeError("stored TS+LR group has a different plan commitment")
            continue
        aud = leakage_audit(g)
        if not aud["index_level_clean"]:
            raise AssertionError("leakage audit failed")
        todo.append(dict(g, subsets=plan_mod.n_ladder_subsets(g, labels)))
    tslr_mod.G["covs"], tslr_mod.G["y"] = covs, labels
    t0, n = time.time(), 0
    if todo:
        with get_context("fork").Pool(min(workers, len(todo))) as pool:
            for r in pool.imap_unordered(_tslr_worker, todo, chunksize=1):
                a = r["arrays"]
                if int(a["audit_scored_content_in_train_or_val"]) != 0:
                    raise AssertionError("scored-trial content found in training or validation rows")
                np.savez(out_dir / f"g_{r['subject']}_{r['fold']}.npz", commitment=np.array(commitment), **a)
                n += 1
                if n % 20 == 0 or n == len(todo):
                    log(f"TS+LR group {n}/{len(todo)} (total {time.time() - t0:.0f} s)")
    return {"groups_fitted": n, "groups_reused": len(groups) - n, "wall_s": time.time() - t0}


def load_tslr_cells(groups: list[dict], labels: np.ndarray, out_dir: Path, arm_scale: dict | None = None) -> tuple[dict, dict]:
    """{cell: pair records}, diagnostics (aggregate). arm_scale: post-hoc rescaling check only."""
    names = tslr_cell_names()
    recs = {c: [] for c in names}
    diag = {"groups": 0, "aa_max_abs_logit": 0.0, "seconds_per_group_mean": 0.0,
            "cells": {c: {"fits": 0, "fits_frozen_solver_at_iteration_limit": 0, "fits_refined": 0, "refinement_steps_max": 0,
                          "max_gradient_sup_norm_frozen_solver": 0.0, "max_gradient_sup_norm_final": 0.0,
                          "fits_not_converged": 0, "one_step_base_fits": 0, "one_step_base_fits_not_usable": 0} for c in names}}
    for g in groups:
        with np.load(out_dir / f"g_{g['subject']}_{g['fold']}.npz") as z:
            a = {k: z[k] for k in z.files}
        diag["groups"] += 1
        diag["seconds_per_group_mean"] += float(a["seconds"])
        diag["aa_max_abs_logit"] = max(diag["aa_max_abs_logit"], cells.aa_max_abs(g, a["zT_n240"], a["zW_n240"]))
        for c, (suffix, i, placebo) in names.items():
            zT, zW = a[f"zT_{suffix}"][:, i, :], a[f"zW_{suffix}"][:, i, :]
            fd = a[f"fitdiag_{suffix}"][:, i, :]  # columns: tslr.DIAG_COLS
            d = diag["cells"][c]
            d["fits"] += int(fd.shape[0])
            d["fits_frozen_solver_at_iteration_limit"] += int(np.sum(fd[:, 0] >= cfg.TSLR_NEWTON_MAXITER))
            d["fits_refined"] += int(np.sum(fd[:, 2] > 0))
            d["refinement_steps_max"] = max(d["refinement_steps_max"], int(fd[:, 2].max()))
            d["max_gradient_sup_norm_frozen_solver"] = max(d["max_gradient_sup_norm_frozen_solver"], float(fd[:, 1].max()))
            d["max_gradient_sup_norm_final"] = max(d["max_gradient_sup_norm_final"], float(fd[:, 3].max()))
            d["fits_not_converged"] += int(np.sum(fd[:, 3] >= cfg.TSLR_GRAD_TOL))
            ix = cells.arm_index(g) if placebo else cells.ab_index(len(g["pairs"]))
            rr = cells.group_pair_records(g, labels, zT, zW, ix, placebo=placebo, arm_scale=arm_scale)
            nt, base_ok = a[f"nt_{suffix}"][i], float(a[f"nt_grad_{suffix}"][i]) < cfg.TSLR_ONE_STEP_BASE_GRAD_TOL
            d["one_step_base_fits"] += 1
            d["one_step_base_fits_not_usable"] += int(not base_ok)
            for p_idx, r in enumerate(rr):  # one-step prediction columns: pAA, pAB, pBA, pBB (fractions)
                q = nt[p_idx]
                r["nt_d_prob"] = 100.0 * 0.5 * ((q[0] - q[1]) + (q[3] - q[2])) if base_ok else float("nan")
            recs[c] += rr
    diag["seconds_per_group_mean"] /= max(diag["groups"], 1)
    for d in diag["cells"].values():
        d["fraction_not_converged"] = d["fits_not_converged"] / max(d["fits"], 1)
        d["solver"] = "CONVERGED" if d["fraction_not_converged"] <= cfg.TSLR_MAX_NONCONVERGED_FRACTION else "SOLVER_NOT_CONVERGED"
    return recs, diag


# ------------------------------------------------------------------ networks (GPU)
def run_deep_group(model: str, g: dict, X, y01, device, wd: float, epochs: int = cfg.NET_EPOCHS) -> dict:
    """The frozen R7-C6 group composition (rows, pair_of, seeds): with wd = 0 this is the archived fit, recomputed."""
    from . import deep
    train = np.asarray(g["train"], dtype=np.int64)
    rows = np.stack([np.concatenate([train, [a["extra"]]]) for a in g["arms"]]).astype(np.int64)
    pair_of = np.array([a["pair"] for a in g["arms"]], dtype=np.int64)
    return deep.train_logits(model, X, y01, rows, pair_of, [p["seed"] for p in g["pairs"]], g["group_seed"], device,
                             score_idx=np.asarray(g["T"], dtype=np.int64), val_idx=np.asarray(g["val"], dtype=np.int64),
                             epochs=epochs, bs=cfg.NET_BS, lr=cfg.NET_LR, weight_decay=float(wd))


def run_deep(model: str, wd: float, groups: list[dict], X, y01, device, out_dir: Path, commitment: str, log=print,
             wait=None, content_rows=None, epochs: int = cfg.NET_EPOCHS, max_new: int | None = None) -> dict:
    import torch
    out_dir.mkdir(parents=True, exist_ok=True)
    t0, n, per, peak, idle = time.time(), 0, [], 0.0, 0.0
    for i, g in enumerate(groups):
        f = out_dir / f"g_{g['subject']}_{g['fold']}.npz"
        if f.exists():
            with np.load(f) as z:
                if str(z["commitment"]) != commitment:
                    raise RuntimeError("stored network group has a different plan commitment")
            continue
        if max_new is not None and n >= max_new:
            break
        aud = leakage_audit(g, content_rows)
        if not aud["index_level_clean"] or not aud.get("content_level_clean", True):
            raise AssertionError(f"leakage audit failed: {aud}")
        if wait is not None:
            st = wait()
            idle += float(st.get("waited_s", 0.0)) if isinstance(st, dict) else 0.0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        tg = time.time()
        res = run_deep_group(model, g, X, y01, device, wd, epochs)
        if device.type == "cuda":
            torch.cuda.synchronize()
            peak = max(peak, torch.cuda.max_memory_allocated() / 2**30)
        per.append(time.time() - tg)
        np.savez(f, commitment=np.array(commitment), seconds=np.array(per[-1]), **res)
        n += 1
        if n % 12 == 0:
            log(f"{model} {wd_tag(wd)} group {i + 1}/{len(groups)}: {per[-1]:.1f} s (new {n}, total {time.time() - t0:.0f} s, "
                f"peak {peak:.1f} GB)")
    return {"groups_fitted": n, "wall_s": time.time() - t0, "wait_s": idle,
            "seconds_per_group_mean": float(np.mean(per)) if per else None,
            "seconds_per_group_max": float(np.max(per)) if per else None, "gpu_peak_allocated_gb": peak}


def load_deep_cells(model: str, wd: float, groups: list[dict], labels: np.ndarray, out_dir: Path,
                    arm_scale: dict | None = None) -> tuple[dict, dict]:
    recs = {cell_name(model, f"wd={wd:g}", ro): [] for ro in READOUTS}
    diag = {"groups": 0, "aa_max_abs_logit": 0.0, "max_abs_prob_mapping_pp": 0.0, "decision_mismatch_vs_softmax_rule": 0,
            "es_epochs": [], "seconds": []}
    for g in groups:
        with np.load(out_dir / f"g_{g['subject']}_{g['fold']}.npz") as z:
            a = {k: z[k] for k in z.files}
        diag["groups"] += 1
        diag["seconds"].append(float(a["seconds"]))
        diag["aa_max_abs_logit"] = max(diag["aa_max_abs_logit"], cells.aa_max_abs(g, a["z_final_score"], a["z_final_val"],
                                                                                  a["z_es_score"], a["z_es_val"]))
        sT = np.where(labels[np.asarray(g["T"], dtype=np.int64)] == 2, 1.0, -1.0)
        ix = cells.arm_index(g)
        used = sorted({ix[(p, arm)] for p in range(len(g["pairs"])) for arm in ("A", "B")})
        diag["es_epochs"] += [int(e) for e in a["es_epoch"][used]]
        for ro in READOUTS:
            zT, zW, p = a[f"z_{ro}_score"], a[f"z_{ro}_val"], a[f"p_{ro}"]
            m = sT[None, :] * zT
            diag["max_abs_prob_mapping_pp"] = max(diag["max_abs_prob_mapping_pp"],
                                                  float(np.max(np.abs(50.0 * (1.0 + np.tanh(0.5 * m)) - 100.0 * p))))
            diag["decision_mismatch_vs_softmax_rule"] += int(np.sum((m > 0) != (p > 0.5)))
            recs[cell_name(model, f"wd={wd:g}", ro)] += cells.group_pair_records(g, labels, zT, zW, ix, arm_scale=arm_scale)
    e = np.array(diag.pop("es_epochs"))
    sec = np.array(diag.pop("seconds"))
    diag["es_epoch_quartiles"] = [float(q) for q in np.quantile(e, [0.25, 0.5, 0.75])] if e.size else None
    diag["seconds_per_group_mean"] = float(sec.mean()) if sec.size else None
    return recs, diag


def compare_with_archive(model: str, groups: list[dict], out_dir: Path, archive_dir: Path) -> dict:
    """Standard recipe only: the recomputed correct-class probabilities against the archived R7-C6 fits (aggregate)."""
    worst, n, ident, es_same = 0.0, 0, 0, 0
    for g in groups:
        fa = archive_dir / f"{model}_{g['subject']}_{g['fold']}.npz"
        if not fa.exists():
            continue
        with np.load(out_dir / f"g_{g['subject']}_{g['fold']}.npz") as z, np.load(fa) as za:
            d = max(float(np.max(np.abs(z[k] - za[k]))) for k in ("p_final", "p_es"))
            es_same += int(np.array_equal(z["es_epoch"], za["es_epoch"]))
        worst, n, ident = max(worst, d), n + 1, ident + int(d == 0.0)
    return {"groups_compared": n, "groups_bit_identical": ident, "groups_same_early_stopping_epochs": es_same,
            "max_abs_probability_difference_pp": 100.0 * worst,
            "status": "NOT_COMPARED" if n == 0 else "BIT_IDENTICAL" if ident == n else "DIFFERENT"}
