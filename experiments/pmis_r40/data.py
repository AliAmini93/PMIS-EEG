"""Read-only access to the Lee2019 inputs and earlier outputs in the local workspace, and to this workflow's own outputs.

Every input is checked against the historical SHA-256 digest of the R6-C3a / R7-C6 protocols BEFORE it is loaded when the
reader supplied that receipt (experiments.runtime.verify_recorded_input). "Archived" below means the reader's own outputs
of `lee-swap-tslr` (data/r6_c3) and `lee-convnet-comparison` (data/r7_c6), opened read-only and never modified; they
are the original study's archive only if their bytes match a supplied receipt.
"""

from __future__ import annotations

import numpy as np

from . import cells
from . import config as cfg
from . import plan as plan_mod
from . import runners

C6_MODELS = ("EEGNet", "Shallow")


def tslr_dir():
    return cfg.SCRATCH / "tslr"


def deep_dir(model: str, wd: float):
    return cfg.SCRATCH / "deep" / model / runners.wd_tag(wd)


def load_covs() -> np.ndarray:
    plan_mod.verify_input(plan_mod.COVS)
    c = np.load(cfg.archive("r6_c3", plan_mod.COVS), allow_pickle=False)
    if c.shape != (21600, 20, 20) or not np.all(np.isfinite(c)):
        raise RuntimeError("unexpected covariance array")
    return c


def load_eeg() -> np.ndarray:
    plan_mod.verify_input(plan_mod.EEG)
    x = np.load(cfg.archive("r6_c3", plan_mod.EEG), allow_pickle=False)
    if x.dtype != np.float32 or x.shape != (21600, 20, 512) or not np.all(np.isfinite(x)):
        raise RuntimeError("unexpected EEG array")
    return runners.standardise_eeg(x)


def have_all(directory, groups) -> bool:
    return all((directory / f"g_{g['subject']}_{g['fold']}.npz").exists() for g in groups)


def archive_inventory() -> dict:
    """Availability only (file names, counts): no value of any archived outcome is read."""
    gdir = cfg.archive("r7_c6", "groups")
    return {"r7_c6_group_files": {m: len(list(gdir.glob(f"{m}_*.npz"))) for m in C6_MODELS},
            "r7_c6_pair_records": {m: cfg.archive("r7_c6", f"R7_C6_{m}_pair_records_PRIVATE.npz").exists() for m in C6_MODELS},
            "r6_c3a_pair_records": cfg.archive("r6_c3", "R6_C3a_pair_records_PRIVATE.npz").exists(),
            "validation_predictions_or_logits_archived": False}


def stage0_records(plan: dict, labels: np.ndarray, participants) -> dict:
    """Archived predictions of the matched 1,080-pair plan, through the R40 estimator.

    Networks (base 240 + 60, the R7-C6 fits): final and early-stopped read-outs; clean held-out BA from the archived
    whole-run probabilities. TS+LR (R6-C3a exact optimum, base 300, NOT the matched base): the same pairs, no clean BA
    (whole-run predictions were not archived). No validation predictions exist, so calibrated and standardised
    endpoints are not recoverable for any archived cell."""
    keep = set(int(p) for p in participants)
    groups = [g for g in plan["groups"] if int(g["subject"]) in keep]
    pairs = [(g, pr) for g in groups for pr in g["pairs"]]

    def rows_of(path) -> dict:
        with np.load(path) as z:
            rows = {int(k): {f: z[f][i] for f in z.files} for i, k in enumerate(z["k"])}
        for g, pr in pairs:  # every archived row must be the plan's pair: same participant, run, class and placebo sign
            r = rows.get(int(pr["k"]))
            if r is None or (int(r["subject"]), int(r["fold"]), int(r["label"]), int(r["sign"])) != \
                    (int(g["subject"]), int(g["fold"]), int(pr["label"]), int(pr["sign"])):
                raise RuntimeError("archived pair record does not match the frozen plan")
        return rows

    out = {}
    for model in C6_MODELS:
        rows = rows_of(cfg.archive("r7_c6", f"R7_C6_{model}_pair_records_PRIVATE.npz"))
        clean = {}
        for g in groups:
            with np.load(cfg.archive("r7_c6", "groups", f"{model}_{g['subject']}_{g['fold']}.npz")) as z:
                if str(z["commitment"]) != plan["commitment"]:
                    raise RuntimeError("archived group has a different plan commitment")
                P = {"final_": z["p_final"], "es_": z["p_es"]}
            T = np.asarray(g["T"], dtype=np.int64)
            pos = {int(t): i for i, t in enumerate(T.tolist())}
            sT = np.where(labels[T] == 2, 1.0, -1.0)
            ix = cells.arm_index(g)
            for p_idx, pr in enumerate(g["pairs"]):
                m = np.ones(T.size, dtype=bool)
                m[[pos[pr["a"]], pos[pr["b"]]]] = False
                for ro, p in P.items():
                    # correct iff p > 0.5: a signed pseudo-logit with the same sign as (p - 0.5) reuses one BA function
                    z_a, z_b = sT * (p[ix[(p_idx, "A")]] - 0.5), sT * (p[ix[(p_idx, "B")]] - 0.5)
                    clean[(int(pr["k"]), ro)] = 0.5 * (cells.balanced_accuracy(z_a[m], sT[m]) + cells.balanced_accuracy(z_b[m], sT[m]))
        for ro in ("final_", "es_"):
            recs = []
            for g, pr in pairs:
                r = cells.archived_pair_record(rows[int(pr["k"])], ro)
                r["clean_ba"] = clean[(int(pr["k"]), ro)]
                recs.append(r)
            out[runners.cell_name(f"archive:{model}", "wd=0", ro.rstrip("_"))] = recs
    rows = rows_of(cfg.archive("r6_c3", "R6_C3a_pair_records_PRIVATE.npz"))
    recs = []
    for g, pr in pairs:
        q = rows[int(pr["k"])]
        r = cells.archived_pair_record(q, "")
        r["nt_d_prob"] = 100.0 * 0.5 * ((q["nt_pAA"] - q["nt_pAB"]) + (q["nt_pBB"] - q["nt_pBA"]))
        recs.append(r)
    out[runners.cell_name("archive:TSLR", "C=1|n=300")] = recs
    return out
