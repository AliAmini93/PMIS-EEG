"""Cell records: from stored arm logits (or archived probabilities) to pair-level endpoints, through ONE estimator.

A *cell* is one pipeline setting and read-out (for example TS+LR at C = 1 on the 240-trial base, or EEGNet with weight
decay 10 read out at the minimum-validation-loss epoch). For every pair of a cell this module builds the arm record and
calls experiments.pmis_r40.estimator; nothing here re-implements an endpoint. Pair records hold private values and stay in memory or
in git-ignored scratch; only experiments.pmis_r40.report turns them into cohort aggregates.

Clean held-out balanced accuracy of a pair's two decoders (a quality check, never an outcome that is regressed on
anything): the class-balanced accuracy on the scored trials of the held-out run other than a and b, averaged over arm A
and arm B. Those trials are never in either arm's training or validation set.
"""

from __future__ import annotations

import numpy as np

from . import estimator as est

PLACEBO_KEYS = ("d_prob", "d_cal", "d_std", "d_logit", "ba", "disagree", "abs_prob", "abs_cal", "abs_std")
RECORD_KEYS = est.ENDPOINTS + ("clean_ba", "beta_A", "beta_B", "scale_A", "scale_B")
FLAG_KEYS = ("cal_identified", "cal_identified_narrow", "std_defined", "margins_finite")


def balanced_accuracy(z: np.ndarray, s: np.ndarray) -> float:
    """Class-balanced accuracy in %, decision = sign of the decision logit, correct iff s z > 0."""
    ok = (s * z) > 0.0
    return 100.0 * 0.5 * (ok[s > 0].mean() + ok[s < 0].mean())


def group_pair_records(g: dict, labels: np.ndarray, zT: np.ndarray, zW: np.ndarray | None, index: dict,
                       placebo: bool = True, arm_scale: dict | None = None) -> list[dict]:
    """Pair records of one participant x held-out run for one cell.

    zT: (n_arms, |T|) decision logits (log-odds of label 2) on g["T"]; zW: (n_arms, |W|) on g["val"], or None.
    index: {(pair index, arm name): row of zT / zW}. arm_scale: optional {arm name: positive factor} applied to every
    logit of that arm (the post-hoc rescaling check; identity when None)."""
    T = np.asarray(g["T"], dtype=np.int64)
    pos = {int(t): i for i, t in enumerate(T.tolist())}
    sT = np.where(labels[T] == 2, 1.0, -1.0)
    sW = None if zW is None else np.where(labels[np.asarray(g["val"], dtype=np.int64)] == 2, 1.0, -1.0)
    f = (lambda arm: 1.0) if arm_scale is None else (lambda arm: float(arm_scale[arm]))
    recs = []
    for p_idx, pr in enumerate(g["pairs"]):
        s = 1.0 if int(pr["label"]) == 2 else -1.0
        ia, ib = pos[int(pr["a"])], pos[int(pr["b"])]
        if labels[pr["a"]] != pr["label"] or labels[pr["b"]] != pr["label"]:
            raise AssertionError("pair label mismatch")
        A, B = index[(p_idx, "A")], index[(p_idx, "B")]
        zA, zB = zT[A] * f("A"), zT[B] * f("B")
        vA = None if zW is None else zW[A] * f("A")
        vB = None if zW is None else zW[B] * f("B")
        e = est.pair_endpoints(s * zA[ia], s * zB[ia], s * zA[ib], s * zB[ib], vA, vB, sW)
        keep = np.ones(T.size, dtype=bool)
        keep[[ia, ib]] = False
        r = {"subject": int(g["subject"]), "fold": int(g["fold"]), "k": int(pr["k"]), "label": int(pr["label"]),
             "clean_ba": 0.5 * (balanced_accuracy(zA[keep], sT[keep]) + balanced_accuracy(zB[keep], sT[keep]))}
        r.update({k: e[k] for k in est.ENDPOINTS + ("beta_A", "beta_B", "scale_A", "scale_B") + FLAG_KEYS})
        if placebo:
            Cc, E = index[(p_idx, "C")], index[(p_idx, "E")]
            zC, zE = zT[Cc] * f("C"), zT[E] * f("E")
            vC = None if zW is None else zW[Cc] * f("C")
            vE = None if zW is None else zW[E] * f("E")
            pe = est.placebo_endpoints(int(pr["sign"]), s * zC[ia], s * zE[ia], s * zC[ib], s * zE[ib], vC, vE, sW)
            r.update({f"plc_{k}": pe[k] for k in PLACEBO_KEYS})
        recs.append(r)
    return recs


def arm_index(g: dict) -> dict:
    """{(pair, arm): row} for the frozen R7-C6 arm list (A, B, C, E per pair, then one A/A repeat of pair 0)."""
    return {(a["pair"], a["arm"]): m for m, a in enumerate(g["arms"])}


def ab_index(n_pairs: int) -> dict:
    """{(pair, arm): row} for arrays that hold only A and B per pair (the n-ladder cells)."""
    out = {}
    for p in range(n_pairs):
        out[(p, "A")], out[(p, "B")] = 2 * p, 2 * p + 1
    return out


def aa_max_abs(g: dict, *arrays: np.ndarray) -> float:
    """Largest absolute difference between the A/A repeat and arm A of pair 0 (0.0 = bit-identical repeated fit)."""
    ix = arm_index(g)
    return float(max(np.max(np.abs(a[ix[(0, "AA")]] - a[ix[(0, "A")]])) for a in arrays))


def archived_pair_record(r: dict, readout: str = "") -> dict:
    """Endpoints of one archived pair from stored correct-class probabilities (fractions). No validation predictions
    exist in the archive, so the calibrated and standardised endpoints are undefined (NaN) by construction."""
    p = {k: float(r[f"{readout}p{k}"]) for k in ("AA", "AB", "BA", "BB")}
    m = {k: est.margin_from_probability(v) for k, v in p.items()}
    e = est.pair_endpoints(m["AA"], m["AB"], m["BA"], m["BB"], p_points={k: 100.0 * v for k, v in p.items()})
    out = {"subject": int(r["subject"]), "fold": int(r["fold"]), "k": int(r["k"]), "label": int(r["label"])}
    out.update({k: e[k] for k in est.ENDPOINTS + FLAG_KEYS})
    q = {k: float(r[f"{readout}p{k}"]) for k in ("AC", "AE", "BC", "BE")}
    mq = {k: est.margin_from_probability(v) for k, v in q.items()}
    pe = est.placebo_endpoints(int(r["sign"]), mq["AC"], mq["AE"], mq["BC"], mq["BE"],
                               p_points={k: 100.0 * v for k, v in q.items()})
    out.update({f"plc_{k}": pe[k] for k in PLACEBO_KEYS})
    return out
