"""The R40 identity-swap estimator: every endpoint of one matched pair from the two arms' logits.

ONE implementation serves the synthetic known-truth cases, the archived Lee2019 predictions and the new matched-base
Lee2019 fits. Its input is an *arm record* for a pair (a, b) of same-class scored trials:

    mAA  true-class margin of trial a under arm A (decoder fitted on S + a')      [own copy]
    mAB  true-class margin of trial a under arm B (decoder fitted on S + b')      [partner copy]
    mBA  true-class margin of trial b under arm A                                  [partner copy]
    mBB  true-class margin of trial b under arm B                                  [own copy]
    valA, valB   decision logits of each arm's decoder on the clean validation set W (or None)
    s_val        +1 / -1 true-class sign of every validation trial (or None)

The naming follows the article's frozen code: XY = "trial X scored with the copy of Y in training". The true-class margin is
m = s z with z the decision logit (log-odds of the positive class; for a two-logit network z = l_1 - l_0) and s = +1 if
the trial's class is the positive one, else -1. The correct-class probability in probability points is p = 100 sigmoid(m),
which is exactly the article's quantity (the factor 100 is applied once, here).

Endpoints (all per pair; "signed" contrasts are own-copy minus partner-copy, averaged over the two directions):

    d_prob        the article's identity-swap effect d, probability points (unchanged definition)
    d_logit       raw logit-margin contrast, nats (NOT scale-free; reported to show that it is not)
    d_cal         d on clean-validation temperature-calibrated probabilities, arm-specific temperature (primary)
    d_cal_common  the same with one temperature per pair fitted on both arms' validation margins (sensitivity)
    d_cal_narrow  d_cal with each inverse temperature clipped to the narrow range BETA_BOUNDS_NARROW (sensitivity;
                  for a convex objective the optimum on a sub-interval is the clipped optimum)
    d_std         standardised margin contrast, each arm's margin divided by that arm's validation SD of z (primary)
    d_std_shared  raw logit contrast divided by the pair's pooled validation SD (sensitivity)
    ba            signed decision contrast in BA points: 100 * 1/2[(cAA - cAB) + (cBB - cBA)], c = 1[m > 0]
    gain          % of the pair's scored trials that are incorrect with the partner copy and correct with their own
    loss          % that are correct with the partner copy and incorrect with their own
    disagree      gain + loss: absolute prediction-disagreement rate, % (ba = gain - loss, so ba alone can cancel)
    abs_prob, abs_cal, abs_std, abs_logit   mean absolute own-vs-partner change on the two scored trials
    partner_prob, partner_acc               context: the partner-copy arm's probability (points) and accuracy (%)

A decision is "correct" iff m > 0, i.e. p > 50, the article's convention; a tie (m = 0) counts as incorrect in both arms.
"""

from __future__ import annotations

import math

import numpy as np

from . import calibration as cal
from .config import BETA_BOUNDS_NARROW

SIGNED = ("d_prob", "d_logit", "d_cal", "d_cal_common", "d_cal_narrow", "d_std", "d_std_shared", "ba")
ABSOLUTE = ("disagree", "abs_prob", "abs_cal", "abs_cal_narrow", "abs_std", "abs_logit")
CONTEXT = ("partner_prob", "partner_acc", "own_prob", "own_acc")
ENDPOINTS = SIGNED + ("gain", "loss") + ABSOLUTE + CONTEXT
NAN = float("nan")


def prob_points(m) -> float:
    """Correct-class probability in probability points from a true-class margin (stable for any finite or infinite m)."""
    return 50.0 * (1.0 + math.tanh(0.5 * float(m)))


def margin_from_probability(p01) -> float:
    """True-class margin implied by an archived correct-class probability in [0, 1]; +-inf if the stored value saturates."""
    p = float(p01)
    if not 0.0 <= p <= 1.0:
        raise ValueError("probability outside [0, 1]")
    if p == 0.0:
        return -math.inf
    if p == 1.0:
        return math.inf
    return math.log(p) - math.log1p(-p)


def _swap(xAA, xAB, xBA, xBB) -> float:
    return 0.5 * ((xAA - xAB) + (xBB - xBA))


def _absolute(xAA, xAB, xBA, xBB) -> float:
    return 0.5 * (abs(xAA - xAB) + abs(xBB - xBA))


def pair_endpoints(mAA, mAB, mBA, mBB, valA=None, valB=None, s_val=None, p_points=None) -> dict:
    """All endpoints of one pair. `p_points` (optional dict AA/AB/BA/BB in probability points) is used for the
    probability-scale endpoints when only archived probabilities exist; otherwise p = 100 sigmoid(m)."""
    m = {"AA": float(mAA), "AB": float(mAB), "BA": float(mBA), "BB": float(mBB)}
    if any(math.isnan(v) for v in m.values()):
        raise ValueError("NaN margin")
    p = {k: prob_points(v) for k, v in m.items()} if p_points is None else {k: float(p_points[k]) for k in m}
    c = {k: 1.0 if v > 0.0 else 0.0 for k, v in m.items()}
    out = {"d_prob": _swap(p["AA"], p["AB"], p["BA"], p["BB"]),
           "abs_prob": _absolute(p["AA"], p["AB"], p["BA"], p["BB"]),
           "ba": 100.0 * _swap(c["AA"], c["AB"], c["BA"], c["BB"]),
           "gain": 50.0 * ((c["AA"] > c["AB"]) + (c["BB"] > c["BA"])),
           "loss": 50.0 * ((c["AA"] < c["AB"]) + (c["BB"] < c["BA"])),
           "partner_prob": 0.5 * (p["AB"] + p["BA"]), "own_prob": 0.5 * (p["AA"] + p["BB"]),
           "partner_acc": 50.0 * (c["AB"] + c["BA"]), "own_acc": 50.0 * (c["AA"] + c["BB"])}
    out["disagree"] = out["gain"] + out["loss"]
    finite = all(math.isfinite(v) for v in m.values())
    out["margins_finite"] = finite
    out["d_logit"] = _swap(m["AA"], m["AB"], m["BA"], m["BB"]) if finite else NAN
    out["abs_logit"] = _absolute(m["AA"], m["AB"], m["BA"], m["BB"]) if finite else NAN
    for k in ("d_cal", "d_cal_common", "d_cal_narrow", "d_std", "d_std_shared", "abs_cal", "abs_cal_narrow", "abs_std",
              "beta_A", "beta_B", "beta_common", "scale_A", "scale_B"):
        out[k] = NAN
    out.update({"cal_status_A": "no_validation", "cal_status_B": "no_validation", "cal_status_common": "no_validation",
                "cal_identified": False, "cal_identified_narrow": False, "std_defined": False})
    if valA is None or valB is None or s_val is None or not finite:
        return out
    zA, zB = np.asarray(valA, dtype=np.float64).ravel(), np.asarray(valB, dtype=np.float64).ravel()
    s = np.asarray(s_val, dtype=np.float64).ravel()
    if zA.shape != s.shape or zB.shape != s.shape or not np.all(np.abs(s) == 1.0):
        raise ValueError("validation logits and signs do not match")
    bA, stA = cal.fit_beta(s * zA)
    bB, stB = cal.fit_beta(s * zB)
    bC, stC = cal.fit_beta(np.concatenate([s * zA, s * zB]))
    q = {"AA": prob_points(bA * m["AA"]), "BA": prob_points(bA * m["BA"]),
         "AB": prob_points(bB * m["AB"]), "BB": prob_points(bB * m["BB"])}
    qc = {k: prob_points(bC * v) for k, v in m.items()}
    lo, hi = BETA_BOUNDS_NARROW
    nA, nB = min(max(bA, lo), hi), min(max(bB, lo), hi)
    qn = {"AA": prob_points(nA * m["AA"]), "BA": prob_points(nA * m["BA"]),
          "AB": prob_points(nB * m["AB"]), "BB": prob_points(nB * m["BB"])}
    out.update({"beta_A": bA, "beta_B": bB, "beta_common": bC, "cal_status_A": stA, "cal_status_B": stB,
                "cal_status_common": stC, "cal_identified": stA == cal.INTERIOR and stB == cal.INTERIOR,
                "cal_identified_narrow": (stA == cal.INTERIOR and stB == cal.INTERIOR and lo < bA < hi and lo < bB < hi),
                "d_cal_narrow": _swap(qn["AA"], qn["AB"], qn["BA"], qn["BB"]),
                "abs_cal_narrow": _absolute(qn["AA"], qn["AB"], qn["BA"], qn["BB"]),
                "d_cal": _swap(q["AA"], q["AB"], q["BA"], q["BB"]), "abs_cal": _absolute(q["AA"], q["AB"], q["BA"], q["BB"]),
                "d_cal_common": _swap(qc["AA"], qc["AB"], qc["BA"], qc["BB"])})
    sA, sB = cal.scale_sd(zA), cal.scale_sd(zB)
    out.update({"scale_A": sA, "scale_B": sB})
    if math.isfinite(sA) and math.isfinite(sB):
        u = {"AA": m["AA"] / sA, "BA": m["BA"] / sA, "AB": m["AB"] / sB, "BB": m["BB"] / sB}
        out.update({"std_defined": True, "d_std": _swap(u["AA"], u["AB"], u["BA"], u["BB"]),
                    "abs_std": _absolute(u["AA"], u["AB"], u["BA"], u["BB"]),
                    "d_std_shared": out["d_logit"] / math.sqrt(0.5 * (sA * sA + sB * sB))})
    return out


def placebo_endpoints(sign: int, mAC, mAE, mBC, mBE, valC=None, valE=None, s_val=None, p_points=None) -> dict:
    """Placebo swap: copies of two non-test training trials c and e exchanged while a and b are scored (the article's d^0).

    The signed endpoints are multiplied by the pre-drawn random sign, so their expectation is zero for ANY pipeline:
    they calibrate noise and cannot detect bias. The absolute endpoints do not depend on the sign and give the
    no-exposure floor of one-row perturbations (same rows, |S| distinct trials instead of |S| + 1)."""
    if sign not in (-1, 1):
        raise ValueError("placebo sign must be +-1")
    pp = None if p_points is None else {"AA": p_points["AC"], "AB": p_points["AE"], "BA": p_points["BC"], "BB": p_points["BE"]}
    out = pair_endpoints(mAC, mAE, mBC, mBE, valC, valE, s_val, pp)
    for k in SIGNED:
        out[k] = sign * out[k]
    if sign == -1:
        out["gain"], out["loss"] = out["loss"], out["gain"]
    return out


def rescaled(rec: dict, c_A: float, c_B: float) -> dict:
    """Exact positive rescaling of every logit of arm A by c_A and of arm B by c_B (scored trials and validation)."""
    if not (c_A > 0 and c_B > 0):
        raise ValueError("rescaling factors must be positive")
    out = dict(rec)
    out.update({"mAA": rec["mAA"] * c_A, "mBA": rec["mBA"] * c_A, "mAB": rec["mAB"] * c_B, "mBB": rec["mBB"] * c_B,
                "valA": None if rec.get("valA") is None else np.asarray(rec["valA"], dtype=np.float64) * c_A,
                "valB": None if rec.get("valB") is None else np.asarray(rec["valB"], dtype=np.float64) * c_B})
    out.pop("p_points", None)
    return out


def endpoints_of(rec: dict) -> dict:
    return pair_endpoints(rec["mAA"], rec["mAB"], rec["mBA"], rec["mBB"], rec.get("valA"), rec.get("valB"),
                          rec.get("s_val"), rec.get("p_points"))
