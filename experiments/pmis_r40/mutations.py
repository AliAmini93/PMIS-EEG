"""Deliberately wrong estimators (perturbations). The known-truth checks must detect every one of them.

Each mutant maps an arm record (see experiments.pmis_r40.estimator) to an endpoint dict, exactly like the correct estimator, but
contains one realistic defect. They exist to show that the known-truth cases have teeth, and that a sign-randomised
placebo, whose expectation is zero for any pipeline, does not.
"""

from __future__ import annotations

import numpy as np

from . import calibration as cal
from . import estimator as est

PROB_KEYS = ("d_prob", "abs_prob", "d_cal", "abs_cal")


def correct(rec: dict) -> dict:
    return est.endpoints_of(rec)


def arm_sign_flip(rec: dict) -> dict:
    """Own-copy and partner-copy arms exchanged (the contrast is computed as partner minus own)."""
    r = dict(rec, mAA=rec["mAB"], mAB=rec["mAA"], mBA=rec["mBB"], mBB=rec["mBA"], valA=rec.get("valB"), valB=rec.get("valA"))
    return est.endpoints_of(r)


def swapped_class_sign(rec: dict) -> dict:
    """Margin taken for the WRONG class (labels swapped when the correct-class probability is read)."""
    r = dict(rec, mAA=-rec["mAA"], mAB=-rec["mAB"], mBA=-rec["mBA"], mBB=-rec["mBB"])
    if rec.get("s_val") is not None:
        r["s_val"] = -np.asarray(rec["s_val"])
    return est.endpoints_of(r)


def one_arm_only(rec: dict) -> dict:
    """Only arm A is ever fitted; its predictions are reused as arm B."""
    return est.endpoints_of(dict(rec, mAB=rec["mAA"], mBB=rec["mBA"], valB=rec.get("valA")))


def unit_error(rec: dict) -> dict:
    """Probabilities left as fractions (the factor 100 is missing)."""
    e = est.endpoints_of(rec)
    return dict(e, **{k: e[k] / 100.0 for k in PROB_KEYS})


def one_direction(rec: dict) -> dict:
    """The second direction (trial b) is dropped but the result is still halved."""
    return est.endpoints_of(dict(rec, mBB=rec["mBA"]))


def test_set_calibration(rec: dict) -> dict:
    """Temperature fitted on the SCORED trials instead of the clean validation set (a leak)."""
    e = est.endpoints_of(rec)
    bA, _ = cal.fit_beta(np.array([rec["mAA"], rec["mBA"]]))
    bB, _ = cal.fit_beta(np.array([rec["mAB"], rec["mBB"]]))
    q = {"AA": est.prob_points(bA * rec["mAA"]), "BA": est.prob_points(bA * rec["mBA"]),
         "AB": est.prob_points(bB * rec["mAB"]), "BB": est.prob_points(bB * rec["mBB"])}
    return dict(e, d_cal=0.5 * ((q["AA"] - q["AB"]) + (q["BB"] - q["BA"])),
                abs_cal=0.5 * (abs(q["AA"] - q["AB"]) + abs(q["BB"] - q["BA"])))


def additive_bias(rec: dict, delta: float = 5.0) -> dict:
    """A constant bias of +delta probability points on every contrast."""
    e = est.endpoints_of(rec)
    return dict(e, d_prob=e["d_prob"] + delta, d_cal=e["d_cal"] + delta)


MUTANTS = {"arm_sign_flip": arm_sign_flip, "swapped_class_sign": swapped_class_sign, "one_arm_only": one_arm_only,
           "unit_error_fraction_not_points": unit_error, "one_direction_only": one_direction,
           "temperature_fitted_on_scored_trials": test_set_calibration, "additive_bias_5pp": additive_bias}


def placebo_under(mutant, sign: int, rec_placebo: dict) -> dict:
    """The mutant applied to the placebo arms (C as "own", E as "partner"), then multiplied by the random sign."""
    e = mutant(rec_placebo)
    return {k: sign * e[k] for k in ("d_prob", "d_cal", "ba") if k in e}
