"""Participant-level aggregation and inference for R40 (the article's rule, plus pre-declared margin tests).

Aggregation is the article's frozen rule, imported unmodified from evaluation.r6_indep_stats.participant_values:
pair value -> mean within (participant, class) -> the two classes weighted equally -> one value per participant.
The participant is the unit of inference; pairs are never treated as independent replicates.

Margin tests use one-sided t bounds over participants at level alpha (config.ALPHA_ONE_SIDED). Each returns one of
    PASS            the interval lies inside the margin (the claim is established at level alpha)
    FAIL_EXCEEDS    the interval lies entirely beyond the margin (the opposite is established at level alpha)
    INCONCLUSIVE    neither
so that a failure to reject zero is never read as equivalence, and a failure to show equivalence is never read as a
demonstrated excess. An undefined endpoint (NaN) excludes that pair from that endpoint only; exclusions are counted.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats

from evaluation.r6_indep_stats import participant_values as _frozen_participant_values

PASS, FAIL, INCONCLUSIVE, NOT_EVALUABLE = "PASS", "FAIL_EXCEEDS", "INCONCLUSIVE", "NOT_EVALUABLE"


def participant_values(participant, label, value) -> dict:
    """Class-balanced participant values over the pairs with a defined (finite) value."""
    participant, label = np.asarray(participant), np.asarray(label)
    value = np.asarray(value, dtype=np.float64)
    ok = np.isfinite(value)
    if not ok.any():
        return {}
    return _frozen_participant_values(participant[ok], label[ok], value[ok])


def summary_from_values(v, alpha_one_sided: float | None = None) -> dict:
    v = np.asarray(list(v), dtype=np.float64)
    out = {"n_participants": int(v.size)}
    if v.size < 2:
        return out
    mean, sd = float(v.mean()), float(v.std(ddof=1))
    se = sd / math.sqrt(v.size)
    q = float(stats.t.ppf(0.975, v.size - 1))
    out.update({"mean": mean, "ci95": [mean - q * se, mean + q * se], "sd_between_participants": sd, "se": se,
                "n_positive": int((v > 0).sum()), "n_negative": int((v < 0).sum()), "n_zero": int((v == 0).sum())})
    if alpha_one_sided is not None:
        qa = float(stats.t.ppf(1.0 - alpha_one_sided, v.size - 1))
        out.update({"alpha_one_sided": alpha_one_sided, "lower_one_sided": mean - qa * se, "upper_one_sided": mean + qa * se})
    return out


def summarise(participant, label, value, alpha_one_sided: float | None = None) -> dict:
    value = np.asarray(value, dtype=np.float64)
    pv = participant_values(participant, label, value)
    out = summary_from_values(pv.values(), alpha_one_sided)
    out.update({"n_pairs": int(value.size), "n_pairs_undefined_excluded": int((~np.isfinite(value)).sum()),
                "n_participants_total": int(np.unique(np.asarray(participant)).size)})
    return out


def paired_difference(pv_x: dict, pv_y: dict) -> np.ndarray:
    """x - y over the participants present in both cells (paired by participant)."""
    keys = sorted(set(pv_x) & set(pv_y))
    return np.array([pv_x[k] - pv_y[k] for k in keys], dtype=np.float64)


def _bounds(v, alpha):
    s = summary_from_values(v, alpha)
    if "mean" not in s:
        return None
    return s["lower_one_sided"], s["upper_one_sided"], s


def equivalence_test(v, lo: float, hi: float, alpha: float) -> dict:
    """Two one-sided tests: PASS iff lower bound > lo and upper bound < hi (both at level alpha)."""
    b = _bounds(v, alpha)
    if b is None:
        return {"status": NOT_EVALUABLE, "margin": [lo, hi]}
    low, up, s = b
    status = PASS if (low > lo and up < hi) else FAIL if (low >= hi or up <= lo) else INCONCLUSIVE
    return {"status": status, "margin": [lo, hi], "mean": s["mean"], "lower_one_sided": low, "upper_one_sided": up,
            "alpha_one_sided": alpha, "n_participants": s["n_participants"]}


def upper_margin_test(v, margin: float, alpha: float) -> dict:
    """PASS iff the one-sided upper bound is below the margin; FAIL_EXCEEDS iff the one-sided lower bound is above it."""
    b = _bounds(v, alpha)
    if b is None:
        return {"status": NOT_EVALUABLE, "margin": margin}
    low, up, s = b
    status = PASS if up < margin else FAIL if low > margin else INCONCLUSIVE
    return {"status": status, "margin": margin, "mean": s["mean"], "lower_one_sided": low, "upper_one_sided": up,
            "alpha_one_sided": alpha, "n_participants": s["n_participants"]}


def noninferiority_test(diff, margin: float, alpha: float) -> dict:
    """diff = candidate - standard (higher is better). PASS iff the one-sided lower bound is above -margin."""
    b = _bounds(diff, alpha)
    if b is None:
        return {"status": NOT_EVALUABLE, "margin": -margin}
    low, up, s = b
    status = PASS if low > -margin else FAIL if up < -margin else INCONCLUSIVE
    return {"status": status, "margin": -margin, "mean": s["mean"], "lower_one_sided": low, "upper_one_sided": up,
            "alpha_one_sided": alpha, "n_participants": s["n_participants"]}


def gate(criteria: dict) -> str:
    """Intersection-union gate: ESTABLISHED iff every criterion passes; REJECTED iff any is beyond its margin."""
    st = [c["status"] for c in criteria.values()]
    if any(s == FAIL for s in st):
        return "REJECTED"
    if any(s == NOT_EVALUABLE for s in st):
        return "NOT_EVALUABLE"
    if all(s == PASS for s in st):
        return "ESTABLISHED"
    return "INCONCLUSIVE"
