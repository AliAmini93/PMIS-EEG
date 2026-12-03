"""Cohort-level aggregates, the development selection rule and the low-response gate (all frozen at protocol lock 1).

Everything returned by this module is a cohort-level aggregate (means, intervals, counts, fractions, medians over pairs).
No participant-level value, identifier or per-pair value leaves it.
"""

from __future__ import annotations

import numpy as np

from . import aggregate as agg
from . import config as cfg
from . import estimator as est
from .cells import FLAG_KEYS, PLACEBO_KEYS

MAIN_KEYS = est.SIGNED + ("gain", "loss") + est.ABSOLUTE + est.CONTEXT + ("clean_ba",)


def _col(recs, key):
    return np.array([r.get(key, np.nan) for r in recs], dtype=np.float64)


def _ids(recs):
    return np.array([r["subject"] for r in recs]), np.array([r["label"] for r in recs])


def pv(recs, key) -> dict:
    subj, lab = _ids(recs)
    return agg.participant_values(subj, lab, _col(recs, key))


def restrict(recs, participants) -> list[dict]:
    keep = set(int(p) for p in participants)
    return [r for r in recs if int(r["subject"]) in keep]


def calibration_status(recs, key: str = "cal_identified") -> dict:
    flags = np.array([bool(r.get(key, False)) for r in recs])
    # count / size, not 1 - mean: 1 - 342/360 is 0.0500000000000000444 in floating point, which wrongly failed the
    # protocol's "at most 5 %" rule at exactly 5 % (amendment 1)
    frac = float(np.count_nonzero(~flags) / flags.size) if flags.size else float("nan")
    return {"fraction_pairs_not_identified": frac, "max_allowed": cfg.CAL_BOUND_HIT_MAX_FRACTION,
            "status": "IDENTIFIED" if flags.size and frac <= cfg.CAL_BOUND_HIT_MAX_FRACTION else "NOT_IDENTIFIED"}


def cell_summary(recs: list[dict], standard: list[dict] | None = None, alpha: float | None = None) -> dict:
    """Aggregate description of one cell. `standard`: the same pipeline's standard cell on the same participants."""
    subj, lab = _ids(recs)
    out = {"n_pairs": len(recs), "n_participants": int(np.unique(subj).size),
           "endpoints": {k: agg.summarise(subj, lab, _col(recs, k), alpha) for k in MAIN_KEYS},
           "placebo": {k: agg.summarise(subj, lab, _col(recs, f"plc_{k}"), alpha) for k in PLACEBO_KEYS
                       if any(f"plc_{k}" in r for r in recs)},
           "flags_fraction_of_pairs": {k: float(np.mean([bool(r.get(k, False)) for r in recs])) for k in FLAG_KEYS}}
    has_val = any(np.isfinite(r.get("beta_A", np.nan)) for r in recs)
    if has_val:
        b = np.concatenate([_col(recs, "beta_A"), _col(recs, "beta_B")])
        sc = np.concatenate([_col(recs, "scale_A"), _col(recs, "scale_B")])
        out["calibration"] = {"primary_bounds_inverse_temperature": list(cfg.BETA_BOUNDS), **calibration_status(recs),
                              "narrow_bounds_inverse_temperature": list(cfg.BETA_BOUNDS_NARROW),
                              "narrow": calibration_status(recs, "cal_identified_narrow"),
                              "inverse_temperature_quartiles_over_fits": [float(q) for q in np.nanquantile(b, [0.25, 0.5, 0.75])],
                              "validation_logit_sd_quartiles_over_fits": [float(q) for q in np.nanquantile(sc, [0.25, 0.5, 0.75])]}
    else:
        out["calibration"] = {"status": "NOT_RECOVERABLE", "reason": "no clean-validation predictions for this cell"}
    if standard is not None:
        diff = agg.paired_difference(pv(recs, "clean_ba"), pv(standard, "clean_ba"))
        out["clean_ba_minus_standard"] = agg.summary_from_values(diff, alpha)
    return out


def low_response_gate(cand: list[dict], standard: list[dict], alpha: float = cfg.ALPHA_ONE_SIDED) -> dict:
    """Low-response gate for one pipeline's locked candidate on the sealed confirmation participants."""
    v = lambda key: list(pv(cand, key).values())  # noqa: E731
    cal = calibration_status(cand)
    crit = {
        "calibrated_signed_d_within_margin": agg.equivalence_test(v("d_cal"), -cfg.MARGIN_CAL_SIGNED_PP,
                                                                  cfg.MARGIN_CAL_SIGNED_PP, alpha),
        "signed_ba_contrast_within_margin": agg.equivalence_test(v("ba"), -cfg.MARGIN_BA_SIGNED, cfg.MARGIN_BA_SIGNED, alpha),
        "absolute_disagreement_below_margin": agg.upper_margin_test(v("disagree"), cfg.MARGIN_DISAGREE_PCT, alpha),
        "calibrated_absolute_response_below_margin": agg.upper_margin_test(v("abs_cal"), cfg.MARGIN_CAL_ABS_PP, alpha),
        "clean_ba_noninferior_to_standard": agg.noninferiority_test(
            agg.paired_difference(pv(cand, "clean_ba"), pv(standard, "clean_ba")), cfg.NI_CLEAN_BA, alpha),
        "calibration_identified": {"fraction_pairs_not_identified": cal["fraction_pairs_not_identified"],
                                   "max_allowed": cal["max_allowed"], "calibration": cal["status"],
                                   "status": agg.PASS if cal["status"] == "IDENTIFIED" else agg.NOT_EVALUABLE},
    }
    floor = {f"{k}_minus_no_exposure_floor": agg.summary_from_values(agg.paired_difference(pv(cand, k), pv(cand, f"plc_{k}")), alpha)
             for k in ("disagree", "abs_cal", "abs_prob") if any(f"plc_{k}" in r for r in cand)}
    return {"alpha_one_sided_per_criterion": alpha, "criteria": crit, "gate": agg.gate(crit),
            "descriptive_not_gating": {"excess_over_no_exposure_floor": floor,
                                       "note": "absolute response minus the same endpoint of the placebo arms (one extra copy of a "
                                               "training trial, no scored trial exposed), paired by participant: separates instability "
                                               "of the refit from a response to the trial's own copy; it does not enter the gate"}}


def dev_select(candidates: dict[str, list[dict]], standard: list[dict]) -> dict:
    """Development-only choice of ONE candidate per pipeline (no test, no interval, point estimates on the 18 dev
    participants): among candidates whose mean clean-BA difference from the standard cell is at least -NI_CLEAN_BA and
    whose calibration is identified, the one with the smallest mean absolute prediction-disagreement rate; ties by the
    smaller mean calibrated absolute response, then by the declared order."""
    rows, order = {}, list(candidates)
    for name, recs in candidates.items():
        d_ba = agg.paired_difference(pv(recs, "clean_ba"), pv(standard, "clean_ba"))
        cal = calibration_status(recs)
        rows[name] = {"n_participants": int(d_ba.size),
                      "mean_clean_ba_minus_standard": float(d_ba.mean()) if d_ba.size else float("nan"),
                      "mean_abs_disagreement_pct": float(np.mean(list(pv(recs, "disagree").values()))),
                      "mean_calibrated_abs_response_pp": float(np.nanmean(list(pv(recs, "abs_cal").values()) or [np.nan])),
                      "mean_calibrated_signed_d_pp": float(np.nanmean(list(pv(recs, "d_cal").values()) or [np.nan])),
                      "mean_signed_ba_contrast": float(np.mean(list(pv(recs, "ba").values()))),
                      "calibration": cal["status"]}
        rows[name]["eligible"] = bool(rows[name]["mean_clean_ba_minus_standard"] >= -cfg.NI_CLEAN_BA
                                      and cal["status"] == "IDENTIFIED")
    elig = [n for n in order if rows[n]["eligible"]]
    chosen = min(elig, key=lambda n: (rows[n]["mean_abs_disagreement_pct"], rows[n]["mean_calibrated_abs_response_pp"],
                                      order.index(n))) if elig else None
    return {"rule": "min mean absolute disagreement among eligible (clean-BA difference >= -%.1f and calibration identified); "
                    "ties: calibrated absolute response, then declared order" % cfg.NI_CLEAN_BA,
            "declared_order": order, "candidates": rows, "selected": chosen,
            "status": "SELECTED" if chosen else "NO_ELIGIBLE_CANDIDATE"}


def one_step_agreement(recs: list[dict]) -> dict:
    """Supplementary mechanism check for TS+LR: fixed-reference one-Newton-step prediction against the exact refit."""
    ok = [r for r in recs if np.isfinite(r.get("nt_d_prob", np.nan))]
    if len(ok) < 3:
        return {"status": "NOT_AVAILABLE"}
    subj, lab = _ids(ok)
    d, nt = _col(ok, "d_prob"), _col(ok, "nt_d_prob")
    exact, pred = agg.summarise(subj, lab, d), agg.summarise(subj, lab, nt)
    ratio = pred["mean"] / exact["mean"] if exact.get("mean") else float("nan")
    r = float(np.corrcoef(d, nt)[0, 1])
    return {"exact": exact, "one_step_prediction": pred, "ratio_prediction_to_exact": ratio, "pair_pearson_r": r,
            "descriptive_band": {"ratio_in": list(cfg.ONE_STEP_RATIO), "pair_r_at_least": cfg.ONE_STEP_R},
            "inside_band": bool(cfg.ONE_STEP_RATIO[0] <= ratio <= cfg.ONE_STEP_RATIO[1] and r >= cfg.ONE_STEP_R),
            "note": "approximation with its own error (linearisation, reference held fixed); descriptive, not a gate"}


def compare_cells(a: list[dict], b: list[dict], keys=("d_prob", "d_cal", "d_std", "ba", "disagree", "abs_cal", "clean_ba"),
                  alpha: float | None = None) -> dict:
    """Paired participant-level difference a - b for each endpoint (descriptive)."""
    return {k: agg.summary_from_values(agg.paired_difference(pv(a, k), pv(b, k)), alpha) for k in keys}


def rescale_report(base: list[dict], scaled: dict[str, list[dict]]) -> dict:
    """Post-hoc positive logit rescaling on the SAME predictions: largest pair-level change of each endpoint."""
    exact = ("ba", "gain", "loss", "disagree", "clean_ba", "partner_acc", "own_acc")
    cont = ("d_prob", "d_logit", "d_cal", "d_cal_common", "d_std", "d_std_shared", "abs_prob", "abs_cal", "abs_std")
    out = {}
    for name, recs in scaled.items():
        row = {}
        for k in exact:
            row[k] = {"bit_identical": bool(np.array_equal(_col(base, k), _col(recs, k), equal_nan=True))}
        for k in cont:
            x, y = _col(base, k), _col(recs, k)
            both = np.isfinite(x) & np.isfinite(y)
            row[k] = {"max_abs_change_over_pairs": float(np.max(np.abs(x[both] - y[both]))) if both.any() else None,
                      "mean_at_factor_1": float(np.mean(x[both])) if both.any() else None,
                      "mean_rescaled": float(np.mean(y[both])) if both.any() else None,
                      "n_pairs_compared": int(both.sum())}
        ident = np.array([bool(r["cal_identified"]) for r in recs]) & np.array([bool(r["cal_identified"]) for r in base])
        x, y = _col(base, "d_cal"), _col(recs, "d_cal")
        row["d_cal_interior_at_both"] = {"n_pairs": int(ident.sum()),
                                         "max_abs_change_over_pairs": float(np.max(np.abs(x[ident] - y[ident]))) if ident.any() else None}
        row["pairs_with_temperature_at_a_bound_after_rescaling"] = int((~np.array([bool(r["cal_identified"]) for r in recs])).sum())
        out[name] = row
    return out
