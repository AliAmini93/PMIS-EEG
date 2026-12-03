"""Clean-validation calibration conventions for R40 (deterministic, bounded).

Temperature scaling. For a fitted binary decoder with decision logit z(x) (log-odds of the positive class) and
true-class margin m(x) = s(x) z(x), s = +1 for the positive class and -1 otherwise, the calibrated margin is beta * m with
the inverse temperature

    beta* = argmin_{beta in [B_lo, B_hi]}  sum_{w in W} log(1 + exp(-beta m(w))),

fitted on the clean validation set W only (never on a scored test trial). The objective is convex in beta, so the
minimiser is unique whenever it is interior; it is found by geometric bisection on the derivative. If the derivative does
not change sign on the bounded interval the optimum sits at a bound: the temperature is then NOT identified by the data
(for example a validation set that the decoder separates perfectly drives beta to the upper bound) and the status says so.

Standardisation scale. s_theta = sample SD (divisor n - 1) of the decision logit z over W. It needs no validation
labels. A constant logit (max = min, tested exactly) or a non-finite value makes the standardised margin undefined; no
epsilon is added.

Invariance. For an exact positive rescaling z -> c z of one fitted decoder (c > 0): s -> c s, so z / s is unchanged; and
beta* -> beta* / c, so beta* z is unchanged PROVIDED beta*/c is still inside the bounds. Nothing wider is claimed: a real
change of regularisation is not a pure rescaling.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit

from .config import BETA_BISECTION_REL_TOL, BETA_BOUNDS

INTERIOR, LOWER, UPPER, FLAT = "interior", "lower_bound", "upper_bound", "flat"


def nll_grad(beta: float, m: np.ndarray) -> float:
    """d/d beta of sum log(1 + exp(-beta m)) = -sum m * sigmoid(-beta m)."""
    return float(-np.sum(m * expit(-beta * m)))


def fit_beta(margins_val, bounds: tuple[float, float] = BETA_BOUNDS) -> tuple[float, str]:
    """Inverse temperature and its identification status from clean-validation true-class margins."""
    m = np.asarray(margins_val, dtype=np.float64).ravel()
    if m.size == 0 or not np.all(np.isfinite(m)):
        raise ValueError("validation margins must be finite and non-empty")
    if not np.any(m != 0.0):
        return 1.0, FLAT  # constant zero logit: the objective does not depend on beta
    lo, hi = float(bounds[0]), float(bounds[1])
    if nll_grad(lo, m) >= 0.0:
        return lo, LOWER
    if nll_grad(hi, m) <= 0.0:
        return hi, UPPER
    for _ in range(400):
        mid = float(np.sqrt(lo * hi))
        if nll_grad(mid, m) < 0.0:
            lo = mid
        else:
            hi = mid
        if hi / lo - 1.0 < BETA_BISECTION_REL_TOL:
            break
    return float(np.sqrt(lo * hi)), INTERIOR


def scale_sd(z_val) -> float:
    """Sample SD of the decision logit over the clean validation set; NaN if undefined (zero or non-finite)."""
    z = np.asarray(z_val, dtype=np.float64).ravel()
    if z.size < 2 or not np.all(np.isfinite(z)) or z.max() == z.min():  # a constant logit: exactly zero spread
        return float("nan")
    s = float(np.std(z, ddof=1))
    return s if (np.isfinite(s) and s > 0.0) else float("nan")
