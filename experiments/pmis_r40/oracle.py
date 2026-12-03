"""Independent oracles for the synthetic known-truth cases.

This module imports nothing from experiments.pmis_r40.estimator, experiments.pmis_r40.calibration, experiments.pmis_r40.aggregate or the learners. It derives
every reference value from the mathematical construction:

* ridge arm solutions by a rank-one (Sherman-Morrison) update of the base solution on S alone, obtained from a Cholesky
  factorisation of the base normal equations, whereas the estimator's learners refit each arm from scratch by orthogonal
  least squares on the augmented system;
* the identity-memory vote by case logic on the DESIGN (which trial was copied, which key the memory uses, whether the
  pair is a twin under the feature map), not by any lookup;
* the endpoints by separately written scalar formulas, a different bounded 1-D optimiser for the temperature, and an
  explicit-loop class-balanced participant aggregation.

Agreement between the estimator and these values is therefore a test of the estimator, not a tautology.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import linalg, optimize, stats


# ------------------------------------------------------------------ learner truth from the construction
def ridge_base(D_S: np.ndarray, t_S: np.ndarray, lam: float):
    G = D_S.T @ D_S + lam * np.eye(D_S.shape[1])
    cf = linalg.cho_factor(G)
    return linalg.cho_solve(cf, D_S.T @ t_S), linalg.cho_solve(cf, np.eye(D_S.shape[1]))


def ridge_added_row(w0: np.ndarray, Ginv: np.ndarray, x_z: np.ndarray, t_z: float) -> np.ndarray:
    """Exact ridge solution on S + z from the solution on S (rank-one update)."""
    u = Ginv @ x_z
    return w0 + u * (t_z - float(x_z @ w0)) / (1.0 + float(x_z @ u))


def memory_vote(scored: str, copied: str, t_pair: float, key: str, twin: bool) -> float:
    """mu for scored trial `scored` in the arm that holds a copy of `copied` ('a' or 'b'); validation rows get 0."""
    if scored == copied:
        return t_pair
    return t_pair if (key == "mapped" and twin) else 0.0


def arm_logits(D_S, t_S, d_a, d_b, D_W, t_pair, lam, kappa, gamma=0.0, key="raw", twin=False) -> dict:
    """Decision logits of both arms on a, b and W. d_a, d_b, D_S, D_W are DESIGN rows ([phi(x), 1])."""
    w0, Ginv = ridge_base(D_S, t_S, lam)
    out = {}
    for arm, d_z in (("A", d_a), ("B", d_b)):
        w = ridge_added_row(w0, Ginv, d_z, t_pair)
        copied = "a" if arm == "A" else "b"
        out[f"a{arm}"] = kappa * float(d_a @ w) + gamma * memory_vote("a", copied, t_pair, key, twin)
        out[f"b{arm}"] = kappa * float(d_b @ w) + gamma * memory_vote("b", copied, t_pair, key, twin)
        out[f"val{arm}"] = kappa * (D_W @ w)
    return out


# ------------------------------------------------------------------ endpoint truth (separate formulas)
def _pts(m: float) -> float:
    if m >= 0:
        return 100.0 / (1.0 + math.exp(-m))
    e = math.exp(m)
    return 100.0 * e / (1.0 + e)


def _beta(margins: np.ndarray, bounds) -> float:
    """Bounded minimiser of sum log(1 + exp(-beta m)) by Brent root-finding on the derivative in log beta."""
    m = np.asarray(margins, dtype=np.float64)

    def slope(log_beta):  # d/d(log beta) of the objective
        beta = math.exp(log_beta)
        return -beta * float(np.sum(m / (1.0 + np.exp(np.clip(beta * m, -700.0, 700.0)))))

    lb, ub = math.log(bounds[0]), math.log(bounds[1])
    if not np.any(m != 0.0):
        return 1.0
    if slope(lb) >= 0.0:
        return bounds[0]
    if slope(ub) <= 0.0:
        return bounds[1]
    return math.exp(optimize.brentq(slope, lb, ub, xtol=1e-15, rtol=4 * np.finfo(float).eps, maxiter=500))


def _sd(z: np.ndarray) -> float:
    z = [float(v) for v in z]
    mu = sum(z) / len(z)
    return math.sqrt(sum((v - mu) ** 2 for v in z) / (len(z) - 1))


def endpoints(lg: dict, t_pair: float, t_val: np.ndarray, bounds) -> dict:
    """Reference endpoints of one pair from arm decision logits (lg from arm_logits); bounds = inverse-temperature range."""
    mAA, mAB, mBA, mBB = t_pair * lg["aA"], t_pair * lg["aB"], t_pair * lg["bA"], t_pair * lg["bB"]
    half = lambda x, y, u, v: 0.5 * ((x - y) + (v - u))  # noqa: E731  (AA - AB) + (BB - BA)
    c = [1.0 if v > 0 else 0.0 for v in (mAA, mAB, mBA, mBB)]
    gain = 50.0 * ((c[0] == 1 and c[1] == 0) + (c[3] == 1 and c[2] == 0))
    loss = 50.0 * ((c[0] == 0 and c[1] == 1) + (c[3] == 0 and c[2] == 1))
    bA, bB = _beta(t_val * lg["valA"], bounds), _beta(t_val * lg["valB"], bounds)
    sA, sB = _sd(lg["valA"]), _sd(lg["valB"])
    return {"d_prob": half(_pts(mAA), _pts(mAB), _pts(mBA), _pts(mBB)),
            "d_logit": half(mAA, mAB, mBA, mBB),
            "d_cal": half(_pts(bA * mAA), _pts(bB * mAB), _pts(bA * mBA), _pts(bB * mBB)),
            "d_std": half(mAA / sA, mAB / sB, mBA / sA, mBB / sB),
            "abs_std": 0.5 * (abs(mAA / sA - mAB / sB) + abs(mBB / sB - mBA / sA)),
            "abs_logit": 0.5 * (abs(mAA - mAB) + abs(mBB - mBA)),
            "ba": 100.0 * half(c[0], c[1], c[2], c[3]), "gain": gain, "loss": loss, "disagree": gain + loss,
            "abs_prob": 0.5 * (abs(_pts(mAA) - _pts(mAB)) + abs(_pts(mBB) - _pts(mBA))),
            "abs_cal": 0.5 * (abs(_pts(bA * mAA) - _pts(bB * mAB)) + abs(_pts(bB * mBB) - _pts(bA * mBA))),
            "beta_A": bA, "beta_B": bB}


KEYS = ("d_prob", "d_logit", "d_cal", "d_std", "ba", "gain", "loss", "disagree", "abs_prob", "abs_cal", "abs_std", "abs_logit")
ZERO = {k: 0.0 for k in KEYS}


def memory_on_identical_base(m_a: float, m_b: float, gamma: float) -> dict:
    """Truth for an identity memory with logit bonus gamma on top of a base whose two arms are the SAME function
    (twin pair under the feature map): own-copy margins are m + gamma, partner-copy margins are m."""
    pa, pb, qa, qb = _pts(m_a + gamma), _pts(m_b + gamma), _pts(m_a), _pts(m_b)
    c = lambda v: 1.0 if v > 0 else 0.0  # noqa: E731
    gain = 50.0 * ((c(m_a + gamma) > c(m_a)) + (c(m_b + gamma) > c(m_b)))
    loss = 50.0 * ((c(m_a + gamma) < c(m_a)) + (c(m_b + gamma) < c(m_b)))
    return {"d_prob": 0.5 * ((pa - qa) + (pb - qb)), "d_logit": gamma, "ba": gain - loss, "gain": gain, "loss": loss,
            "disagree": gain + loss, "abs_prob": 0.5 * (abs(pa - qa) + abs(pb - qb)), "abs_logit": abs(gamma)}


# ------------------------------------------------------------------ aggregation truth (explicit loops)
def class_balanced_participants(participant, label, value) -> dict:
    cells: dict = {}
    for p, c, v in zip(participant, label, value):
        cells.setdefault(p, {}).setdefault(c, []).append(float(v))
    out = {}
    for p, by in cells.items():
        if len(by) == 2:
            out[p] = sum(sum(v) / len(v) for v in by.values()) / 2.0
    return out


def participant_summary(participant, label, value) -> dict:
    pv = class_balanced_participants(participant, label, value)
    v = list(pv.values())
    n = len(v)
    mean = sum(v) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in v) / (n - 1))
    lo, hi = stats.t.interval(0.95, n - 1, loc=mean, scale=sd / math.sqrt(n)) if sd > 0 else (mean, mean)
    return {"n_participants": n, "mean": mean, "ci95": [float(lo), float(hi)], "sd_between_participants": sd}
