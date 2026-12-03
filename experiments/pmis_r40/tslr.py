"""R40 TS+LR on the matched 240 + 60 Lee2019 base (CPU). The article's Lee2019 recipe, unchanged, read-only wrappers.

Recipe per arm (identical to experiments.pmis_r6.c3.opt_pc): multiplicity-weighted Karcher reference recomputed FROM SCRATCH on the
arm's own training multiset (vendored R4 riemann_mean_w), tangent-space features at that reference, L2-penalised logistic
regression solved to the exact optimum by damped Newton (models.indep_tslr.logreg_newton, intercept unpenalised).
Arms are the frozen multisets (models.tslr.arm_multiset / arm_extra_copy). The reference does not depend on C, so the
C ladder shares one reference per arm; each C is still a full, independent classifier fit.

Convergence. The frozen solver stops when the gradient sup-norm is below 1e-10 or after 100 iterations, and then returns
its last iterate without a flag. Its backtracking line search can stall once the objective cannot decrease any further in
floating point, at a gradient sup-norm that is small but above 1e-10. The penalised objective is strictly convex, so its
optimum is unique and any solver that reaches it gives the same decoder. R40 therefore keeps the frozen solver and its
defaults, measures the final gradient itself and, ONLY where that gradient is not below the frozen target (1e-10), adds
safeguarded undamped Newton steps (a step is accepted only if it lowers the gradient sup-norm; at most
config.TSLR_REFINE_MAX_STEPS). A fit whose frozen solve converged is returned bit-for-bit unchanged. A fit counts as
converged if its final gradient sup-norm is below config.TSLR_GRAD_TOL (1e-8); every fit, refined fit and
non-converged fit is counted and reported, and nothing is silently dropped.

Outputs are decision logits (linear predictor, log-odds of label 2) on the 100 scored trials of the held-out run and on
the 60 clean validation trials, which the archived R6-C3a records do not contain.

One-step prediction (supplementary mechanism check, a MODIFIED pipeline): models.influence.BaseInfluence holds the
reference fixed at its base value and takes one Newton step with the copy's own curvature. It is an approximation with
its own error (linearisation, fixed reference), not a truth.
"""

from __future__ import annotations

import os
import time

import numpy as np

from models.tslr import arm_extra_copy, arm_multiset
from models.vendor_r4 import r4_models as rm
from models.indep_tslr import _sig, logreg_newton
from models.influence import BaseInfluence

from . import config as cfg
from .swap import assert_placebo_design, assert_swap_design, digest

G: dict = {}  # worker globals: covs, y (labels 1 / 2)


def refine(xt: np.ndarray, y01: np.ndarray, sw: np.ndarray, C: float, th: np.ndarray) -> tuple[np.ndarray, float, float, int]:
    """Safeguarded Newton refinement of a frozen-solver iterate. Returns (theta, gradient sup-norm before, after, steps).
    Zero steps (theta returned unchanged, bit for bit) when the frozen solve already met its own target."""
    reg = np.full(xt.shape[1], 1.0 / C)
    reg[-1] = 0.0

    def grad(t):
        pr = _sig(xt @ t)
        return xt.T @ (sw * (pr - y01)) + reg * t, pr

    g, pr = grad(th)
    g0 = gn = float(np.max(np.abs(g)))
    steps = 0
    while gn >= cfg.TSLR_REFINE_TRIGGER and steps < cfg.TSLR_REFINE_MAX_STEPS:
        h = (xt * (sw * pr * (1.0 - pr))[:, None]).T @ xt + np.diag(reg)
        cand = th - np.linalg.solve(h, g)
        g2, pr2 = grad(cand)
        gn2 = float(np.max(np.abs(g2)))
        if not gn2 < gn:  # no progress (floating-point floor, or not in the Newton basin): keep the current iterate
            break
        th, g, pr, gn, steps = cand, g2, pr2, gn2, steps + 1
    return th, g0, gn, steps


class TSLRExact:
    """fit(X_cov, y01, mult=None): one reference, one exact L2-logistic fit per C. decision_logit -> (K, n)."""

    def __init__(self, Cs=(1.0,)):
        self.Cs = tuple(float(c) for c in Cs)

    def fit(self, X_cov, y01, mult=None):
        mult = np.ones(len(y01), dtype=np.int64) if mult is None else np.asarray(mult, dtype=np.int64)
        y01, sw = np.asarray(y01, dtype=float), mult.astype(float)
        self.ref = rm.riemann_mean_w(X_cov, mult)
        f = rm.tangent_space_b(X_cov, self.ref)
        xt = np.hstack([f, np.ones((f.shape[0], 1))])
        self.thetas, self.fit_diag = [], []
        for C in self.Cs:
            th, it = logreg_newton(f, y01, sw, C=C, maxiter=cfg.TSLR_NEWTON_MAXITER)
            th, g0, g1, steps = refine(xt, y01, sw, C, th)
            self.thetas.append(th)
            self.fit_diag.append((float(it), g0, float(steps), g1))  # frozen iterations, gradient before, steps, after
        self.grad_inf = [d[3] for d in self.fit_diag]
        return self

    def decision_logit(self, X_cov):
        f = rm.tangent_space_b(X_cov, self.ref)
        return np.stack([f @ th[:-1] + th[-1] for th in self.thetas])


DIAG_COLS = ("frozen_newton_iterations", "gradient_sup_norm_frozen", "refinement_steps", "gradient_sup_norm_final")
C_GRID = (cfg.TSLR_C_STANDARD,) + tuple(cfg.TSLR_C_CANDIDATES) + tuple(cfg.TSLR_C_DESCRIPTIVE)


def _fit_scores(u, cnt, Cs, T, W):
    covs, y = G["covs"], G["y"]
    m = TSLRExact(Cs).fit(covs[u], (y[u] == 2).astype(float), cnt)
    return m.decision_logit(covs[T]), m.decision_logit(covs[W]), np.array(m.fit_diag)  # diag: (K, 4), see DIAG_COLS


def _one_step(base, Cs, a_ids, b_ids):
    """Predicted correct-class probabilities (fractions) pAA, pAB, pBA, pBB per pair and C, reference fixed at base."""
    covs, y = G["covs"], G["y"]
    ones = np.ones(base.size, dtype=np.int64)
    ref = rm.riemann_mean_w(covs[base], ones)
    fb = rm.tangent_space_b(covs[base], ref)
    fa, fbb = rm.tangent_space_b(covs[a_ids], ref), rm.tangent_space_b(covs[b_ids], ref)
    out, grad = np.zeros((len(Cs), a_ids.size, 4)), np.zeros(len(Cs))
    xt, yb = np.hstack([fb, np.ones((fb.shape[0], 1))]), (y[base] == 2).astype(float)
    for i, C in enumerate(Cs):
        inf = BaseInfluence(fb, yb, ones, C=C)
        q = inf.predict_pair(fa, (y[a_ids] == 2).astype(float), fbb, (y[b_ids] == 2).astype(float), 1)
        out[i] = np.stack([q["nt_pAA"], q["nt_pAB"], q["nt_pBA"], q["nt_pBB"]], axis=1)
        reg = np.full(xt.shape[1], 1.0 / C)
        reg[-1] = 0.0
        grad[i] = np.max(np.abs(xt.T @ (_sig(xt @ inf.theta) - yb) + reg * inf.theta))
    return out, grad  # grad: gradient sup-norm of the frozen base fit (the prediction is used only if it is small)


def run_group(g: dict) -> dict:
    """All TS+LR cells of one participant x held-out run. Returns arrays only (private)."""
    covs, y = G["covs"], G["y"]
    t0 = time.perf_counter()
    T, W = np.asarray(g["T"], dtype=np.int64), np.asarray(g["val"], dtype=np.int64)
    train = np.asarray(g["train"], dtype=np.int64)
    subsets = g["subsets"]
    # exact-identity audit on the feature rows: no scored trial's content is in the training or validation rows
    dT = {digest(covs[t]) for t in T}
    dSW = {digest(covs[t]) for t in np.concatenate([train, W])}
    audit = {"scored_content_in_train_or_val": len(dT & dSW), "distinct_scored": len(dT), "distinct_train_val": len(dSW)}
    for pr in g["pairs"]:
        assert_swap_design(pr["a"], pr["b"], int(y[pr["a"]]), int(y[pr["b"]]), train.tolist(), W.tolist(), T.tolist())
        assert_placebo_design(pr["c"], pr["e"], int(y[pr["c"]]), int(y[pr["e"]]), int(pr["label"]), train.tolist())
        if digest(covs[pr["a"]]) == digest(covs[pr["b"]]):
            raise AssertionError("a and b have identical content")
    Cs = C_GRID
    ones = np.ones(train.size, dtype=np.int64)
    zT, zW, dg = [], [], []
    for arm in g["arms"]:  # A, B, C, E per pair, then one A/A repeat: the frozen R7-C6 arm list
        if arm["arm"] in ("A", "B", "AA"):
            u, cnt = arm_multiset(np.sort(train), ones, arm["extra"])
            assert u.size == train.size + 1 and int(cnt.sum()) == train.size + 1  # |S| + 1 rows, |S| + 1 distinct
        else:
            u, cnt = arm_extra_copy(np.sort(train), ones, arm["extra"])
            assert u.size == train.size and int(cnt.sum()) == train.size + 1      # |S| + 1 rows, |S| distinct
        a, b, d = _fit_scores(u, cnt, Cs, T, W)
        zT.append(a)
        zW.append(b)
        dg.append(d)
    out = {"zT_n240": np.stack(zT), "zW_n240": np.stack(zW), "fitdiag_n240": np.stack(dg)}  # (21,K,100) (21,K,60) (21,K,4)
    a_ids = np.array([p["a"] for p in g["pairs"]])
    b_ids = np.array([p["b"] for p in g["pairs"]])
    out["nt_n240"], out["nt_grad_n240"] = _one_step(np.sort(train), Cs, a_ids, b_ids)  # (K, 5, 4), (K,)
    for n in cfg.TSLR_N_LADDER:
        if n == train.size:
            continue
        sub = np.asarray(subsets[n], dtype=np.int64)
        assert sub.size == n and np.isin(sub, train).all()
        o = np.ones(n, dtype=np.int64)
        zt, zw, dn = [], [], []
        for pr in g["pairs"]:
            for x in (pr["a"], pr["b"]):
                u, cnt = arm_multiset(sub, o, x)
                a, b, d = _fit_scores(u, cnt, (cfg.TSLR_C_STANDARD,), T, W)
                zt.append(a)
                zw.append(b)
                dn.append(d)
        out[f"zT_n{n}"] = np.stack(zt)  # (10, 1, 100): A, B per pair
        out[f"zW_n{n}"] = np.stack(zw)
        out[f"fitdiag_n{n}"] = np.stack(dn)
        out[f"nt_n{n}"], out[f"nt_grad_n{n}"] = _one_step(sub, (cfg.TSLR_C_STANDARD,), a_ids, b_ids)
    for k, v in out.items():
        if not np.all(np.isfinite(v)):
            raise FloatingPointError(f"non-finite output in {k}")
    out.update({"seconds": np.array(time.perf_counter() - t0),
                "audit_scored_content_in_train_or_val": np.array(audit["scored_content_in_train_or_val"]),
                "pid": np.array(os.getpid())})
    return {"subject": int(g["subject"]), "fold": int(g["fold"]), "arrays": out}
