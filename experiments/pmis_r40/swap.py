"""Generic fixed-support identity-swap driver and design assertions (the article's Algorithm 1), shared by every R40 runner.

A *learner* is any object with
    fit(X, y01)            -> self      trains on the rows it is given and nothing else
    decision_logit(X)      -> ndarray   log-odds of the positive class (shape (n,) or (K, n) for K settings)
The driver builds the two arms S + a' and S + b' with the added row at the SAME (last) row position, fits a fresh learner
on each arm independently, and scores both trials and the clean validation set with both. A learner never receives a
test identity, a test label, a digest list or a mask: only its own training rows.

Identity is exact content identity (SHA-256 of the row's bytes), as in the article.
"""

from __future__ import annotations

import hashlib

import numpy as np


def digest(x) -> str:
    a = np.ascontiguousarray(x)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(repr(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def assert_swap_design(a, b, y_a, y_b, ids_S, ids_W, ids_T) -> None:
    """Algorithm 1, lines 2-3, on trial identities (integers or digests)."""
    S, W, T = set(ids_S), set(ids_W), set(ids_T)
    if a == b:
        raise AssertionError("a and b are the same trial")
    if y_a != y_b:
        raise AssertionError("a and b differ in class")
    if not {a, b} <= T:
        raise AssertionError("a or b is not a scored test trial")
    if T & (S | W):
        raise AssertionError("a scored test trial is in the clean training or validation set")
    if S & W:
        raise AssertionError("validation trials are in the training set")
    if len(S) != len(list(ids_S)):
        raise AssertionError("clean training set has repeated identities")
    # fixed support: |S + a'| = |S + b'| and |supp(S + a')| = |supp(S + b')| = |S| + 1
    if len(S | {a}) != len(S) + 1 or len(S | {b}) != len(S) + 1:
        raise AssertionError("fixed-support condition violated")


def assert_placebo_design(c, e, y_c, y_e, y_pair, ids_S) -> None:
    S = set(ids_S)
    if c == e or not {c, e} <= S:
        raise AssertionError("placebo trials must be two distinct clean training trials")
    if not (y_c == y_e == y_pair):
        raise AssertionError("placebo trials must have the pair's class")


def identity_audit(X_S, X_W, x_a, x_b, X_extra_scored=None) -> dict:
    """Exact-identity audit by content digest: the only scored-trial content in an arm is the intended copy."""
    dS = [digest(r) for r in X_S]
    dW = [digest(r) for r in X_W]
    da, db = digest(x_a), digest(x_b)
    out = {"a_equals_b": da == db, "a_in_S": da in set(dS), "b_in_S": db in set(dS), "a_in_W": da in set(dW),
           "b_in_W": db in set(dW), "S_has_duplicates": len(set(dS)) != len(dS), "S_W_overlap": bool(set(dS) & set(dW))}
    if X_extra_scored is not None:
        dT = {digest(r) for r in X_extra_scored}
        out["other_scored_in_S_or_W"] = bool(dT & (set(dS) | set(dW)))
    out["clean"] = not any(out.values())
    return out


def build_arm(X_S, y_S, x_z, y_z):
    """S + z': the clean rows followed by one added row (same position in every arm of the pair)."""
    X = np.concatenate([np.asarray(X_S), np.asarray(x_z)[None]], axis=0)
    y = np.concatenate([np.asarray(y_S), [y_z]])
    return X, y


def fit_arm_logits(make_learner, X_S, y_S, x_z, y_z, X_scored, X_W):
    """Independent full refit on S + z'; returns decision logits on the scored rows and on the validation rows."""
    X, y = build_arm(X_S, y_S, x_z, y_z)
    learner = make_learner().fit(X, y)
    return np.asarray(learner.decision_logit(X_scored), dtype=np.float64), np.asarray(learner.decision_logit(X_W), dtype=np.float64)


def run_pair(make_learner, X_S, y_S, x_a, x_b, y_pair, X_W, y_W, audit: bool = True) -> dict:
    """One identity-swap pair for a learner with a single setting. Returns the arm record consumed by the estimator.

    y_pair, y_S, y_W are 0/1 with 1 the positive class."""
    if audit:
        au = identity_audit(X_S, X_W, x_a, x_b)
        if not au["clean"]:
            raise AssertionError(f"identity audit failed: {au}")
    X_ab = np.stack([np.asarray(x_a), np.asarray(x_b)])
    zA, vA = fit_arm_logits(make_learner, X_S, y_S, x_a, y_pair, X_ab, X_W)
    zB, vB = fit_arm_logits(make_learner, X_S, y_S, x_b, y_pair, X_ab, X_W)
    s = 1.0 if int(y_pair) == 1 else -1.0
    return {"mAA": s * zA[0], "mBA": s * zA[1], "mAB": s * zB[0], "mBB": s * zB[1], "valA": vA, "valB": vB,
            "s_val": np.where(np.asarray(y_W) == 1, 1.0, -1.0), "sign_pair": s,
            "zA_ab": zA, "zB_ab": zB}
