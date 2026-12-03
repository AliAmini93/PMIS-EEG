"""Synthetic known-truth cases for the identity-swap estimator (construction / software / estimator validation ONLY).

Nothing here is EEG and nothing here is evidence about EEG decoders. The cases are illustrations of the defined property
(a response of a learning procedure to a scored trial's own exact copy at fixed support) with a truth that is fixed by
construction and computed independently of the estimator (experiments.pmis_r40.oracle).

Data. Two-class Gaussian rows x = [u, v]: u (P_KEEP coordinates) carries the class signal, v (P_NUISANCE coordinates) is
label-independent noise. The predeclared feature map phi(x) = u discards the nuisance block.

Pairs of same-class scored trials (a, b), neither in the clean training set S nor in the validation set W:
    ordinary   a and b are independent draws: phi(a) != phi(b)
    twin       b has the SAME retained block and label as a and a freshly drawn nuisance block: the raw rows differ
               (distinct exact identities, distinct digests) but phi(a) = phi(b)

Learners (all trained, all refitted independently on S + a' and on S + b'; none sees a test identity, label or mask):
    RidgeLogit       closed-form ridge regression on [phi(x), 1] with +-1 targets; decision logit kappa * f(x)
    LogisticNewton   L2-penalised logistic regression on phi(x), the frozen damped-Newton solver
    MemoryRidge      RidgeLogit plus an identity-matching memory built ONLY from the training rows and labels it was
                     fitted on: decision logit kappa * f(x) + gamma * mu(x), mu(x) = sign of the majority stored label
                     among training rows whose key equals the key of x (0 if no match or a tie). key = "raw" matches
                     the exact raw row; key = "mapped" matches phi(x).

Why the zero case is a theorem: a learner that reads its rows only through phi receives, in arm S + a' and in arm
S + b' of a twin pair, the same effective rows with the same labels at the same positions, so a deterministic fit returns
the same function in both arms. That is a statement about this intervention under this feature map. It is not evidence
that any decoder is robust to duplicates.
"""

from __future__ import annotations

import numpy as np

from models.indep_tslr import logreg_newton

from .swap import digest

SYN_STREAM = 4040


class FeatureMap:
    """phi(x) = the first p_keep coordinates (predeclared; independent of any label or test identity)."""

    def __init__(self, p_keep: int):
        self.p_keep = int(p_keep)

    def __call__(self, X):
        return np.asarray(X, dtype=np.float64)[..., :self.p_keep]


def design(X, fmap) -> np.ndarray:
    Z = fmap(X) if fmap is not None else np.asarray(X, dtype=np.float64)
    return np.hstack([Z, np.ones((Z.shape[0], 1))])


class RidgeLogit:
    def __init__(self, lam: float, kappa: float, fmap=None):
        self.lam, self.kappa, self.fmap = float(lam), float(kappa), fmap

    def fit(self, X, y01):
        D = design(X, self.fmap)
        t = 2.0 * np.asarray(y01, dtype=np.float64) - 1.0
        A = np.vstack([D, np.sqrt(self.lam) * np.eye(D.shape[1])])
        rhs = np.concatenate([t, np.zeros(D.shape[1])])
        self.w = np.linalg.lstsq(A, rhs, rcond=None)[0]  # full refit by orthogonal least squares on the augmented system
        return self

    def decision_logit(self, X):
        return self.kappa * (design(X, self.fmap) @ self.w)


class LogisticNewton:
    def __init__(self, C: float, fmap=None):
        self.C, self.fmap = float(C), fmap

    def _f(self, X):
        return self.fmap(X) if self.fmap is not None else np.asarray(X, dtype=np.float64)

    def fit(self, X, y01):
        f = self._f(X)
        self.theta, self.iterations = logreg_newton(f, np.asarray(y01, dtype=np.float64), np.ones(f.shape[0]), C=self.C)
        return self

    def decision_logit(self, X):
        f = self._f(X)
        return f @ self.theta[:-1] + self.theta[-1]


class ExactMatchMemory:
    """Identity-matching memory built ONLY from the rows and labels it is fitted on.

    mu(x) = +1 / -1 for the majority stored label (1 / 0) among training rows whose key equals the key of x, and 0 if no
    training row matches or the stored labels tie. The key is the SHA-256 digest of the row's content after `keymap`
    (identity by default). It never sees a test identity, a test label or a list of digests from outside its own rows."""

    def __init__(self, keymap=None):
        self.keymap = keymap

    def _keys(self, X):
        K = np.asarray(X) if self.keymap is None else self.keymap(X)
        return [digest(r) for r in K]

    def fit(self, X, y01):
        self.table: dict[str, list[int]] = {}
        for k, y in zip(self._keys(X), np.asarray(y01).astype(int).tolist()):
            self.table.setdefault(k, [0, 0])[y] += 1
        return self

    def mu(self, X) -> np.ndarray:
        out = np.zeros(len(X))
        for i, k in enumerate(self._keys(X)):
            n0, n1 = self.table.get(k, (0, 0))
            out[i] = 1.0 if n1 > n0 else -1.0 if n0 > n1 else 0.0
        return out


class MemoryRidge(RidgeLogit):
    def __init__(self, lam: float, kappa: float, gamma: float, fmap=None, key: str = "raw"):
        super().__init__(lam, kappa, fmap)
        if key not in ("raw", "mapped"):
            raise ValueError("key must be raw or mapped")
        self.gamma, self.key = float(gamma), key

    def fit(self, X, y01):
        super().fit(X, y01)
        self.memory = ExactMatchMemory(None if self.key == "raw" else self.fmap).fit(np.asarray(X, dtype=np.float64), y01)
        return self

    def mu(self, X) -> np.ndarray:
        return self.memory.mu(np.asarray(X, dtype=np.float64))

    def decision_logit(self, X):
        return super().decision_logit(X) + self.gamma * self.mu(X)


class LastRowDropped:
    """Deliberate plumbing fault used by the perturbation tests: the added copy never reaches the fit."""

    def __init__(self, inner):
        self.inner = inner

    def fit(self, X, y01):
        self.inner.fit(np.asarray(X)[:-1], np.asarray(y01)[:-1])
        return self

    def decision_logit(self, X):
        return self.inner.decision_logit(X)


def _rows(rng, n, cls, p_keep, p_nuis, signal):
    mu = (signal / 2.0) / np.sqrt(p_keep) * (1.0 if cls == 1 else -1.0)
    return np.hstack([rng.standard_normal((n, p_keep)) + mu, rng.standard_normal((n, p_nuis))])


def make_fold(seed: int, participant: int, fold: int, n_base: int, n_val: int, pairs_per_class: int, p_keep: int,
              p_nuis: int, signal: float) -> dict:
    """One synthetic participant x fold: clean base S, validation W, placebo trials and ordinary / twin pairs."""
    rng = np.random.default_rng([SYN_STREAM, seed, participant, fold])
    XS, yS, XW, yW, pairs = [], [], [], [], []
    for cls in (0, 1):
        XS.append(_rows(rng, n_base // 2, cls, p_keep, p_nuis, signal))
        yS.append(np.full(n_base // 2, cls))
        XW.append(_rows(rng, n_val // 2, cls, p_keep, p_nuis, signal))
        yW.append(np.full(n_val // 2, cls))
    XS, yS, XW, yW = np.vstack(XS), np.concatenate(yS), np.vstack(XW), np.concatenate(yW)
    for cls in (0, 1):
        pool = np.flatnonzero(yS == cls)
        for kind in ("ordinary", "twin"):
            for _ in range(pairs_per_class):
                a = _rows(rng, 1, cls, p_keep, p_nuis, signal)[0]
                if kind == "ordinary":
                    b = _rows(rng, 1, cls, p_keep, p_nuis, signal)[0]
                else:
                    b = a.copy()
                    b[p_keep:] = rng.standard_normal(p_nuis)  # same retained block and label, new nuisance block
                ce = rng.choice(pool, 2, replace=False)
                pairs.append({"participant": participant, "fold": fold, "label": cls, "kind": kind, "a": a, "b": b,
                              "c": int(ce[0]), "e": int(ce[1]), "sign": int(rng.choice([-1, 1]))})
    return {"participant": participant, "fold": fold, "XS": XS, "yS": yS, "XW": XW, "yW": yW, "pairs": pairs}


def make_study(seed: int, n_participants: int, n_folds: int, **kw) -> list[dict]:
    return [make_fold(seed, j, f, **kw) for j in range(1, n_participants + 1) for f in range(n_folds)]
