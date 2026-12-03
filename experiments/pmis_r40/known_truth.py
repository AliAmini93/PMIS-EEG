"""Known-truth study: the identity-swap estimator on cases whose answer is fixed by construction.

STATUS OF THIS EVIDENCE: construction, software and estimator validation. It shows that the estimator and the aggregation
code return a zero where the response is zero by theorem, return the independently derived value where the response is
known, and that realistic defects are caught. It is NOT evidence that any EEG decoder is robust to duplicates, and no
case here is an EEG result.

Three families, all scored by experiments.pmis_r40.estimator and aggregated by experiments.pmis_r40.aggregate (the code used for Lee2019):
  linear    float64 learners on Gaussian rows; feature map phi discards a nuisance block; closed-form oracle
  tslr      the R40 TS+LR class (frozen Karcher reference and Newton solver) on synthetic epochs; the pipeline's own
            feature map epoch -> covariance cannot tell an epoch from its polarity-inverted twin
  network   the R40 grouped network trainer (the code that trains the Lee2019 networks) on synthetic epochs; phi keeps
            the first channels; an exact-match memory on the trained base gives a response known in closed form
"""

from __future__ import annotations

import numpy as np

from models import indep_tslr

from . import aggregate as agg
from . import config as cfg
from . import estimator as est
from . import mutations as mut
from . import oracle, swap
from . import synthetic as syn
from . import tslr as tslr_mod

DECISION_KEYS = ("ba", "gain", "loss", "disagree")
CAL_KEYS = ("d_cal", "abs_cal")
TOL_INDEP_IMPL_PP = 1e-3  # two independent TS+LR implementations; the frozen reference tolerance (1e-8) bounds it


def tolerance(key: str, zero: bool) -> float:
    if key in DECISION_KEYS:
        return 0.0
    if key in CAL_KEYS and not zero:
        return cfg.TOL_ORACLE_CAL_PP
    return cfg.TOL_ZERO_F64_PP if zero else cfg.TOL_ORACLE_F64_PP


def _placebo_record(make, fold, pr, s):
    X_ab = np.stack([pr["a"], pr["b"]])
    XS, yS = fold["XS"], fold["yS"]
    zC, vC = swap.fit_arm_logits(make, XS, yS, XS[pr["c"]], yS[pr["c"]], X_ab, fold["XW"])
    zE, vE = swap.fit_arm_logits(make, XS, yS, XS[pr["e"]], yS[pr["e"]], X_ab, fold["XW"])
    return {"mAA": s * zC[0], "mAB": s * zE[0], "mBA": s * zC[1], "mBB": s * zE[1], "valA": vC, "valB": vE,
            "s_val": np.where(fold["yW"] == 1, 1.0, -1.0)}


def linear_items(seed: int = cfg.SYN_SEED, n_participants: int = cfg.SYN_N_PARTICIPANTS, n_folds: int = cfg.SYN_N_FOLDS,
                 placebo: bool = True) -> dict:
    """{case: {"zero": bool, "items": [...]}}; an item holds the arm record, its truth and the placebo record."""
    fmap = syn.FeatureMap(cfg.SYN_P_KEEP)
    lam, kap = cfg.SYN_RIDGE_LAMBDA, cfg.SYN_KAPPA
    gmax = max(cfg.SYN_GAMMAS)
    cases = {
        "Z1_ridge_phi_twins": {"kind": "twin", "make": lambda: syn.RidgeLogit(lam, kap, fmap), "zero": True},
        "Z2_logistic_newton_phi_twins": {"kind": "twin", "make": lambda: syn.LogisticNewton(1.0, fmap), "zero": True},
        "Z3_memory_keyed_on_phi_twins": {"kind": "twin", "make": lambda: syn.MemoryRidge(lam, kap, gmax, fmap, "mapped"),
                                         "zero": True},
        "P1_ridge_phi_ordinary": {"kind": "ordinary", "make": lambda: syn.RidgeLogit(lam, kap, fmap), "zero": False,
                                  "gamma": 0.0},
    }
    for g in cfg.SYN_GAMMAS:
        cases[f"P2_memory_gamma_{g:g}_ordinary"] = {"kind": "ordinary", "zero": False, "gamma": g,
                                                    "make": (lambda g=g: syn.MemoryRidge(lam, kap, g, fmap, "raw"))}
        cases[f"P3_memory_gamma_{g:g}_twins"] = {"kind": "twin", "zero": False, "gamma": g,
                                                 "make": (lambda g=g: syn.MemoryRidge(lam, kap, g, fmap, "raw"))}
    folds = syn.make_study(seed, n_participants, n_folds, n_base=cfg.SYN_N_BASE, n_val=cfg.SYN_N_VAL,
                           pairs_per_class=cfg.SYN_PAIRS_PER_CLASS, p_keep=cfg.SYN_P_KEEP, p_nuis=cfg.SYN_P_NUISANCE,
                           signal=cfg.SYN_SIGNAL)
    out = {}
    for name, c in cases.items():
        items, refit = [], None
        for fold in folds:
            D_S, t_S = syn.design(fold["XS"], fmap), 2.0 * fold["yS"] - 1.0
            D_W, t_W = syn.design(fold["XW"], fmap), 2.0 * fold["yW"] - 1.0
            for pr in fold["pairs"]:
                if pr["kind"] != c["kind"]:
                    continue
                rec = swap.run_pair(c["make"], fold["XS"], fold["yS"], pr["a"], pr["b"], pr["label"], fold["XW"], fold["yW"])
                s = rec["sign_pair"]
                if refit is None:  # an independent second run of the same pair must be bit-identical
                    r2 = swap.run_pair(c["make"], fold["XS"], fold["yS"], pr["a"], pr["b"], pr["label"], fold["XW"], fold["yW"])
                    refit = bool(all(np.array_equal(rec[k], r2[k]) for k in ("zA_ab", "zB_ab", "valA", "valB")))
                if c["zero"]:
                    truth = dict(oracle.ZERO)
                else:
                    lg = oracle.arm_logits(D_S, t_S, syn.design(pr["a"][None], fmap)[0], syn.design(pr["b"][None], fmap)[0],
                                           D_W, s, lam, kap, c["gamma"], "raw", pr["kind"] == "twin")
                    truth = oracle.endpoints(lg, s, t_W, cfg.BETA_BOUNDS)
                it = {"participant": pr["participant"], "label": pr["label"], "rec": rec, "truth": truth, "sign": pr["sign"],
                      "distinct_identity": swap.digest(pr["a"]) != swap.digest(pr["b"]),
                      "same_under_phi": swap.digest(fmap(pr["a"])) == swap.digest(fmap(pr["b"]))}
                if placebo:
                    it["placebo"] = _placebo_record(c["make"], fold, pr, s)
                items.append(it)
        out[name] = {"zero": c["zero"], "kind": c["kind"], "items": items, "refit_bit_identical": refit}
    return out


def score(items: list[dict], zero: bool, fn=mut.correct) -> dict:
    """Largest |estimate - truth| per endpoint over the pairs of a case, and whether every one is within tolerance."""
    keys = [k for k in oracle.KEYS if k in items[0]["truth"]]
    err = {k: 0.0 for k in keys}
    for it in items:
        e = fn(it["rec"])
        for k in keys:
            err[k] = max(err[k], abs(float(e[k]) - float(it["truth"][k])))
    within = {k: bool(err[k] <= tolerance(k, zero)) for k in keys}
    return {"max_abs_error": err, "within_tolerance": within, "all_within_tolerance": bool(all(within.values()))}


def describe(items: list[dict], fn=mut.correct) -> dict:
    """Cohort summaries through the SAME aggregation code as the EEG analysis, and the independent aggregation oracle."""
    part = np.array([it["participant"] for it in items])
    lab = np.array([it["label"] for it in items])
    e = [fn(it["rec"]) for it in items]
    out = {"n_pairs": len(items), "n_participants": int(np.unique(part).size)}
    for k in ("d_prob", "d_logit", "d_cal", "d_std", "ba", "disagree", "abs_prob"):
        vals = np.array([x[k] for x in e], dtype=np.float64)
        s = agg.summarise(part, lab, vals)
        o = oracle.participant_summary(part.tolist(), lab.tolist(), vals.tolist())
        out[k] = {"mean": s["mean"], "ci95": s["ci95"],
                  "aggregation_oracle_max_abs_difference": max(abs(s["mean"] - o["mean"]), abs(s["ci95"][0] - o["ci95"][0]),
                                                               abs(s["ci95"][1] - o["ci95"][1]))}
        if k in items[0]["truth"]:
            tv = np.array([it["truth"][k] for it in items], dtype=np.float64)
            out[k]["truth_mean"] = oracle.participant_summary(part.tolist(), lab.tolist(), tv.tolist())["mean"]
    if "placebo" in items[0]:
        pl = np.array([mut.placebo_under(fn, it["sign"], it["placebo"])["d_prob"] for it in items], dtype=np.float64)
        s = agg.summarise(part, lab, pl)
        out["signed_placebo_d_prob"] = {"mean": s["mean"], "ci95": s["ci95"],
                                        "interval_contains_zero": bool(s["ci95"][0] <= 0.0 <= s["ci95"][1])}
    return out


def repeated_fit_bit_identical(cases: dict) -> bool:
    """A second, independent run (both arms refitted) of the first pair of every case returned bit-identical logits."""
    return bool(all(c["refit_bit_identical"] for c in cases.values()))


def mutation_table(cases: dict) -> dict:
    """For every deliberate defect: do the zero cases, the positive cases and the sign-randomised placebo notice it?"""
    out = {}
    for name, fn in mut.MUTANTS.items():
        z = [score(c["items"], True, fn)["all_within_tolerance"] for c in cases.values() if c["zero"]]
        p = [score(c["items"], False, fn)["all_within_tolerance"] for c in cases.values() if not c["zero"]]
        pos = [c for c in cases.values() if not c["zero"] and "placebo" in c["items"][0]]
        plc = [describe(c["items"], fn)["signed_placebo_d_prob"]["interval_contains_zero"] for c in pos]
        out[name] = {"detected_by_zero_cases": bool(not all(z)), "detected_by_positive_cases": bool(not all(p)),
                     "n_positive_cases_failing": int(sum(not x for x in p)), "n_positive_cases": len(p),
                     "detected": bool(not all(z) or not all(p)),
                     "signed_placebo_interval_contains_zero_in_n_of_cases": [int(sum(plc)), len(plc)]}
    return out


def linear_study(**kw) -> dict:
    cases = linear_items(**kw)
    res = {"cases": {}}
    for name, c in cases.items():
        res["cases"][name] = {"truth": "zero by theorem" if c["zero"] else "closed-form oracle", "pair_kind": c["kind"],
                              "all_pairs_distinct_identity": bool(all(it["distinct_identity"] for it in c["items"])),
                              "all_pairs_identical_under_phi": bool(all(it["same_under_phi"] for it in c["items"])),
                              **score(c["items"], c["zero"]), "summary": describe(c["items"])}
    res["repeated_fit_bit_identical"] = repeated_fit_bit_identical(cases)
    res["mutations"] = mutation_table(cases)
    res["all_cases_within_tolerance"] = bool(all(c["all_within_tolerance"] for c in res["cases"].values()))
    res["all_mutations_detected"] = bool(all(m["detected"] for m in res["mutations"].values()))
    return res


# ------------------------------------------------------------------ TS+LR code path
def covariance(X) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    return X @ np.swapaxes(X, -1, -2) / X.shape[-1]


class CovTSLR:
    """epoch -> sample covariance -> the R40 TS+LR class (C = 1). The covariance map is part of the pipeline."""

    def fit(self, X, y01):
        self.m = tslr_mod.TSLRExact((cfg.TSLR_C_STANDARD,)).fit(covariance(X), np.asarray(y01, dtype=float))
        return self

    def decision_logit(self, X):
        return self.m.decision_logit(covariance(X))[0]


class CovIndepTSLR:
    """The same estimator written independently in R6 (own Karcher iteration, own tangent map)."""

    def fit(self, X, y01):
        c = covariance(X)
        self.ref, _ = indep_tslr.karcher_mean(c, np.ones(len(c)), tol=1e-12)
        self.theta, _ = indep_tslr.logreg_newton(indep_tslr.tangent(c, self.ref), np.asarray(y01, dtype=float),
                                                 np.ones(len(c)), C=cfg.TSLR_C_STANDARD, maxiter=cfg.TSLR_NEWTON_MAXITER)
        return self

    def decision_logit(self, X):
        f = indep_tslr.tangent(covariance(X), self.ref)
        return f @ self.theta[:-1] + self.theta[-1]


def _epochs(rng, n, cls, mix, n_ch, n_t):
    var = np.ones(n_ch)
    var[0], var[1] = (2.2, 0.6) if cls == 1 else (0.6, 2.2)
    return np.einsum("ij,njt->nit", mix, rng.standard_normal((n, n_ch, n_t)) * np.sqrt(var)[None, :, None])


def tslr_study(seed: int = cfg.SYN_SEED, n_participants: int = 6, n_base: int = 60, n_val: int = 20,
               pairs_per_class: int = 3, n_ch: int = 5, n_t: int = 96) -> dict:
    zero_items, pos_err, pos_vals, parts, labs = [], 0.0, [], [], []
    for j in range(1, n_participants + 1):
        rng = np.random.default_rng([syn.SYN_STREAM + 1, seed, j])
        mix = np.linalg.qr(rng.standard_normal((n_ch, n_ch)))[0]
        XS = np.concatenate([_epochs(rng, n_base // 2, c, mix, n_ch, n_t) for c in (0, 1)])
        yS = np.repeat([0, 1], n_base // 2)
        XW = np.concatenate([_epochs(rng, n_val // 2, c, mix, n_ch, n_t) for c in (0, 1)])
        yW = np.repeat([0, 1], n_val // 2)
        for cls in (0, 1):
            for _ in range(pairs_per_class):
                a = _epochs(rng, 1, cls, mix, n_ch, n_t)[0]
                rec = swap.run_pair(CovTSLR, XS, yS, a, -a, cls, XW, yW)  # twin: the polarity-inverted epoch
                zero_items.append({"participant": j, "label": cls, "rec": rec, "truth": dict(oracle.ZERO),
                                   "distinct_identity": swap.digest(a) != swap.digest(-a),
                                   "same_under_phi": swap.digest(covariance(a)) == swap.digest(covariance(-a))})
                b = _epochs(rng, 1, cls, mix, n_ch, n_t)[0]
                e1 = est.endpoints_of(swap.run_pair(CovTSLR, XS, yS, a, b, cls, XW, yW))
                e2 = est.endpoints_of(swap.run_pair(CovIndepTSLR, XS, yS, a, b, cls, XW, yW))
                pos_err = max(pos_err, max(abs(e1[k] - e2[k]) for k in ("d_prob", "d_cal", "abs_prob")))
                pos_vals.append(e1)
                parts.append(j)
                labs.append(cls)
    sc = score(zero_items, True)
    summ = {k: agg.summarise(np.array(parts), np.array(labs), np.array([e[k] for e in pos_vals])) for k in
            ("d_prob", "d_cal", "d_std", "ba", "disagree")}
    return {"Z4_tslr_polarity_twins": {"truth": "zero by theorem (identical covariance matrices)", **sc,
                                       "n_pairs": len(zero_items),
                                       "all_pairs_distinct_identity": bool(all(i["distinct_identity"] for i in zero_items)),
                                       "all_pairs_identical_under_phi": bool(all(i["same_under_phi"] for i in zero_items))},
            "P4_tslr_ordinary_pairs": {"truth": "none in closed form; cross-checked against an independent implementation",
                                       "n_pairs": len(pos_vals), "max_abs_difference_between_implementations_pp": pos_err,
                                       "tolerance_pp": TOL_INDEP_IMPL_PP, "within_tolerance": bool(pos_err <= TOL_INDEP_IMPL_PP),
                                       "summary": {k: {"mean": v["mean"], "ci95": v["ci95"]} for k, v in summ.items()}}}


# ------------------------------------------------------------------ network code path
def network_study(device, model_name: str, seed: int = cfg.SYN_SEED, n_participants: int = 3, n_base: int = 64,
                  n_val: int = 16, pairs_per_kind_class: int = 1, c_keep: int = 4, c_nuis: int = 2, n_t: int = 128,
                  epochs: int = 20, gamma: float = 2.0) -> dict:
    """Twin pairs differ only in channels that the predeclared channel selection phi discards."""
    import torch

    from . import deep
    zero_err, mem_err, aa, pos, parts, labs, ident = 0.0, 0.0, 0.0, [], [], [], True
    n_ch = c_keep + c_nuis
    t = np.arange(n_t) / 128.0
    for j in range(1, n_participants + 1):
        rng = np.random.default_rng([syn.SYN_STREAM + 2, seed, j, sum(model_name.encode())])

        def rows(n, cls):
            x = rng.standard_normal((n, n_ch, n_t))
            amp = 1.2 if cls == 1 else 0.3
            x[:, 0] += amp * np.sin(2 * np.pi * 10.0 * t + rng.uniform(0, 2 * np.pi, (n, 1)))
            x[:, 1] += (1.5 - amp) * np.sin(2 * np.pi * 22.0 * t + rng.uniform(0, 2 * np.pi, (n, 1)))
            return x.astype(np.float32)

        X, y, pairs = [], [], []
        for cls in (0, 1):
            X.append(rows(n_base // 2, cls)); y += [cls] * (n_base // 2)
        for cls in (0, 1):
            X.append(rows(n_val // 2, cls)); y += [cls] * (n_val // 2)
        n0 = n_base + n_val
        for cls in (0, 1):
            for kind in ("twin", "ordinary"):
                for _ in range(pairs_per_kind_class):
                    a = rows(1, cls)
                    b = rows(1, cls)
                    if kind == "twin":
                        b[:, :c_keep] = a[:, :c_keep]  # same retained channels, new nuisance channels
                    X += [a, b]; y += [cls, cls]
                    pairs.append({"a": n0, "b": n0 + 1, "label": cls, "kind": kind})
                    n0 += 2
        Xr, y = np.concatenate(X), np.array(y, dtype=np.int64)
        Xe = Xr[:, :c_keep]  # phi: channel selection, fixed before any fit
        Xe = (Xe - Xe.mean(axis=2, keepdims=True)) / (Xe.std(axis=2, keepdims=True) + 1e-8)
        S, W = np.arange(n_base), np.arange(n_base, n_base + n_val)
        score_idx = np.array([i for p in pairs for i in (p["a"], p["b"])])
        arms = [(pi, x) for pi, p in enumerate(pairs) for x in (p["a"], p["b"])] + [(0, pairs[0]["a"])]
        rws = np.stack([np.concatenate([S, [x]]) for _, x in arms]).astype(np.int64)
        out = deep.train_logits(model_name, torch.as_tensor(Xe, device=device), torch.as_tensor(y, device=device), rws,
                                np.array([pi for pi, _ in arms]), [1000 * j + pi for pi in range(len(pairs))], 77 + j,
                                device, score_idx, W, epochs=epochs)
        sW = np.where(y[W] == 1, 1.0, -1.0)
        for ro in ("final", "es"):
            zT, zW = out[f"z_{ro}_score"], out[f"z_{ro}_val"]
            aa = max(aa, float(np.max(np.abs(zT[-1] - zT[0]))), float(np.max(np.abs(zW[-1] - zW[0]))))
            for pi, p in enumerate(pairs):
                s = 1.0 if p["label"] == 1 else -1.0
                A, B, ia, ib = 2 * pi, 2 * pi + 1, 2 * pi, 2 * pi + 1
                e = est.pair_endpoints(s * zT[A, ia], s * zT[B, ia], s * zT[A, ib], s * zT[B, ib], zW[A], zW[B], sW)
                if p["kind"] == "twin":
                    ident &= swap.digest(Xr[p["a"]]) != swap.digest(Xr[p["b"]]) and swap.digest(Xe[p["a"]]) == swap.digest(Xe[p["b"]])
                    zero_err = max(zero_err, max(abs(e[k]) for k in ("d_prob", "d_logit", "d_cal", "d_std", "ba", "disagree",
                                                                     "abs_prob", "abs_cal")))
                    # exact-match memory on the trained base, built from each arm's own training rows and labels
                    mu = {}
                    for arm, extra in (("A", p["a"]), ("B", p["b"])):
                        tr = np.concatenate([S, [extra]])
                        mu[arm] = syn.ExactMatchMemory().fit(Xr[tr], y[tr]).mu(Xr[[p["a"], p["b"]]])
                    em = est.pair_endpoints(s * (zT[A, ia] + gamma * mu["A"][0]), s * (zT[B, ia] + gamma * mu["B"][0]),
                                            s * (zT[A, ib] + gamma * mu["A"][1]), s * (zT[B, ib] + gamma * mu["B"][1]))
                    tr_ = oracle.memory_on_identical_base(s * zT[A, ia], s * zT[A, ib], gamma)
                    mem_err = max(mem_err, max(abs(em[k] - tr_[k]) for k in tr_))
                elif ro == "final":
                    pos.append(e); parts.append(j); labs.append(p["label"])
    summ = {k: agg.summarise(np.array(parts), np.array(labs), np.array([e[k] for e in pos])) for k in
            ("d_prob", "d_cal", "d_std", "ba", "disagree", "abs_prob")}
    return {"device": str(device), "model": model_name, "epochs": epochs,
            "Z5_network_channel_twins": {"truth": "zero by theorem (identical effective inputs, shared random numbers)",
                                         "max_abs_endpoint": zero_err, "tolerance": cfg.TOL_ZERO_F32_PP,
                                         "within_tolerance": bool(zero_err <= cfg.TOL_ZERO_F32_PP),
                                         "distinct_identity_and_identical_under_phi": bool(ident)},
            "P5_memory_on_trained_network_twins": {"truth": "closed form given the trained base: own-copy margin + gamma",
                                                   "gamma_nats": gamma, "max_abs_error": mem_err,
                                                   "tolerance": cfg.TOL_ORACLE_F64_PP,
                                                   "within_tolerance": bool(mem_err <= cfg.TOL_ORACLE_F64_PP)},
            "ordinary_pairs_descriptive": {k: {"mean": v.get("mean"), "ci95": v.get("ci95")} for k, v in summ.items()},
            "repeated_fit_max_abs_logit_difference": aa, "repeated_fit_bit_identical": bool(aa == 0.0)}
