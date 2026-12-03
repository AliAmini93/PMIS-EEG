"""SYNTHETIC fixtures for the Lee2019 validation tests: fake Lee2019-shaped metadata, SPD matrices and epochs.

No real EEG, no participant data and no outcome of any study: every array is drawn from a seeded generator here.
"""

import numpy as np

from experiments.pmis_r6 import lee2019
from experiments.pmis_r7 import c6


def fake_meta(n_subj=2, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(1, n_subj + 1):
        for r in range(4):
            labs = rng.permutation(np.r_[np.ones(50, int), 2 * np.ones(50, int)])
            for p in range(100):
                rows.append((s, 1 + r // 2, r, p, labs[p]))
    a = np.array(rows)
    return {"subject": a[:, 0], "session": a[:, 1], "run": a[:, 2], "pos": a[:, 3], "label": a[:, 4]}


def fake_covs(label, p=6, seed=1):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((label.size, p, 3 * p))
    c = a @ np.swapaxes(a, 1, 2) / (3 * p) + 0.1 * np.eye(p)
    c[label == 2] += 0.6 * np.diag(np.linspace(0.2, 1.8, p))
    return c


def fake_eeg(label, n_ch=4, n_t=128, seed=2):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((label.size, n_ch, n_t))
    t = np.arange(n_t) / 128.0
    amp = np.where(label == 2, 1.2, 0.3)[:, None]
    x[:, 0] += amp * np.sin(2 * np.pi * 10.0 * t + rng.uniform(0, 2 * np.pi, (label.size, 1)))
    return x.astype(np.float32)


def fake_plan(n_subj=2, seed=0):
    meta = fake_meta(n_subj, seed)
    labels = meta["label"].astype(np.int64)
    plan = c6.build_plan(lee2019.build_tasks(meta), labels)
    plan["commitment"] = c6.commitment(plan)
    return meta, labels, plan
