"""The frozen Lee2019 folds, pairs and validation split (R6-C3 / R7-C6), reused read-only.

* Tasks and pairs: experiments.pmis_r6.lee2019.build_tasks (outcome-blind, metadata only), unmodified.
* Matched base: experiments.pmis_r7.c6.build_plan, unmodified: per participant x held-out run, 5 of the 40 pairs, a
  60-trial clean validation set (30 per class) and a 240-trial training base; arms A, B, C, E per pair and one A/A repeat
  per task. The workflow scores exactly the pairs and split of `lee-convnet-comparison`. The inputs are checked against
  the digests of configs/R6_C3a_PROTOCOL.json and configs/R7_C6_PROTOCOL.json, and the plan commitment against
  configs/R7_C6_PROTOCOL.json and configs/R40_PROTOCOL.json, whenever the reader supplies those historical receipts
  (experiments.runtime.reference_receipts); without receipts the files are only required to exist.
* Development / confirmation split: 18 / 36 participants by a deterministic, metadata-only rule with a fixed seed: the
  participants are ranked by SHA-256("R40|lee2019|dev-confirm|seed=40|participant=<index>") and the first 18 form the
  development set. The rule uses the public participant index only (no signal, no label, no outcome). The assignment is
  computed locally and never written to a summary file; only its SHA-256 commitment is reported.
* n ladder: nested class-balanced subsets of the 240 training trials (rng [SUBSET_STREAM, participant, run, class]).
"""

from __future__ import annotations

import hashlib

import numpy as np

from experiments.pmis_r6 import lee2019
from experiments.pmis_r7 import c6
from experiments.runtime import CONFIG_ROOT, load_protocol, reference_matches, verify_recorded_input

from . import config as cfg

META, COVS, EEG = "lee2019_meta.npz", "lee2019_covs_8_30.npy", "lee2019_eegnet_4_40_128hz.npy"


def frozen_digests() -> dict:
    """Historical digests in force: null unless the reader supplied receipts for the distributed protocols."""
    c3a = load_protocol(CONFIG_ROOT / "R6_C3a_PROTOCOL.json")
    c6p = load_protocol(CONFIG_ROOT / "R7_C6_PROTOCOL.json")
    r40 = load_protocol(cfg.PROTOCOL_JSON)
    if not reference_matches(c3a["feature_sha256"][META], c6p["data_sha256"][META]):
        raise RuntimeError("the supplied receipts disagree on the metadata digest")
    if not reference_matches(c6p["plan"]["commitment"], r40["plan"]["commitment"]):
        raise RuntimeError("the supplied receipts disagree on the R7-C6 plan commitment")
    return {META: c6p["data_sha256"][META], COVS: c3a["feature_sha256"][COVS], EEG: c6p["data_sha256"][EEG],
            "c6_plan_commitment": c6p["plan"]["commitment"] or r40["plan"]["commitment"],
            "split_commitment": r40["split"]["assignment_commitment_sha256"]}


def input_file(name: str):
    return cfg.archive("r6_c3", name)


def verify_input(name: str) -> bool:
    """Check an input against its historical digest (if supplied) BEFORE the file is loaded."""
    if not verify_recorded_input(input_file(name), frozen_digests()[name]):
        raise RuntimeError(f"{name}: SHA-256 differs from the supplied historical receipt")
    return True


def load_meta() -> dict:
    verify_input(META)
    with np.load(input_file(META), allow_pickle=False) as z:
        return {k: z[k] for k in ("subject", "session", "run", "pos", "label")}


def build() -> tuple[dict, list, dict]:
    meta = load_meta()
    tasks = lee2019.build_tasks(meta)
    plan = c6.build_plan(tasks, meta["label"].astype(np.int64))
    plan["commitment"] = c6.commitment(plan)
    if not reference_matches(plan["commitment"], frozen_digests()["c6_plan_commitment"]):
        raise RuntimeError("R7-C6 plan commitment differs from the supplied historical receipt")
    return meta, tasks, plan


# ------------------------------------------------------------------ development / confirmation split
def split(participants) -> dict:
    parts = sorted(int(p) for p in participants)
    if len(parts) != cfg.N_PARTICIPANTS or len(set(parts)) != cfg.N_PARTICIPANTS:
        raise RuntimeError("unexpected participant set")

    def key(p: int) -> str:
        return hashlib.sha256(f"R40|lee2019|dev-confirm|seed={cfg.SPLIT_SEED}|participant={p}".encode()).hexdigest()

    rank = sorted(parts, key=key)
    dev, conf = sorted(rank[:cfg.N_DEV]), sorted(rank[cfg.N_DEV:])
    commit = hashlib.sha256(("dev=" + ",".join(map(str, dev)) + "|confirm=" + ",".join(map(str, conf))).encode()).hexdigest()
    return {"dev": dev, "confirm": conf, "commitment": commit}


def phase_participants(phase: str, participants) -> list[int]:
    sp = split(participants)
    if phase in ("dev", "pilot"):
        return sp["dev"]
    if phase == "confirm":
        return sp["confirm"]
    if phase == "all":
        return sorted(sp["dev"] + sp["confirm"])
    raise ValueError(phase)


# ------------------------------------------------------------------ n ladder
def n_ladder_subsets(group: dict, labels: np.ndarray) -> dict[int, np.ndarray]:
    """Nested class-balanced subsets of the group's 240 training trials: {60: ids, 120: ids, 240: ids}."""
    train = np.asarray(group["train"], dtype=np.int64)
    perm = {}
    for c in (1, 2):
        ids = np.sort(train[labels[train] == c])
        rng = np.random.default_rng([cfg.SUBSET_STREAM, int(group["subject"]), int(group["fold"]), c])
        perm[c] = rng.permutation(ids)
    out = {}
    for n in cfg.TSLR_N_LADDER:
        if n == train.size:
            out[n] = np.sort(train)
        else:
            out[n] = np.sort(np.concatenate([perm[c][:n // 2] for c in (1, 2)]))
    return out
