#!/usr/bin/env python3
"""Lee2019 construct validation of the identity-swap estimator (protocol R40-TARGETED-CONSTRUCT-VALIDATION-v1).

  plan          rebuild the frozen 1,080-pair plan and the development / confirmation split; list the inputs (no fit)
  known-truth   synthetic known-truth study (CPU; network cases also on CUDA when available)
  archive-check earlier `lee-convnet-comparison` / `lee-swap-tslr` predictions through this estimator (CPU)
  tslr          matched-base TS+LR fits for a phase (CPU)
  deep          matched-base network fits for a phase, model and weight decay (CUDA)
  select        development selection on the 18 development participants; writes the local second lock
  analyse       all cells, the confirmation gates, rescaling and archive checks (requires the local second lock)
  gate          print the low-response gates of the final analysis
  ledger        print the compute record of this workspace

Order (the protocol's chronology, enforced locally): known-truth; tslr/deep --phase dev; select; tslr/deep --phase
confirm; archive-check --phase all; analyse. Outputs: per-group arrays in <workspace>/data/r40 (never distribute them),
cohort-level JSON in <workspace>/results. Run through `python -m experiments lee-validation <stage>`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
_threads = "2" if (len(sys.argv) > 1 and sys.argv[1] == "deep") else "1"
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = _threads

import numpy as np  # noqa: E402

from experiments.pmis_r40 import config as cfg  # noqa: E402
from experiments.pmis_r40 import data, report, runners  # noqa: E402
from experiments.pmis_r40 import plan as plan_mod  # noqa: E402
from experiments.pmis_r40 import resources as rs  # noqa: E402
from experiments.runtime import reference_matches  # noqa: E402
from experiments.runtime import write_json as _write_json  # noqa: E402

KT_JSON = cfg.REPORTS / "R40_known_truth_aggregate.json"
EEG_JSON = cfg.REPORTS / "R40_matched_eeg_aggregate.json"
PLAN_JSON = cfg.REPORTS / "R40_plan.json"
STAGE0_JSON = {"dev": cfg.REPORTS / "R40_stage0_archive_dev_aggregate.json",
               "all": cfg.REPORTS / "R40_stage0_archive_all_aggregate.json"}
ARMS = "ABCE"


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def jsonable(x):
    """Strict JSON: numpy scalars and arrays to Python values, non-finite numbers to null (null = undefined)."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, np.generic):
        return jsonable(x.item())
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def write_json(path, obj: dict) -> None:
    _write_json(path, jsonable(obj))
    print("wrote", path)


def context(phase: str):
    meta, _, plan = plan_mod.build()
    labels = meta["label"].astype(np.int64)
    parts = np.unique(meta["subject"])
    sp = plan_mod.split(parts)
    if not reference_matches(sp["commitment"], plan_mod.frozen_digests()["split_commitment"]):
        raise rs.R40Stop("BLOCKED", "split commitment differs from the supplied historical receipt")
    who = plan_mod.phase_participants(phase, parts)
    return meta, labels, plan, sp, who


def weight_decay_grid() -> list[float]:
    """The frozen grid of the recorded run: the timing-only reduction rule removed no setting there."""
    return [float(w) for w in cfg.NET_WD_CANDIDATES]


# ------------------------------------------------------------------ plan (no fit, no outcome)
def cmd_plan(a):
    proto = rs.verify_protocol()
    meta, labels, plan, sp, _ = context("all")
    inputs = {f"data/r6_c3/{n}": plan_mod.input_file(n).is_file() for n in (plan_mod.META, plan_mod.COVS, plan_mod.EEG)}
    out = {"stage": "R40 plan (metadata only; no fit)", "protocol_id": cfg.PROTOCOL_ID,
           "port_manifest_sha256": proto["port_manifest_sha256"], "timestamp_utc": now(),
           "plan": {"commitment": plan["commitment"], "n_pairs": plan["n_pairs"], "n_groups": len(plan["groups"]),
                    "arms_per_group": len(plan["groups"][0]["arms"]), "train": len(plan["groups"][0]["train"]),
                    "clean_validation": len(plan["groups"][0]["val"]), "scored_per_group": len(plan["groups"][0]["T"])},
           "split": {"n_dev": len(sp["dev"]), "n_confirm": len(sp["confirm"]), "assignment_commitment_sha256": sp["commitment"]},
           "historical_receipts_checked": {k: v is not None for k, v in plan_mod.frozen_digests().items()},
           "inputs_present": inputs, "earlier_outputs_present": data.archive_inventory(),
           "outputs_present": {"tslr_groups": len(list(data.tslr_dir().glob("g_*.npz"))) if data.tslr_dir().exists() else 0,
                               **{f"{m}|wd={w:g}": len(list(data.deep_dir(m, w).glob("g_*.npz"))) if data.deep_dir(m, w).exists() else 0
                                  for m in data.C6_MODELS for w in [0.0] + weight_decay_grid()},
                               "local_second_lock": cfg.LOCK2_JSON.exists()}}
    write_json(PLAN_JSON, out)
    print(json.dumps(jsonable(out), indent=1))


# ------------------------------------------------------------------ known truth
def cmd_known_truth(a):
    proto = rs.verify_protocol()
    from experiments.pmis_r40 import known_truth as kt
    out = {"stage": "R40 known-truth validation", "protocol_id": cfg.PROTOCOL_ID,
           "port_manifest_sha256": proto["port_manifest_sha256"], "timestamp_utc": now(),
           "evidence_status": "construction / software / estimator validation on synthetic data; not EEG evidence and not "
                              "evidence of robustness of any decoder",
           "tolerances": proto["tolerances"]}
    with rs.job("known_truth_cpu", "cpu"):
        out["linear"] = kt.linear_study()
        out["tslr_code_path"] = kt.tslr_study()
        import torch
        torch.set_num_threads(2)
        out["network_code_path_cpu_descriptive"] = {m: kt.network_study(torch.device("cpu"), m) for m in ("EEGNet", "Shallow")}
    import torch
    if torch.cuda.is_available() and not a.cpu_only:
        torch_, dev, name = rs.gpu_setup()
        out["gpu"] = name
        with rs.job("known_truth_network_gpu", "gpu") as j:
            j["idle_s"] += rs.wait_for_gpu()["waited_s"]
            out["network_code_path_gpu"] = {m: kt.network_study(dev, m) for m in ("EEGNet", "Shallow")}
    else:
        out["network_code_path_gpu"] = {"status": "NOT_RUN", "reason": "CUDA not available" if not a.cpu_only else "--cpu-only"}
    net = out["network_code_path_gpu"]
    net_ok = all(isinstance(v, dict) and v.get("Z5_network_channel_twins", {}).get("within_tolerance")
                 and v.get("P5_memory_on_trained_network_twins", {}).get("within_tolerance")
                 and v.get("repeated_fit_bit_identical") for v in net.values()) if "status" not in net else False
    t = out["tslr_code_path"]
    checks = {"linear_zero_and_oracle_cases_within_tolerance": out["linear"]["all_cases_within_tolerance"],
              "all_deliberate_defects_detected": out["linear"]["all_mutations_detected"],
              "linear_repeated_fit_bit_identical": out["linear"]["repeated_fit_bit_identical"],
              "tslr_twin_zero_within_tolerance": t["Z4_tslr_polarity_twins"]["all_within_tolerance"],
              "tslr_independent_implementation_within_tolerance": t["P4_tslr_ordinary_pairs"]["within_tolerance"],
              "network_gpu_twin_zero_memory_oracle_and_repeat": bool(net_ok)}
    out["checks"] = checks
    out["known_truth_status"] = "PASSED" if all(checks.values()) else "FAILED"
    if "status" in net:
        out["status_note"] = ("the protocol requires the CUDA network cases; without them the status is FAILED by rule, "
                              "whatever the other checks show")
    write_json(KT_JSON, out)
    print(json.dumps({"known_truth_status": out["known_truth_status"], **checks}, indent=1))


# ------------------------------------------------------------------ archive check (Stage 0)
def summarise_cells(cells_: dict, standard_of=None, alpha=cfg.ALPHA_ONE_SIDED) -> dict:
    out = {}
    for name, recs in cells_.items():
        std = standard_of(name) if standard_of else None
        out[name] = report.cell_summary(recs, cells_.get(std) if std and std != name else None, alpha) if recs else {"n_pairs": 0}
    return out


def es_standard(n: str):
    return n.rsplit("|", 1)[0] + "|final" if n.endswith("|es") else None


def cmd_archive_check(a):
    proto = rs.verify_protocol(confirm=(a.phase == "all"))
    with rs.job(f"stage0_archive_{a.phase}", "cpu"):
        meta, labels, plan, sp, who = context(a.phase)
        cells_ = data.stage0_records(plan, labels, who)
        out = {"stage": "R40 Stage 0: earlier predictions through the R40 estimator", "phase": a.phase,
               "port_manifest_sha256": proto["port_manifest_sha256"], "timestamp_utc": now(), "n_participants": len(who),
               "plan_commitment": plan["commitment"],
               "source": "this workspace's lee-convnet-comparison fits (base 240 + 60) and lee-swap-tslr exact optimum "
                         "(base 300, not the matched base); historical only if their bytes match supplied receipts",
               "not_recoverable_from_archive": ["d_cal", "d_std", "abs_cal", "abs_std (no validation predictions or logits "
                                                "were stored)", "clean_ba for TS+LR (whole-run predictions were not stored)"],
               "cells": summarise_cells(cells_, es_standard)}
    write_json(STAGE0_JSON[a.phase], out)


# ------------------------------------------------------------------ fits
def cmd_tslr(a):
    proto = rs.verify_protocol(confirm=(a.phase == "confirm"))
    try:
        os.nice(10)
    except OSError:
        pass
    meta, labels, plan, sp, who = context(a.phase)
    groups = runners.groups_of(plan, who)
    covs = data.load_covs()
    with rs.job(f"tslr_{a.phase}", "cpu", workers=a.workers):
        rs.log(f"TS+LR {a.phase}: {len(groups)} groups, {a.workers} workers, package {proto['port_manifest_sha256'][:12]}")
        info = runners.run_tslr(groups, covs, labels, data.tslr_dir(), plan["commitment"], a.workers, rs.log)
    rs.log(f"TS+LR {a.phase} done: {info}")


def cmd_deep(a):
    confirm = a.phase == "confirm"
    proto = rs.verify_protocol(confirm=confirm)
    wd = float(a.wd)
    rs.stop(wd == 0.0 or wd in weight_decay_grid(), f"weight decay {wd:g} is not in the frozen grid")
    if confirm and wd != 0.0:
        sel = proto["lock2"]["selection"][a.model]["selected"]
        rs.stop(sel is not None and f"wd={wd:g}|" in sel,
                "confirmation runs are limited to the standard recipe and the locally locked candidate")
    meta, labels, plan, sp, who = context(a.phase)
    groups = runners.groups_of(plan, who)
    todo = [g for g in groups if not (data.deep_dir(a.model, wd) / f"g_{g['subject']}_{g['fold']}.npz").exists()]
    if not todo:
        print("nothing to do")
        return
    torch, dev, name = rs.gpu_setup()
    x = data.load_eeg()
    X, y01 = torch.as_tensor(x, device=dev), torch.as_tensor(labels - 1, device=dev)
    with rs.job(f"deep_{a.phase}_{a.model}_{runners.wd_tag(wd)}", "gpu") as j:
        st = rs.wait_for_gpu()
        j["idle_s"] += st["waited_s"]
        rs.log(f"{a.model} {runners.wd_tag(wd)} {a.phase}: {len(todo)} groups to fit on {name}")
        info = runners.run_deep(a.model, wd, groups, X, y01, dev, data.deep_dir(a.model, wd), plan["commitment"], rs.log,
                                rs.wait_for_gpu, lambda t: x[t])
        j["idle_s"] += info["wait_s"]
    rs.log(f"{a.model} {runners.wd_tag(wd)} {a.phase} done: {info}")


# ------------------------------------------------------------------ loading cells
def load_cells(plan, labels, who, arm_scale=None):
    """Every cell that is complete for the given participants: ({cell: records}, diagnostics, [missing settings])."""
    groups = runners.groups_of(plan, who)
    cells_, diag, missing = {}, {}, []
    if data.have_all(data.tslr_dir(), groups):
        r, d = runners.load_tslr_cells(groups, labels, data.tslr_dir(), arm_scale)
        cells_.update(r)
        diag["TSLR"] = d
    else:
        missing.append("TSLR")
    for model in data.C6_MODELS:
        for wd in [0.0] + list(cfg.NET_WD_CANDIDATES):
            if data.have_all(data.deep_dir(model, wd), groups):
                r, d = runners.load_deep_cells(model, wd, groups, labels, data.deep_dir(model, wd), arm_scale)
                cells_.update(r)
                diag[f"{model}|wd={wd:g}"] = d
            else:
                missing.append(f"{model}|wd={wd:g}")
    return cells_, diag, missing


def pipeline_of(cell: str) -> str:
    return cell.split("|", 1)[0]


def standard_of(cell: str) -> str:
    return runners.STANDARD[pipeline_of(cell)]


def role_of(cell: str, grid) -> str:
    p = pipeline_of(cell)
    if cell == runners.STANDARD[p]:
        return "standard"
    return "candidate" if cell in runners.candidate_cells(p, grid) else "descriptive"


def solver_ok(cell: str, diag: dict) -> bool:
    return pipeline_of(cell) != "TSLR" or diag["TSLR"]["cells"][cell]["solver"] == "CONVERGED"


# ------------------------------------------------------------------ development selection (local lock 2)
def cmd_select(a):
    proto = rs.verify_protocol()
    rs.stop(not cfg.LOCK2_JSON.exists(), "the local second lock already exists; it is never rewritten")
    with rs.job("dev_select", "cpu"):
        meta, labels, plan, sp, who = context("dev")
        grid = weight_decay_grid()
        cells_, diag, missing = load_cells(plan, labels, who)
        need = ["TSLR"] + [f"{m}|wd={w:g}" for m in data.C6_MODELS for w in [0.0] + grid]
        rs.stop(not [n for n in need if n in missing], f"development fits incomplete: {[n for n in need if n in missing]}")
        selection = {}
        for p in cfg.PIPELINES:
            cands = {c: cells_[c] for c in runners.candidate_cells(p, grid) if solver_ok(c, diag)}
            selection[p] = report.dev_select(cands, cells_[runners.STANDARD[p]])
            selection[p]["standard_cell"] = runners.STANDARD[p]
            selection[p]["candidates_excluded_solver_not_converged"] = [c for c in runners.candidate_cells(p, grid)
                                                                        if not solver_ok(c, diag)]
        runs = ["tslr --phase confirm"] + [f"deep --phase confirm --model {m} --wd 0" for m in data.C6_MODELS]
        for m in data.C6_MODELS:
            sel = selection[m]["selected"]
            if sel and "wd=0|" not in sel:
                runs.append(f"deep --phase confirm --model {m} --wd {sel.split('wd=')[1].split('|')[0]}")
        lock = {"status": "LOCKED", "protocol_id": cfg.PROTOCOL_ID, "locked_utc": now(),
                "port_manifest_sha256": proto["port_manifest_sha256"], "development_participants": len(who),
                "split_commitment": sp["commitment"], "weight_decay_grid": grid, "selection": selection,
                "confirmation_runs": runs,
                "confirmation_analysis": "experiments.pmis_r40.report.low_response_gate on the 36 sealed participants, for "
                                         "the selected candidate of each pipeline against that pipeline's standard cell; "
                                         "margins, alpha and the intersection-union rule are those of the frozen protocol",
                "sealed_until_this_lock": "every outcome of the 36 confirmation participants (new fits and the Stage 0 "
                                          "reading of their earlier predictions)",
                "ledger_at_lock": rs.ledger_totals()}
    write_json(cfg.LOCK2_JSON, lock)
    print(json.dumps({p: (s["selected"], s["status"]) for p, s in selection.items()}, indent=1))


# ------------------------------------------------------------------ final analysis
def cmd_analyse(a):
    proto = rs.verify_protocol(confirm=True)
    lock2 = proto["lock2"]
    with rs.job("final_analysis", "cpu"):
        meta, labels, plan, sp, _ = context("all")
        grid = [float(w) for w in lock2["weight_decay_grid"]]
        sets = {"dev": sp["dev"], "confirm": sp["confirm"], "all": sorted(sp["dev"] + sp["confirm"])}
        loaded = {k: load_cells(plan, labels, v) for k, v in sets.items()}
        out = {"stage": "R40 matched-base Lee2019 validation", "protocol_id": cfg.PROTOCOL_ID,
               "port_manifest_sha256": proto["port_manifest_sha256"], "timestamp_utc": now(),
               "plan_commitment": plan["commitment"], "split_commitment": sp["commitment"],
               "participants": {k: len(v) for k, v in sets.items()}, "weight_decay_grid": grid,
               "alpha_one_sided": cfg.ALPHA_ONE_SIDED, "amendments_in_force": len(proto["amendments"]),
               "units": {"d_prob, d_cal, abs_prob, abs_cal": "probability points", "d_logit": "nats",
                         "d_std, abs_std": "validation SD units", "ba, clean_ba": "balanced-accuracy points",
                         "gain, loss, disagree": "% of the pair's two scored trials"}}
        cells_out = {}
        for name in sorted({c for k in loaded for c in loaded[k][0]}):
            row = {"pipeline": pipeline_of(name), "role": role_of(name, grid), "source": "new fit (matched base 240 + 60)",
                   "sets": {}}
            for k, (cs, _, _) in loaded.items():
                if name in cs:
                    row["sets"][k] = report.cell_summary(cs[name], cs.get(standard_of(name)) if name != standard_of(name) else None,
                                                         cfg.ALPHA_ONE_SIDED)
            cells_out[name] = row
        out["cells"] = cells_out
        out["diagnostics"] = {k: loaded[k][1] for k in loaded}
        out["settings_not_run_for_set"] = {k: loaded[k][2] for k in loaded}
        allc, conf = loaded["all"][0], loaded["confirm"][0]
        # ---- low-response gates (sealed confirmation participants)
        low = {}
        for p in cfg.PIPELINES:
            sel, std = lock2["selection"][p]["selected"], runners.STANDARD[p]
            rs.stop(std in conf, f"confirmation fits of the standard cell {std} are missing")
            ref = {k: v for k, v in report.low_response_gate(conf[std], conf[std])["criteria"].items() if "noninferior" not in k}
            low[p] = {"standard_cell": std, "selected_candidate": sel,
                      "development_selection_status": lock2["selection"][p]["status"],
                      "standard_cell_reading_same_margins": {"criteria": ref, "note": "descriptive: the standard recipe against "
                                                             "the same margins (FAIL_EXCEEDS = a response beyond the margin is established)"}}
            if sel is None:
                low[p]["gate"] = "NOT_EVALUABLE"
                low[p]["reason"] = "no candidate met the development eligibility rule"
            elif sel not in conf:
                low[p]["gate"] = "NOT_EVALUABLE"
                low[p]["reason"] = "confirmation fits of the selected candidate are missing"
            else:
                low[p].update(report.low_response_gate(conf[sel], conf[std]))
        out["low_response"] = low
        est_ = [p for p in cfg.PIPELINES if low[p].get("gate") == "ESTABLISHED"]
        out["low_response_status"] = ("EMPIRICAL_LOW_RESPONSE_ESTABLISHED:" + ",".join(est_)) if est_ \
            else "NO_EMPIRICAL_LOW_RESPONSE_ESTABLISHED"
        # ---- matched-base comparisons between pipelines (descriptive, all participants)
        comp = {}
        S = runners.STANDARD
        pairs = {"EEGNet_final - TSLR": (S["EEGNet"], S["TSLR"]), "Shallow_final - TSLR": (S["Shallow"], S["TSLR"]),
                 "Shallow_final - EEGNet_final": (S["Shallow"], S["EEGNet"]),
                 "EEGNet_es - TSLR": ("EEGNet|wd=0|es", S["TSLR"]), "Shallow_es - TSLR": ("Shallow|wd=0|es", S["TSLR"]),
                 "EEGNet_es - EEGNet_final": ("EEGNet|wd=0|es", S["EEGNet"]),
                 "Shallow_es - Shallow_final": ("Shallow|wd=0|es", S["Shallow"])}
        for name, (x, y) in pairs.items():
            if x in allc and y in allc:
                comp[name] = report.compare_cells(allc[x], allc[y])
        out["matched_base_comparisons_all_participants"] = comp
        out["tslr_one_step"] = {c: report.one_step_agreement(allc[c]) for c in allc if pipeline_of(c) == "TSLR"}
        # ---- post-hoc positive rescaling of the SAME predictions (all participants)
        resc = {}
        variants = {f"all arms x{c:g}": {k: c for k in ARMS} for c in cfg.RESCALE_FACTORS if c != 1.0}
        cA, cB = cfg.RESCALE_ASYMMETRIC
        variants[f"arm A x{cA:g}, arm B x{cB:g}"] = {"A": cA, "B": cB, "C": cA, "E": cB}
        scaled = {v: load_cells(plan, labels, sets["all"], sc)[0] for v, sc in variants.items()}
        targets = set(S.values()) | {"EEGNet|wd=0|es", "Shallow|wd=0|es"} | set(runners.candidate_cells("TSLR")) | \
            {low[p]["selected_candidate"] for p in cfg.PIPELINES if low[p]["selected_candidate"]}
        for c in sorted(t for t in targets if t in allc):
            resc[c] = report.rescale_report(allc[c], {v: scaled[v][c] for v in variants})
        out["rescaling_check_all_participants"] = resc
        # ---- earlier fits: reproduction of the standard network fits, and Stage 0 on all participants
        allg = runners.groups_of(plan, sets["all"])
        out["archive_reproduction"] = {m: runners.compare_with_archive(m, allg, data.deep_dir(m, 0.0), cfg.archive("r7_c6", "groups"))
                                       for m in data.C6_MODELS if data.have_all(data.deep_dir(m, 0.0), allg)}
        out["archive_reproduction_scope"] = ("against this workspace's lee-convnet-comparison outputs; equal to the original "
                                             "study's archive only if those outputs match supplied historical receipts")
        st0 = {k: data.stage0_records(plan, labels, v) for k, v in sets.items()}
        out["stage0_archive"] = {k: summarise_cells(v, es_standard) for k, v in st0.items()}
        arch = st0["all"]
        agree = {}
        for m in data.C6_MODELS:
            for ro in cfg.NET_READOUTS:
                new, old = allc.get(f"{m}|wd=0|{ro}"), arch.get(f"archive:{m}|wd=0|{ro}")
                if new and old:
                    by = {r["k"]: r for r in old}
                    agree[f"{m}|{ro}"] = {k: float(max(abs(r[k] - by[r["k"]][k]) for r in new))
                                          for k in ("d_prob", "ba", "disagree", "clean_ba")}
        out["new_vs_archived_same_fits_max_abs_pair_difference"] = agree
        if S["TSLR"] in allc:
            out["tslr_base_240_minus_archived_base_300_same_pairs"] = report.compare_cells(
                allc[S["TSLR"]], arch["archive:TSLR|C=1|n=300"], keys=("d_prob", "ba", "disagree", "abs_prob"))
    out["compute"] = rs.ledger_totals()
    write_json(EEG_JSON, out)
    print(json.dumps({"low_response_status": out["low_response_status"], "gates": {p: low[p].get("gate") for p in low},
                      "compute": out["compute"]}, indent=1))


def cmd_gate(a):
    rs.stop(EEG_JSON.exists(), "run `analyse` first")
    out = json.loads(EEG_JSON.read_text())
    print(json.dumps({"low_response_status": out["low_response_status"],
                      "gates": {p: {"standard_cell": v["standard_cell"], "selected_candidate": v["selected_candidate"],
                                    "development_selection_status": v["development_selection_status"],
                                    "gate": v.get("gate"), "criteria": {k: c.get("status") for k, c in v.get("criteria", {}).items()}}
                                for p, v in out["low_response"].items()}}, indent=1))


def cmd_ledger(a):
    print(json.dumps(rs.ledger_totals(), indent=1))


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m experiments lee-validation", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan", help="rebuild the plan and split; list inputs and outputs").set_defaults(fn=cmd_plan)
    s = sub.add_parser("known-truth", help="synthetic known-truth study")
    s.add_argument("--cpu-only", action="store_true", help="skip the CUDA network cases (the status is then FAILED by rule)")
    s.set_defaults(fn=cmd_known_truth)
    s = sub.add_parser("archive-check", help="earlier predictions through this estimator")
    s.add_argument("--phase", choices=("dev", "all"), required=True)
    s.set_defaults(fn=cmd_archive_check)
    s = sub.add_parser("tslr", help="matched-base TS+LR fits (CPU)")
    s.add_argument("--phase", choices=("dev", "confirm"), required=True)
    s.add_argument("--workers", type=int, default=4)
    s.set_defaults(fn=cmd_tslr)
    s = sub.add_parser("deep", help="matched-base network fits (CUDA; choose the device with --cuda-device)")
    s.add_argument("--phase", choices=("dev", "confirm"), required=True)
    s.add_argument("--model", choices=data.C6_MODELS, required=True)
    s.add_argument("--wd", required=True, help="weight decay: 0 or a value of the frozen grid (1, 10, 100)")
    s.set_defaults(fn=cmd_deep)
    sub.add_parser("select", help="development selection; writes the local second lock").set_defaults(fn=cmd_select)
    sub.add_parser("analyse", help="final analysis (requires the local second lock)").set_defaults(fn=cmd_analyse)
    sub.add_parser("gate", help="print the low-response gates").set_defaults(fn=cmd_gate)
    sub.add_parser("ledger", help="print the compute record").set_defaults(fn=cmd_ledger)
    return ap


def main(argv=None) -> None:
    args = parser().parse_args(argv)
    try:
        args.fn(args)
    except rs.R40Stop as e:
        rs.log(f"STOP {e.status}: {e.message}")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
