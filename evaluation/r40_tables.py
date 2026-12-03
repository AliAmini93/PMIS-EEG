#!/usr/bin/env python3
"""Table and figure data of the Lee2019 construct validation, from THIS workspace's own outputs only.

Reads <workspace>/results/R40_known_truth_aggregate.json and R40_matched_eeg_aggregate.json (written by
`python -m experiments lee-validation known-truth` and `... analyse`) and writes

  <workspace>/results/R40_manuscript_items.json  values behind Table 3c, Tables S44-S51 and Section 3.9, each with the
                                                 JSON path it was read from
  <workspace>/results/R40_fig_S8_data.json       the plotted values of the three Figure S8 panels
  --figure PATH                                  optionally, a vector rendering of Figure S8 (axes scale to the data)

No value is distributed with the package: everything here is read from the reader's own runs, so the numbers agree with
the article only to the extent that those runs reproduce the original fits (see experiments/WORKFLOWS.md).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.runtime import RUN_ROOT, write_json

RESULTS = RUN_ROOT / "results"
KT_NAME, EEG_NAME = "R40_known_truth_aggregate.json", "R40_matched_eeg_aggregate.json"

STD_CELLS = ["TSLR|C=1|n=240", "EEGNet|wd=0|final", "EEGNet|wd=0|es", "Shallow|wd=0|final", "Shallow|wd=0|es"]
LADDER = [("TSLR|C=0.0001|n=240", 1e-4), ("TSLR|C=0.01|n=240", 1e-2), ("TSLR|C=1|n=240", 1.0), ("TSLR|C=100|n=240", 100.0)]
STANDARD = {"TSLR": "TSLR|C=1|n=240", "EEGNet": "EEGNet|wd=0|final", "Shallow": "Shallow|wd=0|final"}
KT_CASES = [("Z1_ridge_phi_twins", "zero"), ("Z2_logistic_newton_phi_twins", "zero"), ("Z3_memory_keyed_on_phi_twins", "zero"),
            ("P1_ridge_phi_ordinary", "ordinary"), ("P2_memory_gamma_0.5_ordinary", "ordinary"),
            ("P2_memory_gamma_2_ordinary", "ordinary"), ("P2_memory_gamma_8_ordinary", "ordinary"),
            ("P3_memory_gamma_0.5_twins", "twin"), ("P3_memory_gamma_2_twins", "twin"), ("P3_memory_gamma_8_twins", "twin")]
DEFECTS = ["arm_sign_flip", "swapped_class_sign", "one_arm_only", "unit_error_fraction_not_points", "one_direction_only",
           "temperature_fitted_on_scored_trials", "additive_bias_5pp"]
CRITERIA = ["calibrated_signed_d_within_margin", "signed_ba_contrast_within_margin", "absolute_disagreement_below_margin",
            "calibrated_absolute_response_below_margin", "clean_ba_noninferior_to_standard", "calibration_identified"]


def get(obj, path: str):
    for part in path.split("/"):
        obj = obj[part]
    return obj


class Items:
    def __init__(self, kt: dict, eeg: dict):
        self.src = {KT_NAME: kt, EEG_NAME: eeg}
        self.items: dict[str, list[dict]] = {}

    def add(self, item: str, label: str, name: str, path: str):
        try:
            value = get(self.src[name], path)
        except (KeyError, TypeError):
            value, missing = None, True
        else:
            missing = False
        self.items.setdefault(item, []).append({"label": label, "source": f"{name}:{path}", "value": value,
                                                **({"missing": True} if missing else {})})
        return value


def cells_with(eeg: dict, which: str) -> list[str]:
    return [c for c, row in eeg["cells"].items() if which in row["sets"]]


def build_items(kt: dict, eeg: dict) -> dict:
    it = Items(kt, eeg)
    E = EEG_NAME
    # ---- Table 3c: five matched-base cells, all participants
    for c in STD_CELLS:
        for k in ("d_prob", "d_std", "ba", "disagree"):
            it.add("Table 3c", f"{c} | {k}", E, f"cells/{c}/sets/all/endpoints/{k}")
        it.add("Table 3c", f"{c} | placebo disagree", E, f"cells/{c}/sets/all/placebo/disagree")
    # ---- Table S44: known truth (cases, TS+LR and network code paths)
    for key, _ in KT_CASES:
        base = f"linear/cases/{key}"
        for k in ("d_prob", "ba"):
            it.add("Table S44", f"{key} | {k}", KT_NAME, f"{base}/summary/{k}")
        for k in ("d_prob", "d_cal"):
            it.add("Table S44", f"{key} | max abs error {k}", KT_NAME, f"{base}/max_abs_error/{k}")
    it.add("Table S44", "Z4 TS+LR polarity twins", KT_NAME, "tslr_code_path/Z4_tslr_polarity_twins")
    it.add("Table S44", "P4 TS+LR ordinary pairs", KT_NAME, "tslr_code_path/P4_tslr_ordinary_pairs")
    for net in ("EEGNet", "Shallow"):
        it.add("Table S44", f"{net} network code path (CUDA)", KT_NAME, f"network_code_path_gpu/{net}")
    it.add("Table S44", "checks", KT_NAME, "checks")
    it.add("Table S44", "known_truth_status", KT_NAME, "known_truth_status")
    # ---- Table S45: deliberate defects
    for k in DEFECTS:
        it.add("Table S45", k, KT_NAME, f"linear/mutations/{k}")
    # ---- Tables S46 / S47: every cell run on all participants
    for c in cells_with(eeg, "all"):
        for k in ("d_prob", "d_cal", "d_std", "abs_cal"):
            it.add("Table S46", f"{c} | {k}", E, f"cells/{c}/sets/all/endpoints/{k}")
        it.add("Table S46", f"{c} | calibration", E, f"cells/{c}/sets/all/calibration")
        for k in ("ba", "gain", "loss", "disagree", "clean_ba"):
            it.add("Table S47", f"{c} | {k}", E, f"cells/{c}/sets/all/endpoints/{k}")
        if "placebo" in eeg["cells"][c]["sets"]["all"] and eeg["cells"][c]["sets"]["all"]["placebo"]:
            for k in ("ba", "disagree"):
                it.add("Table S47", f"{c} | placebo {k}", E, f"cells/{c}/sets/all/placebo/{k}")
    # ---- Table S48: matched-base comparisons
    for k in eeg.get("matched_base_comparisons_all_participants", {}):
        it.add("Table S48", k, E, f"matched_base_comparisons_all_participants/{k}")
    it.add("Table S48", "TS+LR base 240 minus earlier base 300 (same pairs)", E,
           "tslr_base_240_minus_archived_base_300_same_pairs")
    # ---- Table S49: rescaling of the same predictions
    for c in eeg.get("rescaling_check_all_participants", {}):
        it.add("Table S49", c, E, f"rescaling_check_all_participants/{c}")
    # ---- Table S50: development selection (18 development participants)
    for p, std in STANDARD.items():
        it.add("Table S50", f"{p} | development selection status", E, f"low_response/{p}/development_selection_status")
        it.add("Table S50", f"{p} | selected candidate", E, f"low_response/{p}/selected_candidate")
    for c, row in eeg["cells"].items():
        if row.get("role") == "candidate" and "dev" in row["sets"]:
            for k in ("d_prob", "d_cal", "ba", "disagree", "clean_ba"):
                it.add("Table S50", f"{c} | dev {k}", E, f"cells/{c}/sets/dev/endpoints/{k}")
            it.add("Table S50", f"{c} | dev placebo disagree", E, f"cells/{c}/sets/dev/placebo/disagree")
            it.add("Table S50", f"{c} | dev clean BA minus standard", E, f"cells/{c}/sets/dev/clean_ba_minus_standard")
            it.add("Table S50", f"{c} | dev calibration", E, f"cells/{c}/sets/dev/calibration")
    # ---- Table S51: confirmation gates of the locked candidates
    for p in STANDARD:
        g = eeg["low_response"][p]
        it.add("Table S51", f"{p} | gate", E, f"low_response/{p}/gate")
        if g.get("selected_candidate") and "criteria" in g:
            for k in CRITERIA:
                it.add("Table S51", f"{p} | {k}", E, f"low_response/{p}/criteria/{k}")
                if k in g["standard_cell_reading_same_margins"]["criteria"]:
                    it.add("Table S51", f"{p} | standard recipe, same margins | {k}", E,
                           f"low_response/{p}/standard_cell_reading_same_margins/criteria/{k}")
            it.add("Table S51", f"{p} | excess over the no-exposure floor (descriptive)", E,
                   f"low_response/{p}/descriptive_not_gating/excess_over_no_exposure_floor")
    it.add("Table S51", "low_response_status", E, "low_response_status")
    # ---- Section 3.9 / S9: further values quoted in the text
    for k in ("participants", "archive_reproduction", "new_vs_archived_same_fits_max_abs_pair_difference", "tslr_one_step",
              "stage0_archive", "compute"):
        it.add("Section 3.9 and S9", k, E, k)
    for c in STD_CELLS:
        for st in ("dev", "confirm"):
            it.add("Section 3.9 and S9", f"{c} | {st}", E, f"cells/{c}/sets/{st}/endpoints")
    return it.items


def figure_data(kt: dict, eeg: dict) -> dict:
    a = []
    for key, kind in KT_CASES:
        s = kt["linear"]["cases"][key]["summary"]["d_prob"]
        a.append({"case": key, "kind": kind, "true_d": s["truth_mean"], "measured_d": s["mean"], "ci95": s["ci95"],
                  "max_abs_error_d": kt["linear"]["cases"][key]["max_abs_error"]["d_prob"]})
    b = []
    for c in STD_CELLS:
        s = eeg["cells"][c]["sets"]["all"]
        b.append({"cell": c, "own_copy": {k: s["endpoints"]["disagree"][k] for k in ("mean", "ci95")},
                  "placebo": {k: s["placebo"]["disagree"][k] for k in ("mean", "ci95")}})
    c_ = []
    for cid, C in LADDER:
        s = eeg["cells"][cid]["sets"]["all"]["endpoints"]
        c_.append({"cell": cid, "C": C, "signed_ba": {k: s["ba"][k] for k in ("mean", "ci95")},
                   "clean_ba": {k: s["clean_ba"][k] for k in ("mean", "ci95")}})
    return {"units": {"a": "probability points", "b": "% of scored trials", "c": "balanced-accuracy points"},
            "a_known_truth": a, "b_disagreement_own_vs_placebo": b, "c_tslr_penalty_ladder": c_}


def render(fd: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8.5, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    col = {"TSLR": "#0072B2", "EEGNet": "#D55E00", "Shallow": "#009E73"}
    fig, axes = plt.subplots(1, 4, figsize=(15 / 2.54 * 1.6, 2.6), gridspec_kw={"width_ratios": [1.1, 1.3, 0.8, 0.8]})
    ax = axes[0]
    for r in fd["a_known_truth"]:
        mk = {"zero": "x", "ordinary": "o", "twin": "D"}[r["kind"]]
        ax.plot([r["true_d"]] * 2, r["ci95"], color="#4d4d4d", lw=0.9)
        ax.plot([r["true_d"]], [r["measured_d"]], marker=mk, ls="none", color="#1a1a1a",
                mfc="white" if r["kind"] == "twin" else "#1a1a1a")
    lim = ax.get_xlim()[0], max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot(lim, lim, color="#8c8c8c", lw=0.7, ls="--")
    ax.set_xlabel("true d (probability points)")
    ax.set_ylabel("measured d (probability points)")
    ax.set_title("a  Known truth (synthetic)", loc="left")
    ax = axes[1]
    for y, r in enumerate(reversed(fd["b_disagreement_own_vs_placebo"])):
        c = col[r["cell"].split("|")[0]]
        for v, dy, cc, mk in ((r["own_copy"], 0.14, c, "o"), (r["placebo"], -0.14, "#8a8984", "x")):
            ax.plot(v["ci95"], [y + dy] * 2, color=cc, lw=0.9)
            ax.plot([v["mean"]], [y + dy], marker=mk, color=cc, ls="none")
    ax.set_yticks(range(len(fd["b_disagreement_own_vs_placebo"])))
    ax.set_yticklabels([r["cell"] for r in reversed(fd["b_disagreement_own_vs_placebo"])], fontsize=7)
    ax.set_xlabel("disagreement (% of scored trials)")
    ax.set_title("b  Own copy (o) vs placebo (x)", loc="left")
    for ax, key, lab in ((axes[2], "signed_ba", "signed BA contrast"), (axes[3], "clean_ba", "clean BA")):
        for r in fd["c_tslr_penalty_ladder"]:
            ax.plot([r["C"]] * 2, r[key]["ci95"], color=col["TSLR"], lw=0.9)
            ax.plot([r["C"]], [r[key]["mean"]], marker="o", color=col["TSLR"], ls="none")
        ax.set_xscale("log")
        ax.set_xlabel("C (TS+LR, n = 240)")
        ax.set_ylabel(lab + " (BA points)")
    axes[2].set_title("c  Penalty ladder", loc="left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"Creator": "PMIS-EEG", "Producer": None, "CreationDate": None})
    print("wrote", path)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m experiments lee-validation-tables", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figure", type=Path, help="also render Figure S8 to this PDF path")
    a = ap.parse_args(argv)
    paths = {n: RESULTS / n for n in (KT_NAME, EEG_NAME)}
    for n, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"missing {n}: run `python -m experiments lee-validation known-truth` and `... analyse` first")
    kt, eeg = (json.loads(paths[n].read_text()) for n in (KT_NAME, EEG_NAME))
    write_json(RESULTS / "R40_manuscript_items.json", {"note": "values read from this workspace's own outputs",
                                                       "items": build_items(kt, eeg)})
    fd = figure_data(kt, eeg)
    write_json(RESULTS / "R40_fig_S8_data.json", fd)
    print("wrote", RESULTS / "R40_manuscript_items.json", "and", RESULTS / "R40_fig_S8_data.json")
    if a.figure:
        render(fd, a.figure)


if __name__ == "__main__":
    main()
