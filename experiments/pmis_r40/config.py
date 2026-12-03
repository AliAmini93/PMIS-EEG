"""Frozen configuration of the Lee2019 construct validation (protocol R40-TARGETED-CONSTRUCT-VALIDATION-v1).

Every constant was fixed before any outcome of the validation was computed; configs/R40_PROTOCOL.json records the same
values for readers. Inputs and outputs live in the local workspace (PMIS_WORK_DIR, default ./runs), never in the package:

  <workspace>/data/r6_c3/   Lee2019 features from `build-lee2019` and pair records from `lee-swap-tslr` (read only)
  <workspace>/data/r7_c6/   fits and pair records from `lee-convnet-comparison` (read only)
  <workspace>/data/r40/     per-group outputs of this workflow (private arrays: logits per arm and trial)
  <workspace>/results/      cohort-level JSON summaries written by this workflow
"""

from __future__ import annotations

from experiments.runtime import CONFIG_ROOT, RUN_ROOT

PROTOCOL_ID = "R40-TARGETED-CONSTRUCT-VALIDATION-v1"
PROTOCOL_JSON = CONFIG_ROOT / "R40_PROTOCOL.json"

# ------------------------------------------------------------------ workspace paths (never inside the package)
ROOT = RUN_ROOT
SCRATCH = RUN_ROOT / "data" / "r40"
REPORTS = RUN_ROOT / "results"
LOCK2_JSON = REPORTS / "R40_LOCK2_LOCAL.json"


def archive(*parts: str):
    """Read-only outputs of the earlier workflows in the same workspace (data/r6_c3, data/r7_c6)."""
    return RUN_ROOT.joinpath("data", *parts)


# ------------------------------------------------------------------ numerical tolerances (fixed before any run)
TOL_ZERO_F64_PP = 1e-8      # zero-response cases, float64 learners: |endpoint| per pair
TOL_ORACLE_F64_PP = 1e-8    # positive-response cases, float64: |estimate - oracle| per pair (probability points / nats)
TOL_ORACLE_CAL_PP = 1e-6    # calibrated endpoints: two independent 1-D optimisers agree to their own tolerance
TOL_ZERO_F32_PP = 1e-4      # zero-response network case (float32 logits): 6e-6 pp is one float32 probability ulp
TOL_CPU_GROUP_NOISE_LOGIT = 1e-2  # CPU software tests ONLY (see tests/test_r40_deep.py); no reported claim uses it
TOL_PROB_MAPPING_F32_PP = 1e-3  # sigmoid(float64 of float32 logit difference) vs float32 softmax, in probability points
TOL_RESCALE_STD = 1e-9      # standardised contrast under exact positive rescaling (relative, float64)
TOL_RESCALE_CAL_PP = 1e-6   # calibrated contrast under rescaling when the temperature optimum is interior at every factor

# ------------------------------------------------------------------ calibration convention
BETA_BOUNDS = (1e-3, 1e3)           # primary: inverse temperature beta = 1/T, so T in [0.001, 1000]
BETA_BOUNDS_NARROW = (0.05, 20.0)   # sensitivity: the primary optimum, clipped to a narrower range
BETA_BISECTION_REL_TOL = 1e-13
CAL_BOUND_HIT_MAX_FRACTION = 0.05  # a cell's calibration is IDENTIFIED only if <= 5 % of its fits end at a bound
RESCALE_FACTORS = (0.1, 1.0, 10.0)  # common positive rescaling of every logit of both arms
RESCALE_ASYMMETRIC = (0.1, 10.0)    # arm A logits x 0.1, arm B logits x 10

# ------------------------------------------------------------------ low-response margins and inference
MARGIN_CAL_SIGNED_PP = 0.25   # calibrated signed d: equivalence interval (-0.25, +0.25) probability points
MARGIN_BA_SIGNED = 1.0        # signed decision (BA) contrast: equivalence interval (-1, +1) BA points
MARGIN_DISAGREE_PCT = 2.0     # absolute prediction-disagreement rate: one-sided upper margin, % of scored trials
MARGIN_CAL_ABS_PP = 1.0       # calibrated absolute response: one-sided upper margin, probability points
NI_CLEAN_BA = 3.0             # clean held-out BA non-inferiority margin against the same pipeline's standard cell
ALPHA_FAMILY = 0.05
PIPELINES = ("TSLR", "EEGNet", "Shallow")
ALPHA_ONE_SIDED = ALPHA_FAMILY / len(PIPELINES)  # Bonferroni over the three pipeline-level low-response claims

# ------------------------------------------------------------------ cells
TSLR_C_STANDARD = 1.0
TSLR_C_CANDIDATES = (1e-2, 1e-4)          # strong L2 (smaller C = stronger penalty): the candidate low-response cells
TSLR_C_DESCRIPTIVE = (1e2,)               # weak L2: descriptive only, never a low-response candidate
TSLR_NEWTON_MAXITER = 100                 # the frozen solver default: exactly the article's Lee2019 recipe
TSLR_REFINE_TRIGGER = 1e-10               # the frozen solver's own gradient target; refinement runs only above it
TSLR_REFINE_MAX_STEPS = 20                # safeguarded undamped Newton steps after a stalled frozen solve (see tslr.py)
TSLR_GRAD_TOL = 1e-8                      # a fit is converged if its final gradient sup-norm is below this
TSLR_MAX_NONCONVERGED_FRACTION = 0.01     # a cell with more non-converged fits than this is flagged and not a candidate
TSLR_ONE_STEP_BASE_GRAD_TOL = 1e-6        # the one-step check uses the frozen (unrefined) base fit if its gradient is below this
TSLR_N_LADDER = (60, 120, 240)            # within-participant training-set sizes (C = 1); 240 is the matched base
NET_WD_STANDARD = 0.0
NET_WD_CANDIDATES = (1.0, 10.0, 100.0)    # decoupled (AdamW) weight decay on convolution and dense weights
NET_WD_DROP_ORDER = (1.0, 100.0)          # timing-only reduction rule of the recorded run (no setting was dropped)
NET_READOUTS = ("final", "es")
NET_EPOCHS, NET_BS, NET_LR = 100, 64, 1e-3  # the article's network recipe (unchanged)
ONE_STEP_RATIO, ONE_STEP_R = (0.8, 1.25), 0.9  # the article's descriptive one-step agreement band (not a gate here)

# ------------------------------------------------------------------ development / confirmation split (metadata only)
N_PARTICIPANTS, N_DEV = 54, 18
SPLIT_SEED = 40       # fixed public seed of the deterministic metadata-only split rule (experiments.pmis_r40.plan.split)
SUBSET_STREAM = 4011  # nested class-balanced training subsets for the n ladder: rng [4011, participant, run, class]

# ------------------------------------------------------------------ compute budget of the recorded run (new compute only)
CAP_GPU_H, CAP_CPU_H = 6.0, 4.0
GPU_PROJECTION_STOP_H = 5.5

# ------------------------------------------------------------------ synthetic known-truth study
SYN_SEED = 40
SYN_N_PARTICIPANTS, SYN_N_FOLDS = 12, 2
SYN_N_BASE, SYN_N_VAL, SYN_PAIRS_PER_CLASS = 120, 40, 4
SYN_P_KEEP, SYN_P_NUISANCE, SYN_SIGNAL = 8, 4, 1.2
SYN_RIDGE_LAMBDA, SYN_KAPPA = 1.0, 2.0
SYN_GAMMAS = (0.5, 2.0, 8.0)  # graded identity-memory logit bonus
