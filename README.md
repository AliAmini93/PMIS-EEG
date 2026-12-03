# PMIS-EEG

Scientific code for the paired matched identity swap study of exact-copy exposure in motor-imagery EEG. The release includes input builders, frozen experiment designs, training and evaluation workflows, and simulations. It covers HS-Stroke, Shin2022, Lee2019 (OpenBMI) and Dreyer2023. Version 0.2.0 adds a construct validation of the identity-swap measurement on synthetic known truth and on matched Lee2019 refits.

## Run the code

Use Linux and Python 3.11 with the dependencies in `requirements.txt`. Run `python -m experiments --help` for the command list. The workflow guide covers input sources, local workspace setup, model checkpoints and command order. [Workflow guide](experiments/WORKFLOWS.md)

Obtain the original datasets and any required weights from their upstream sources. Keep input files and generated research artifacts in your local workspace. This release excludes EEG, participant and trial records, weights, checkpoints, historical reference digests, research history, and figure and manuscript generation. [Porting and provenance](PROVENANCE.md)

## Verification

Version 0.2.0 passed 316 tests and 54 command help checks, covering 45 commands and the nine `lee-validation` stages. Fifteen tests were skipped. Fourteen need CUDA, which this verification did not use, and one needs a model checkpoint. The validation port was compared with its frozen source by syntax tree and by same-input runs on synthetic data. No real-data fit was run for this version. Version 0.1.0 passed 216 tests and 43 command help checks. Seven CUDA-only tests were skipped. Its verification included full selected input builds, CPU fit stages and simulations, plus bounded real-data checks and analysis replays from saved fits. Full fresh neural refits were outside this verification. Public workflows rebuild prerequisites locally. Exact comparisons to the historical artifacts require user-supplied receipts. [Historical verification](PROVENANCE.md#historical-verification)

## Citation and reuse

Cite the repository URL and tag `v0.2.0`. This code release adds no result and is separate from the publication of the associated article. No project-wide reuse licence is granted. Applicable upstream component licences and attributions accompany their source, including CC BY-NC 4.0 terms for the Meta MAE-derived portions. [PMIS-EEG v0.2.0](https://github.com/AliAmini93/PMIS-EEG/tree/v0.2.0)
