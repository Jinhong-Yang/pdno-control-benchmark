# PDNO Control Benchmark: Diagnostic Experiments and Reproduction Package (v1.4.0)

[![Version DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24841467-blue)](https://doi.org/10.5281/zenodo.24841467) [![All versions](https://img.shields.io/badge/all_versions-Zenodo-blue)](https://doi.org/10.5281/zenodo.23083471)

This tag contains the scientific source and configurations used in the corresponding release. The matching software ZIP also supplies fixed model weights, input arrays and outcome records. Download and extract the complete ZIP to run the examples below. The release asset and the source files in this tag use the same paths.

Complete ZIP SHA-256: `697581cff520889dc5184607b18238eb2964af0f74826d481b5b504637d9dd95`. Versioned releases: [https://github.com/Jinhong-Yang/pdno-control-benchmark/releases/tag/v1.4.0](https://github.com/Jinhong-Yang/pdno-control-benchmark/releases/tag/v1.4.0).

Four levels of reproduction are available.

1. File integrity. Check every distributed file against its SHA-256 digest.
2. Reanalysis of saved arrays. Recompute costs, paired intervals and timing summaries from the published observations and outcomes.
3. Checkpoint replay. Apply the selected models to fixed inputs and check their actions and episode costs.
4. Retraining. Fit models from the distributed training and validation queries using the documented allocations and seeds.

This release and its [version DOI](https://doi.org/10.5281/zenodo.24841467) describe the same software. For joins to older releases, `data/reproduction/parent_identifiers.csv` pairs each renamed heat parent with the SHA-256 of its original UTF-8 identifier. Each public key denotes the same scenario, role and index throughout the release. The six independent confirmation inputs retain their original bytes.

The benchmark compares candidate-based neural-operator control and projected modal feedback under delayed, partial observations of forced Burgers and nonnegative heat systems. Episode costs accumulate tracking, effort, action-change and state-limit terms over the complete simulated episode. All inputs are synthetic.

## Reproduction

Run the commands below from this folder using Python 3.11 or later. The saved-result calculation requires NumPy. The simulation and fitting commands also use SciPy, PyTorch, Numba and threadpoolctl. The numerical suite uses pytest and OSQP. Full fitting uses the specified NVIDIA H200 and a compatible CUDA build of PyTorch.

The observed interpreter and package versions are in `records/environment/h200.json` for the Linux GPU runs and `records/environment/cpu.json` for the Windows CPU runs. The GPU record also includes the installed driver, PyTorch CUDA version and device memory in MiB. A null package version means that package was absent from that interpreter.

| Command | Calculation |
|---|---|
| `python reproduce.py verify` | Compare all distributed files to the SHA-256 manifest. |
| `python reproduce.py mechanisms` | Recalculate the heat-factor regression and its clustered interval, the independent reaction--diffusion predictions, the heat feasibility counts, and the noiseless state-estimation checks from the saved numerical arrays. |
| `python reproduce.py confirmation-design` | Verify the executed and portable policy fingerprints, all runtime dependencies, and the six fixed confirmation populations. |
| `python reproduce.py confirmation heat ../heat_confirmation` | Evaluate the supplied frozen policies on heat in a separate output directory. The Burgers configuration uses the designated H200. Add `--stratum locked_nominal` for the nominal population only. |
| `python reproduce.py confirmation-finite ../heat_confirmation` | Evaluate the continuous-control and common-terminal candidate arms on the three heat populations. The default is three CPU workers. |
| `python reproduce.py confirmation-summary ../heat_confirmation` | Aggregate a completed evaluation after placing both systems' outputs and the three finite-control populations in this directory. Recalculate the nominal family and the two external strata. |
| `python reproduce.py saved-confirmation` | Recompute the nominal family, shift and stress contrasts, standalone test, arm costs and gap-closure estimates from the executed endpoints. |
| `python reproduce.py reanalysis --output costs.json` | Recalculate 731 paired cost contrasts from saved per-scenario data, including fixed- and jointly resampled feedback denominators. |
| `python reproduce.py numerics` | Check paired inference, population construction, control endpoints and finite-terminal heat dynamics. |
| `python reproduce.py checkpoint` | Run the supplied factorized heat checkpoint on two fixed held-out scenarios at ten candidates and an eight-step horizon. Verify all applied actions, component costs and total costs under both the short score and a privileged continuation. |
| `python scripts/paired_contrast.py` | Recompute the two primary-population P minus true-state reference contrasts from 384 paired scenarios per system and check both types of interval. |
| `python reproduce.py training-smoke ../pde_fit_smoke` | Run the short CPU fitting cases to exercise teacher-cost conversion and the achieved gradient-ratio calculations. |
| `python reproduce.py train ../pde_fits --group normalized` | Train the original-observer models on the normalized candidate-score targets with the archived training and validation queries. |
| `python reproduce.py train ../pde_fits --group balanced` | Train the per-batch gradient-balanced models and retain the achieved physical-to-data ratios. |
| `python reproduce.py gradients` | Recalculate the achieved weighted physical-to-field gradient norm ratios from all published per-update traces. |
| `python reproduce.py burgers-checkpoints` | Replay two H200-trained Burgers models on the first 32 fixed development scenarios and compare all 200 decisions, component costs and episode totals to the archived data. |
| `python reproduce.py request-inputs` | Verify the compact request inputs for 64 fixed development scenarios and four observation times per system. |
| `python reproduce.py low-viscosity` | Recalculate fixed-action excess costs and candidate agreement from the three-grid Burgers records at the two lower viscosities. |
| `python reproduce.py low-viscosity-repeat ../pde_spatial` | Repeat the low-viscosity CPU experiment from the fixed shift initial fields and three fitted models, then verify the saved costs and rankings. |
| `python reproduce.py timing 23 1 ../timing` | Run a new complete-request measurement in a fresh process on an idle H200 using the fixed observations. Seed 23 compares full and deduplicated candidates. Seeds 11 and 37 evaluate the fitted-seed variation. Session indices run from 1 to 3. |
| `python reproduce.py saved-timing` | Recompute p50, p99, candidate counts and returned-command differences on CPU from the archived individual requests, including the original fitted-seed timing traces. |

## Scientific records

The files cited by the supplement, including the primary checkpoint records, data for the post-hoc paired analysis, session latency and paired error vectors, are indexed in `COMPANION_DIGESTS.json`. Their historical source versions are identified in `data/reproduction/README.md`.

The fixed observer tensors, selected model tensors, training and validation queries, population inputs and development feedback denominators are listed in `INPUT_DIGESTS.json`. Each selected model retains its original file digest and a digest over all tensor names, shapes, types and values. The model metadata are limited to scientific scalar fields. Per-parent numerical records preserve source-array digests. Their seed groups and paired resampling seeds are in `records/paired_comparisons/comparisons.json`.

The control kernels, filters and experimental programs are under `runs/horizon_and_estimation`. The archived candidate evaluator is under `runs/candidate_evaluation`, the baseline scoring and sampling code is under `runs/controlled_evaluation`, and the operator and physical solvers are under `runs/operator_models`. Translated paths and the source used for execution have separate SHA-256 entries in `SOURCE_DIGESTS.json`.

`STUDY_RECORDS.json` indexes the per-scenario and per-condition records. `records/independent_design/lineage.json` links the originally sealed programs and tensor checkpoints to the public filenames. All six confirmation scenario arrays retain the bytes produced by the original generator. The portable policy and population manifest have their own digests because they refer to the distributed code and checkpoints.

The complete time histories from the development trajectories are omitted for size. Their original file digests accompany the initial fields and exogenous inputs. Replaying a released test population evaluates the supplied controller on those known scenarios. The original evaluation and the two-system held-out study are archived separately at [Zenodo v1.2.0](https://doi.org/10.5281/zenodo.23105442) and [Zenodo v1.3.0](https://doi.org/10.5281/zenodo.24745456).

Apache License 2.0. See `LICENSE` and `NOTICE`.
