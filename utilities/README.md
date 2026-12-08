
# PowerShell Utilities

These runners were generated to facilitate batch testing and ahave been moved into the `\utilities` folder since their result generation for the report. They are included as test artifacts, and are designed to be run from the top-level directory.

`setup.ps1` sets up the virtual environment in `\.venv`

`just_stars.ps1` was used to generate Figure 5c.


Use `run_experiments.ps1` from the top-level directory instead of entering the underlying training and evaluation commands for every fold. It reads source split manifests from `dataset\set1_fold<n>\split.json` (not from the already-paired `dataset_2frame` folders), checks that the five source folds share the same external holdout, and uses `.venv`. Training runs folds sequentially and writes metrics under `results`. Every invocation gets a timestamped output name.

Generate both two-frame channel datasets, then run the recommended experiments:

```powershell

# Experiment 1, Baseline: YOLOX-Nano, delta, 256, batch 4
.\run_experiments.ps1 -Action prepare-pairs -TargetClass rso
.\run_experiments.ps1 -Action train-evaluate `
  -Variant nano -Channel delta -Size 256 -BatchSize 4 -Fp16

# Experiment 2, Delta channel with 1x gain; uses a separate dataset/output name
.\run_experiments.ps1 -Action prepare-pairs -TargetClass rso -Gain 1
.\run_experiments.ps1 -Action train-evaluate `
  -Variant nano -Channel delta -Gain 1 -Size 256 -BatchSize 4 -Fp16

# Experiment 3, Delta channel with 8x gain; uses a separate dataset/output name
.\run_experiments.ps1 -Action prepare-pairs -TargetClass rso -Gain 8
.\run_experiments.ps1 -Action train-evaluate `
  -Variant nano -Channel delta -Gain 8 -Size 256 -BatchSize 4 -Fp16

# Experiment 4, delta classifier
.\run_experiments.ps1 -Action prepare-pairs
.\run_experiments.ps1 -Action train-evaluate `
  -Variant nano -Channel delta -Size 256 -BatchSize 4 -Fp16

# Experiment 5, Delta 8x classifier ablation
.\run_experiments.ps1 -Action prepare-pairs
.\run_experiments.ps1 -Action train-evaluate `
  -Variant nano -Channel delta -Gain 8 -Size 256 -BatchSize 4 -Fp16

Follow the above pattern for Experiments 6-10, Sensitivity Studies

Omit `-Folds` to run folds 0–4. A lone `-Folds 0` is reserved for `-Action prepare-pairs` and `-Action train`, and is not accepted by `train-evaluate`.

Only after the configuration and operating threshold are locked, evaluate the reserved sessions with `-Split test`. The runner also accepts `-Split val` (the default, matching `run.py`) to evaluate the validation split:

```powershell
.\run_experiments.ps1 -Action evaluate `
  -Variant nano -Checkpoint path\to\best_ckpt.pth `
  -Dataset dataset_2frame\set1_delta_fold0 -Split test -Size 256
```

The evaluator's `--conf` applies to both COCO AP and per-class precision/recall. For final reporting, use the `-Confidence` output for AP and, if needed, a separate `-OperatingConfidence` output for precision/recall at the preselected threshold. 
