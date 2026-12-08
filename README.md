# ECE5254
Final Project

## Primary Source material
'DUST' & 'DUST code' .zip files retreived from:
- https://zenodo.org/records/20255672

Unzip to top-level folder for code to pick up data 'SET 1' & 'SET 2' (Who uses spaces in filepaths...?)


## Setup on Windows
From `<root>` (in PowerShell):

```powershell
.\setup.ps1
.\.venv\Scripts\Activate.ps1
python prepare_dataset.py --dust-root ..\DUST --output prepared\dust_single
```

The setup uses the CUDA-enabled PyTorch index and uses a local GPU if available.
Else, use Python 3.11 or 3.12 to create the virtual environment.


## Dataset preparation

## Setup on Windows
From `<root>\yolox` (in PowerShell):

```powershell
.\setup.ps1
.\.venv\Scripts\Activate.ps1
python prepare_dataset.py --dust-root ..\DUST --output prepared\dust_single
```

The setup uses the CUDA-enabled PyTorch index and uses a local GPU if available.
Else, use Python 3.11 or 3.12 to create the virtual environment.


## Dataset preparation

`prepare_dataset.py` reads the existing `SET 1/*/Images` and `SET 1/*/RSO_Annotations/YOLO` pairs and writes:

```text
prepared\dust_single\
  train|val\
  annotations\instances_train.json
  annotations\instances_val.json
```

The session-aware source fold uses the same flat layout:

```text
prepared\set1_fold0\
  train\
  val\
  test\
  annotations\instances_train.json
  annotations\instances_val.json
  annotations\instances_test.json
  split.json
```

Prepare a SET 1-only fold with:

```powershell
python prepare_dataset.py --dust-root ..\DUST `
  --output prepared\set1_fold0 --protocol set1_cv --fold 0 --folds 5 `
  --holdout-count 2
```

The final report generates its folds with `--seed = 43`
Each output contains `train`, `val` (the fold's internal test sessions), and `test` (the same two held-out SET 1 sessions) data, plus `split.json`. Train each fold on `train`,use `val` for model selection, and report the external result by evaluating the selected checkpoint on `test`:

To generate a full dataset, reserving the same `test` sessions, use `prepare-pairs -Folds 0` with the same `seed`.

```
python prepare_dataset.py --dust-root ..\DUST `
  --output prepared\set1_full --protocol set1_cv --folds 0`
  --holdout-count 2
```


### Star / RSO dataset preparation

Pass `--target-class rso` or `--target-class star` to prepare a one-class detector instead. Its selected class is remapped to class ID 0, and other objects are left unlabeled as background.

The RSO YOLO annotations contain no star labels. `prepare_classifier.py` uses the OrbitTrack authors' Astrometry.net correspondence files under each session's `Corr` directory, which provide centroids, not bounding boxes. Generated YOLO labels with 15×15-pixel boxes centered on each centroid.

```
python prepare_dataset.py --dust-root ..\DUST `
  --output prepared\combined_fold0 --protocol combined_cv `
  --mode 2frame --third-channel delta --gain 2
  --fold 0 --folds 5 --holdout-count 2 --seed 43
```

Class IDs are `0 = star` and `1 = rso`. The two-frame mode pairs consecutive one-second images from the same session and split, writes combined images under each split, and retains source-frame metadata in `annotations\pairs_<split>.json`.
1. The first frame is encoded in R.
2. The second frame is encoded in G.
3. The third B channel is either:
   a. a duplicate of the second frame (`dupl`)
   b. an absolute frame difference (`delta`)
   c. a multiplier of the difference with saturation at 255 (`--gain`)

These splits are written to `dataset_2frame\`. Frames must be spatially aligned COCO annotations describe the second (target) frame, so either output can be used directly with YOLOX training and evaluation. 


## Validation

Use `--variant s` or `--variant nano` to select the model.
The top-level runner is [run.py](C:/Sandbox/ECE5424/yolox/run.py).


## Training

```powershell
python run.py train --variant nano --dataset prepared\set1_fold0 `
  --output YOLOX_outputs\set1_fold0_nano --epochs 300 --batch-size 8 --fp16
```

For training without validation, add `--no-validation`; the generated experiment suppresses evaluator creation and validation checkpoints.

Use `--variant s` to run YOLOX-S instead.

Both variants accept `--size`; the generated experiment fixes Nano's inherited random resize range to that exact value. Use a multiple of 32 such as 640 or 768 for the larger experiments, and evaluate with the same `--size`.

```powershell
python run.py train --variant s --dataset dataset_2frame\set1_delta_g8_fold1 `
  --output YOLOX_outputs\experiment6 --size 256 `
  --epochs 300 --batch-size 4 --fp16

python run.py train --variant nano --dataset dataset_2frame\set1_dupl_fold0 `
  --output YOLOX_outputs\experiment1 --size 256 `
  --epochs 300 --batch-size 4 --fp16
```

### Evaluate:

After training a checkpoint, evaluate it with:

```powershell
python evaluate.py `
  --exp-file path\to\dust_exp.py `
  --checkpoint path\to\best_ckpt.pth `
  --dataset prepared\dust_single `
  --output evaluation.json
```

```powershell
python run.py evaluate --variant nano `
  --checkpoint YOLOX_outputs\experiment1\best_ckpt.pth `
  --dataset prepared\set1_fold1 --split val `
  --output experiment1.json

python run.py evaluate --variant nano `
  --checkpoint YOLOX_outputs\experiment11\latest_ckpt.pth `
  --dataset prepared\set1_full --split test `
  --output experiment11.json
```

The command reports `map50_95`, `map50`, and `recall_100` from COCO evaluation, plus `per_class_precision_recall` at IoU 0.50 and the selected `--conf` threshold. The per-class values include TP, FP, and FN counts. Resource metrics include `latency_ms_mean`, `latency_ms_p95`, `throughput_fps`, and `peak_host_ram_mb`; CUDA runs also report `peak_cuda_memory_mb`. Latency measures model forward inference only, after input preprocessing. The first `--warmup` images are excluded from latency measurements but remain included in detection metrics. Use `--device cpu` when CUDA is unavailable.


## Postprocessing

### Export per-epoch metrics

To export AP50, recall@100, and training losses for saved epoch checkpoints:

```powershell
python export_epoch_metrics.py YOLOX_outputs\run_name\dust_nano
```

The script writes `epoch_metrics.csv`. It uses checkpoint filenames to select epochs and reads AP50, recall@100 (COCO AR at maxDets=100), and logged loss samples from `train_log.txt`. The directory must contain `epoch_*_ckpt.pth` files and `train_log.txt`.


### Label visualization

The evaluator writes predictions as COCO detection records, vs. `visualize_manual_labels.py` reading the original normalized YOLO ground-truth text files. To save prediction overlays for every image in the selected split, enable visualization explicitly:

```powershell
python run.py evaluate --variant nano `
  --checkpoint YOLOX_outputs\set1_classifier_fold0_nano\dust_nano\best_ckpt.pth `
  --dataset data_2frame --split test `
  --visualize --visualization-dir example\set1_classifier_fold0_test
```

By default, no images are rendered. With `--visualize`, it saves one image per split image under `example\<split>` unless `--visualization-dir` is supplied.

Use `--visualization-mode split` to save three subfolders in one evaluation pass: `annotations` (dataset labels), `correct_detections` (same-class matches at IoU 0.50), and `false_and_missed` (false positives marked X and missed objects outlined in red). In classifier datasets, Star labels are derived from the session's catalogue correspondence CSVs; the original manual YOLO annotations contain RSOs only.

Render the paired manually asserted YOLO labels as bounding boxes with class names:
