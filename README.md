# PlateForge

PlateForge is a small, extensible Python project for training license-plate
detectors. Its first backend is Ultralytics YOLO11; other detector families can
be added behind the same abstract interface.

## What this dataset trains

The supplied `plate_im` data is Pascal VOC XML, and the XMLs annotate individual
Persian/Arabic digits and letters—not a single box around each whole plate.
The standard train split currently contains 31 glyph labels. PlateForge derives
the class list from the training annotations, so it will use the labels present
in your data rather than assuming 100 classes.

This trains a character/glyph detector on plate images or crops. For a full ALPR
system that must find plates in vehicle/road images, train a separate one-class
plate-localization model, then run character recognition on each plate crop.

## Environment and data preparation

Activate the provided environment:

```bash
source ~/Documents/VENV_GPU_3.12.14/bin/activate
cd ~/Documents/LPR/PlateForge
```

Convert the VOC XML annotations into a YOLO dataset. This leaves the original
images and XML files untouched; image files in the generated dataset are
symlinks, with converted labels written under `data/plate_detection/`.

```bash
python -m plateforge.prepare_dataset
```

The default source is `~/Documents/plates/plate_im`, using:

- `plate_img-train/train`
- `plate_img-validation/validation`
- `plate_img-test/test`

You can override the source root or split directories with `--source-root`,
`--train-dir`, `--val-dir`, and `--test-dir`. Paths for split directories are
relative to the source root.

The converter clips partially out-of-image boxes, skips boxes with no
intersection with their image, and reports both counts. Review those warnings
and the affected annotations before treating the metrics as final. It pairs XML
and image files by filename stem because the XML `<filename>` fields in this
dataset refer to unavailable original filenames.

## Train YOLO11

YOLO11 model sizes available are `yolo11n`, `yolo11s`, `yolo11m`, `yolo11l`,
and `yolo11x`. The default is pretrained `yolo11s`. To train one model:

```bash
python -m plateforge.train \
  --model yolo11s \
  --epochs 100 \
  --imgsz 640 \
  --batch 32 \
  --device 0 \
  --name character-detection-yolo11s
```

To compare model sizes using the same dataset and settings, pass multiple
models to `--models`. Training runs sequentially and each model receives a
distinct run name:

```bash
python -m plateforge.train \
  --models yolo11n yolo11s yolo11m yolo11l yolo11x \
  --epochs 100 \
  --imgsz 640 \
  --batch 32 \
  --device 0 \
  --name size-comparison
```

`--batch` controls the training batch size. Increase it if GPU memory permits;
for fair model comparisons, keep the batch size and other options consistent.
Training pauses for 120 seconds after every five completed epochs, except after
the final epoch. This pauses training but does not release GPU memory.

Pretrained weights are used by default. `--from-scratch` disables them and
usually requires more labeled data and training time. Use `--device auto` to
select CUDA when available or CPU otherwise; `--device 0` selects the first
CUDA GPU.

```bash
python -m plateforge.train --model yolo11s --from-scratch
```

Ultralytics' output directory in the logged run was
`runs/detect/runs/<run-name>/`. Each run contains `weights/best.pt` (the best
validation checkpoint) and `weights/last.pt` (the final epoch checkpoint),
alongside training metrics and plots. The command prints the best checkpoint
path after each run.

## YOLO11 model-size comparison

The supplied `session-new.log` records a comparison of all five models using
pretrained weights, 100 epochs, 640 px images, batch size 32, and an NVIDIA
GeForce RTX 4090 with 24 GB VRAM. Training paused for 120 seconds after every
five completed epochs. The run times below are from the training log. The
validation and test metrics are from the subsequent explicit evaluations in
the terminal output shared with this report. These re-evaluation results are
the comparable validation/test metrics and differ slightly from the
training-time validation lines for some checkpoints.

| Model | Training time | Test inference (ms/image) | Run directory |
|---|---:|---:|---|
| YOLO11n | 1.874 h | 0.2 | `size-comparison-yolo11n-3` |
| YOLO11s | 2.316 h | 0.4 | `size-comparison-yolo11s` |
| YOLO11m | 3.581 h | 1.1 | `size-comparison-yolo11m` |
| YOLO11l | 4.376 h | 1.3 | `size-comparison-yolo11l` |
| YOLO11x | 7.187 h | 2.5 | `size-comparison-yolo11x-2` |

Validation evaluated 2,804 images and 21,844 instances. One image
(`19512.jpg`, 9 x 43 pixels) was excluded because it is smaller than
Ultralytics' 10-pixel minimum. Test evaluated 5,558 images and 43,441
instances; `16536.jpg` (9 x 48 pixels) was similarly excluded.

| Model | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| YOLO11n validation | 0.970 | 0.877 | 0.947 | 0.755 |
| YOLO11s validation | 0.968 | 0.878 | 0.951 | 0.764 |
| YOLO11m validation | 0.952 | 0.919 | 0.951 | 0.785 |
| YOLO11l validation | 0.949 | 0.920 | 0.948 | 0.784 |
| YOLO11x validation | 0.927 | 0.955 | 0.951 | 0.784 |

| Model | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| YOLO11n test | 0.962 | 0.954 | 0.986 | 0.793 |
| YOLO11s test | 0.961 | 0.951 | 0.985 | 0.800 |
| YOLO11m test | 0.974 | 0.950 | 0.985 | 0.811 |
| YOLO11l test | 0.973 | 0.952 | 0.982 | 0.815 |
| YOLO11x test | 0.975 | 0.950 | 0.987 | 0.817 |

#### Interpretation

- YOLO11x has the highest overall test mAP50 (0.987) and mAP50-95 (0.817),
  but its mAP50-95 advantage over YOLO11l (0.815) is small. Its training time
  was about 7.2 hours, compared with 4.4 hours for YOLO11l and 3.6 hours for
  YOLO11m.
- YOLO11m is a reasonable speed/accuracy compromise in these results: it
  trained in 3.6 hours and reached test mAP50-95 of 0.811. YOLO11l gained 0.004
  mAP50-95 over YOLO11m at additional training cost.
- Test mAP50 is high and similar across sizes (0.982–0.987). The stricter
  mAP50-95 metric separates the models more, reflecting localization quality
  across stricter IoU thresholds.
- Test metrics are higher than validation for all five models. This can reflect
  differences in split difficulty or class distribution; it is not, by itself,
  evidence that the models generalize better to unseen data.
- The reported inference time per image rises with model size, from 0.2 ms for
  YOLO11n to 2.5 ms for YOLO11x. These are GPU validation-run timings, not
  end-to-end application or video latency.
- Digit `0` is a notable weakness for every model: its test mAP50-95 ranges
  from 0.596 to 0.622 despite test mAP50 of 0.965–0.980. Inspect its boxes and
  annotations if strict localization matters.
- Results for rare classes need caution. Test `ث` has only one instance, and
  test `ژ (معلولین و جانبازان)` has seven. Validation also has only one
  instance for `ث`, `ش`, and `پ`; per-class metrics on so few examples are
  unstable.

All five candidates have now been evaluated on the test split. If these test
metrics are used to choose the final model, the test split is no longer an
untouched holdout. For an unbiased final estimate after model selection, use a
new independent test set.

The checkpoints in the log were saved on the training server under
`/home/server/Documents/Barzan/PlateForge/runs/detect/runs/`:

```text
size-comparison-yolo11n-3/weights/best.pt
size-comparison-yolo11s/weights/best.pt
size-comparison-yolo11m/weights/best.pt
size-comparison-yolo11l/weights/best.pt
size-comparison-yolo11x-2/weights/best.pt
```

### Evaluate validation and test splits

The training run validates during training and at completion. To explicitly
evaluate a saved checkpoint, use the Ultralytics CLI from the same Python
environment and the prepared dataset YAML:

```bash
yolo detect val \
  model=/home/server/Documents/Barzan/PlateForge/runs/detect/runs/size-comparison-yolo11n-3/weights/best.pt \
  data=data/plate_detection/data.yaml \
  split=val \
  imgsz=640 \
  batch=32 \
  device=0 \
  project=runs/evaluation \
  name=validation-yolo11n
```

Repeat for each checkpoint listed above, changing the checkpoint path and
giving each run a distinct `name`. For a test-set evaluation, use the same
command with `split=test` and a name such as `test-yolo11n`. Results are saved
separately under `runs/detect/runs/evaluation/`.

In future comparisons, use validation results to select a model and reserve the
test split for the final candidate. Since all five models in this comparison
have already been evaluated on test, choosing among them based on these test
scores makes the test split part of model selection. Use a new independent
test set if you need an unbiased final estimate after choosing.

The reported outputs were saved under
`runs/detect/runs/evaluation/validation-yolo11<variant>/` and
`runs/detect/runs/evaluation/test-yolo11<variant>/`.

### Scope of these metrics

These metrics evaluate character/glyph-box detection on plate crops or images
from the supplied dataset. They do **not** measure:

- plate localization in full vehicle or road images;
- character ordering;
- exact complete-plate text accuracy;
- real-world video throughput;
- behavior outside the prepared train/validation/test distributions.

Before production use, add end-to-end evaluation that combines plate
localization, glyph detection, ordering, and OCR sequence validation.

## Selecting another detector

`ObjectDetector` defines the common `train`, `predict`, and `evaluate` methods.
`DetectorFactory` selects the backend by name; YOLO11 is registered as
`"yolo11"`. To add RT-DETR, RF-DETR, or another backend, implement the abstract
methods and register the class with `DetectorFactory.register(...)`. No other
backend is claimed to be implemented yet.

## Tests

```bash
python -m pytest
```
