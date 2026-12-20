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

Start with pretrained weights (recommended):

```bash
python -m plateforge.train --detector yolo11 --model yolo11s --epochs 100 --imgsz 640 --batch 8
```

To use a smaller/faster model, select `yolo11n`; for more capacity try
`yolo11m` or `yolo11l`. The default device is automatic (CUDA GPU when available,
otherwise CPU). Use `--device 0` to explicitly select the first CUDA GPU.

Training from scratch is available, but usually needs substantially more
labeled data and training time:

```bash
python -m plateforge.train --model yolo11s --from-scratch
```

Runs are saved under `runs/character-detection/`. The command prints the path to
the best checkpoint. The test split is kept separate from training and
validation for final evaluation.

## Latest YOLO11 benchmark

The completed YOLO11s run used pretrained weights, 640 px input images, batch
size 8, and 100 epochs on an NVIDIA RTX 4090. It ran for 3.187 hours.

| Split | Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| Training | 19,379 | - | - | - | - | - |
| Validation | 2,804 | 21,844 | 0.983 | 0.866 | 0.951 | 0.773 |
| Test | 5,558 | 43,441 | 0.973 | 0.938 | 0.986 | 0.803 |

The validation and test values are final checkpoint metrics. The test split
produced stronger recall and mAP results than validation, with slightly lower
precision, and showed no obvious test-overfit or generalization collapse.

The completed server run was saved at:

```text
/home/server/Documents/Barzan/PlateForge/runs/detect/runs/character-detection-2/
```

Its best checkpoint is:

```text
/home/server/Documents/Barzan/PlateForge/runs/detect/runs/character-detection-2/weights/best.pt
```

The corresponding local project is:

```text
/home/hayati/Documents/LPR/PlateForge
```

### Evaluate the test split

To reproduce the held-out test evaluation:

```bash
yolo detect val \
  model=/home/server/Documents/Barzan/PlateForge/runs/detect/runs/character-detection-2/weights/best.pt \
  data=data/plate_detection/data.yaml \
  split=test \
  imgsz=640 \
  device=0
```

Ultralytics saves test validation plots and metrics under
`runs/detect/val/` by default.

### Dataset quality observations

The run excluded three images because their dimensions were below Ultralytics'
minimum width of 10 pixels:

- `00538.jpg` in training: 9 x 47 px
- `04015.jpg` in training: 9 x 33 px
- `16536.jpg` in test: 9 x 48 px

This reduced the usable training set to 19,379 images and validation set to
2,804 images. The excluded test image reduced the tested set to 5,558 images.
The remaining metrics were unaffected by those three images in the reported
run, but their source annotations and image dimensions should be reviewed to
determine whether they indicate bad conversion or are genuine data too small
for detection.

### Rare-class and localization observations

- Most digits and frequent Persian/Arabic glyphs achieved mAP50 above 0.98.
- `ث` had only one validation/test instance, and `پ` had very few examples.
  Their recall and precision results are too unstable to support strong
  conclusions.
- `ژ (معلولین و جانبازان)` had 7 test instances. Its test precision was 0.650,
  recall was 0.857, mAP50 was 0.869, and mAP50-95 was 0.717.
- Digit `0` reached test mAP50 of 0.972 but mAP50-95 of 0.606. Inspect strict
  IoU localization and per-image character boxes before treating this class as
  fully production-ready.
- Rare glyph classes need more varied, representative examples before the final
  model is considered reliable for those classes.

### Scope of the benchmark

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
