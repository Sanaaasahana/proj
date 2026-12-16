# 0026. Own COCO box evaluator, checked against pycocotools, and frozen COCO splits

- Status: Accepted
- Date: 2026-12-16
- Deciders: Sahana

## Context

Phase 1 needs accuracy numbers for the five registry models (ADR 0025) on frozen COCO
subsets. Accuracy will later be measured on every labelled frame of a video
(hypothesis H7), on custom datasets, and for each quantized or compiled variant. The
reference COCO evaluator, pycocotools, is a C extension that only works on whole
datasets through its own file format.

## Decision

- `edgeforge.eval.coco.evaluate_boxes` reimplements pycocotools' box evaluation
  (`evaluateImg`, `accumulate`, `summarize`) in NumPy. It reproduces the details that
  change numbers:
  - stable score sorting;
  - crowd boxes, whose IoU is taken over the detection's area;
  - area ranges measured on the annotation's `area` field;
  - ignoring unmatched detections outside the area range;
  - `None` where pycocotools reports -1.
- A test compares all twelve summary numbers with pycocotools to 1e-12 on synthetic
  datasets with crowds, duplicates, ties and categories without ground truth. When
  this ADR was written it also agreed on 40 more datasets. pycocotools is a dev
  dependency only.
- `edgeforge.detect` turns images into input tensors and raw outputs into boxes, as
  each registry entry declares:
  - Resizing uses OpenCV, as the upstream projects did.
  - Every (box, class) pair above a score threshold is kept, then non-maximum
    suppression runs within each class.
  - Defaults: score 0.01, NMS IoU 0.65, at most 100 boxes per image.
  - This runs in the new `eval` extra (ONNX Runtime and `opencv-python-headless`).
- `edgeforge eval coco` runs a model over COCO images, optionally limited to one
  frozen split, and prints the scores with the model hash, the annotation file hash
  and the settings used.
- `edgeforge data freeze-coco` hashes every image the annotation file lists, splits
  them with `assign_splits` and a fixed salt, and appends the dataset to
  `docs/research/split-registry.yaml`.
  - It refuses to replace a dataset already there, and the leakage check runs before
    anything is written.
  - COCO val2017 is not used for training, so the default split is calibration 10%,
    tuning 20%, final test 70% (500, 1,000 and 3,500 of its 5,000 images).

## Consequences

- Scores can be computed per frame or per subset without pycocotools at run time.
  The agreement test guards against drift from the reference.
- Our numbers for the registry models can differ slightly from upstream's: NanoDet
  resizes with an affine warp rather than `cv2.resize`, and each project uses its own
  thresholds. The first full run on Sahana's laptop is compared with the upstream mAP
  recorded in the registry, and a gap over one point is investigated before any
  experiment uses these models.
- Image files are read from disk and identified by content hash. Images never enter
  the repository, only their hashes.
- `--limit` runs are for checks only and must not be reported.

## Alternatives considered

- **Depend on pycocotools at run time**: it adds a C extension to the agent and does
  not fit per-frame scoring. We still use it as the reference in tests.
- **Use torchmetrics or faster-coco-eval**: both bring heavy or extra native
  dependencies for the same algorithm.
- **Freeze only a sample of val2017**: it wastes labelled data. Using all 5,000 images
  with disjoint roles gives calibration and tuning sets plus a large final test set.

## Revisit when

- Segmentation or keypoint models are added: extend the evaluator, with the same
  agreement test.
- The 1 MiB registry cap is reached (about 12,000 samples). Store sample lists as
  artifacts (ADR 0018).
