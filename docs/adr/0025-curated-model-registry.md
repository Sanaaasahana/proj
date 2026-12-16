# 0025. Curated model registry pinned by hash, permissive licences only

- Status: Accepted
- Date: 2026-12-16
- Deciders: Sahana

## Context

Phase 1 needs five real detection models to measure and evaluate on COCO subsets, and
the hosted tool will later offer models to users. A model is only useful to EdgeForge
if we know exactly which file it is, whether we may hand it out, and how to feed it
and read its output. Getting the preprocessing wrong (BGR vs RGB, normalised or not,
letterbox vs stretch) silently ruins accuracy without any error.

## Decision

- The registry is a contract (`ModelRegistry`, schema `model-registry.v1`) shipped in
  the package as `edgeforge/zoo/registry.yaml`. Each entry pins one ONNX file by
  HTTPS download URL, SHA-256 and size, with its licence, training data, upstream
  accuracy, input/output tensors, image preprocessing and output decoder.
- Validation checks the I/O contract against itself: the image input shape must be
  what the preprocessing produces, and the output shape must be what the declared
  decoder (`yolox` or `nanodet_plus`) produces for that input size and label set.
- `edgeforge models check` downloads each file and checks its real inputs and outputs
  against the entry with ONNX Runtime. The first five entries were also run on a test
  image: each found the dog, bicycle and car with the declared preprocessing, and
  with ImageNet normalisation instead, YOLOX gave only low-confidence wrong classes.
- Downloads go to a per-user cache. A file is used only after its size and hash match,
  a download that exceeds the pinned size stops at once, and a partial download never
  takes the cached file's place.
- Only permissively licensed models are registered (Apache-2.0, MIT, BSD). Ultralytics
  YOLO models are excluded because they are AGPL-3.0. The licence matrix is in
  `docs/licensing/models.md`.
- First five: YOLOX-Nano, YOLOX-Tiny and YOLOX-S (YOLOX release 0.1.1rc0) and
  NanoDet-Plus-m at 320 and 416 (NanoDet release v1.0.0-alpha-1), all Apache-2.0
  and trained on COCO train2017.

## Consequences

- Every benchmark and evaluation can name its model by hash, and a changed upstream
  file is caught as an integrity error rather than measured as if it were the same.
- A different file is a new entry, never an edited hash.
- The NanoDet-Plus exports list their weights as graph inputs, which stops ONNX
  Runtime from constant-folding them. Benchmarks of the pinned file include that cost.
  A cleaned variant will be a derived variant made by EdgeForge's conversion step
  (Phase 2), with its own hash, not a change to the pinned file.
- Decoding raw outputs into boxes is implemented with the COCO evaluator.
- CI does not download the models. A test does when
  `EDGEFORGE_TEST_MODEL_DOWNLOADS=1` is set, and it passed when this ADR was written.

## Alternatives considered

- **Export our own ONNX files from upstream checkpoints**: it needs PyTorch and each
  project's code, and gives files nobody else can check against upstream. It is worth
  doing later for models without a published ONNX file.
- **Host copies of the files ourselves**: allowed by Apache-2.0, but not needed while
  the upstream release assets are available. The hash pin catches any change upstream.
- **Store preprocessing in the Model Passport only**: the passport describes a model
  EdgeForge already holds. The registry must say how to use a file before any
  passport exists.

## Revisit when

- An upstream release asset disappears or changes: mirror the pinned file with its
  licence text.
- Classification models or models with in-graph NMS are added: add decoders for them.
