# 0030. Custom model I/O contract and sandboxed inspection

- Status: Accepted
- Date: 2026-12-16
- Deciders: Sahana

## Context

Plan revision 4 adds a model I/O contract for custom ONNX models, and the security
plan asks for sandboxed inspection. Users will upload their own detectors. Two things
can go wrong with them:

- **The model is hostile or broken.** An ONNX file can name external weight files by
  any path, including `../../` or absolute paths, so opening it with a runtime could
  read files outside the upload. It can also be built to exhaust memory while parsing,
  or need custom operator libraries.
- **The description is wrong.** A detector given RGB instead of BGR, or stretched
  instead of letterboxed, does not crash. It returns worse boxes, and every benchmark
  and accuracy number built on it is quietly wrong.

## Decision

- **Contract.** `ModelIOContract` (`model-io-contract.v1`, a JSON Schema in
  `schemas/`) is stored next to a custom model. It holds:
  - the input and output tensors;
  - the image preprocessing and the box decoder, reusing the model registry's types
    (ADR 0025);
  - the labels inline;
  - the NMS IoU threshold the reference used;
  - at least one golden sample: an image by relative path and SHA-256, with the
    detections the original framework produced on it.

  The contract is checked against itself when it loads:
  - the image tensor is the only input, and its shape follows from the
    preprocessing;
  - the output shape follows from the decoder and the label count;
  - expected labels exist and expected scores reach `min_score`;
  - sample paths are plain relative paths.
- **Sandboxed inspection** (`edgeforge.modelio.inspect`) runs in a child process
  under the job runner's limits (ADR 0015; defaults 120 s and 3 GiB). It parses the
  protobuf with `onnx` and does not load external data. It checks every tensor that
  can be stored externally: initializers, sparse initializers, node-attribute
  tensors, subgraphs, functions and training graphs. For each one:
  - the location must be relative in both POSIX and Windows syntax, with no `..`;
  - it must still be inside the model's folder after symbolic links are resolved;
  - it must be a regular file;
  - its offset and length must lie inside the file;
  - it must hold exactly the bytes the tensor's type and shape need.

  Further rules:
  - Operator domains outside the ONNX standard are refused, except ONNX Runtime's
    `com.microsoft`, which is reported. Custom operator libraries are never loaded.
  - Files over 2 GiB without external data are refused.
  - No runtime opens a custom model before it passes inspection.
- **Validation** (`edgeforge.modelio.validate`) runs these stages: inspection, then
  inputs, then outputs, then each golden sample.
  - A failed stage marks the later stages skipped.
  - A file dimension that is symbolic accepts the contract's fixed size. A dimension
    fixed in the file but called dynamic in the contract is a mismatch.
  - Golden samples run through EdgeForge's own preprocessing, the chosen backend,
    the decoder and NMS.
  - Matching is one-to-one: same label, IoU at least `min_iou` (default 0.9), score
    within `score_tolerance` (default 0.05).
  - An unmatched detection above `min_score + score_tolerance` fails. Detections
    within the tolerance band around `min_score` are ignored, so rounding between
    frameworks does not flip the result.
- **Commands:** `edgeforge models inspect FILE` and
  `edgeforge models validate CONTRACT FILE [--samples DIR --backend --device]`.
  Validate exits 1 unless every stage passed.
- **`onnx` becomes a core dependency** (Apache-2.0). It was a development dependency
  until now.
- **`edgeforge.paths`** holds the relative-path rules, so dataset and package code
  can share them.

## Consequences

- Custom models are only object detectors with the YOLOX or NanoDet-Plus output
  formats for now. Other decoders are added like registry decoders.
- Golden samples need the user to run their model once in its own framework. Without
  that, preprocessing mistakes cannot be told apart from a weak model.
- Inspection is a first gate, not a full sandbox. The runtimes still parse the file
  afterwards. OS-level isolation (no network, read-only file system) for the hosted
  service comes with the Phase 4 security work.

## Alternatives considered

- **Reading external-data paths with a hand-written protobuf parser**: no new
  dependency, but a second parser to get right; `onnx` is the reference.
- **Trusting the runtime's own path checks**: they differ between runtimes and
  versions and are not documented as a security boundary.
- **Checking outputs against a stored output tensor**: brittle across backends and
  precisions. Comparing detections checks what the user cares about.

## Revisit when

Classification or segmentation models are accepted, or the hosted service needs
stronger isolation.
