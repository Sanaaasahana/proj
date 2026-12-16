# 0033. Calibration sets

- Status: Accepted
- Date: 2026-12-16
- Deciders: Sahana

## Context

Post-training quantization needs representative inputs. ADR 0018 already reserves a
calibration split in every frozen dataset, so calibration images never overlap the
images results are reported on. What was missing is the step from that split to
tensors a quantizer can read. Those tensors must be preprocessed exactly as the model
expects, or the INT8 scales will be wrong. They must also be pinned, so a quantized
model can name the data it was calibrated on.

## Decision

- **What a set is.** One model's preprocessing (its `ImageInput`, from the registry
  or from a custom model's I/O contract, ADR 0030) applied to the calibration split's
  images, stored as `inputs.npy` (float32, samples first) with a `calibration.yaml`
  manifest (`calibration-set.v1`).
- **What the manifest pins:**
  - the dataset name and split digest;
  - the preprocessing and its digest;
  - the tensor name, shape and dtype;
  - the ordered sample hashes;
  - the data file's SHA-256.

  `calibration_id` hashes all of these, so equal ids mean equal numbers. The contract
  rejects any field that disagrees with the others.
- **Which images.** Only the split named `calibration` can be used. By default the
  first 256 sample hashes in sorted order are taken (`--max-samples`, 0 means all),
  so the choice follows from the split alone. 256 images is about 1.2 GiB for
  640x640 inputs and about 0.5 GiB for 416x416.
- **Building streams.** Each image is decoded, preprocessed and written into a
  memory-mapped `.part` file, which is renamed when complete. Memory stays at one
  image, which keeps Sahana's laptop safe. A failure leaves no partial file.
- **Loading checks** the data hash and, given the model's preprocessing, that it
  matches the set's. The data is served read-only from the memory map.
- `edgeforge data calibration --dataset NAME --images DIR (--model ID | --contract
  FILE) --out DIR`.
- CI uses synthetic images. Real sets come from the frozen COCO split on the laptop.

## Consequences

- Quantized models can record the `calibration_id` they were calibrated with.
- A set belongs to one preprocessing. Models that share preprocessing (the YOLOX
  family at one input size) can share a set.
- The real COCO calibration set needs `docs/research/split-registry.yaml` to be
  committed with the frozen COCO dataset first.

## Alternatives considered

- **Preprocessing on the fly during quantization**: nothing pins what the quantizer
  saw, and every quantization run pays for image decoding again.
- **One file per sample**: thousands of small files; one array is faster and has a
  single hash.

## Revisit when

Non-image models arrive, or quantizers need more than one input tensor.
