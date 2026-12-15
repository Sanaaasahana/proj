# 0018. Split registry with content-hashed, frozen dataset splits

- Status: Accepted
- Date: 2026-12-15
- Deciders: Sahana

## Context

Plan revision 3 adopts a research methodology from Phase 1: every dataset is split into
disjoint training, calibration, tuning and final-test sets, each frozen by content hash;
a test fails if any image appears in two sets; and a split registry naming held-out
devices and model families is committed before any predictor is trained. Dataset files
get renamed, re-downloaded and copied between machines, so file names are not a
reliable identity.

## Decision

We will identify a sample by the SHA-256 of its file bytes and keep a versioned
`SplitRegistry` contract (schema version 1) with, per dataset, each split's sorted
sample hashes and a digest over them, plus the held-out devices and model families.
Loading a registry verifies every digest and rejects any sample that appears in more
than one split of any dataset, across datasets too. Splits are made by
`assign_splits`, which orders samples by the SHA-256 of a fixed salt and the sample
hash and cuts by the requested fractions (largest-remainder rounding, at least one
sample per split). Pre-registered hypotheses live in `docs/research/hypotheses.md`.

## Consequences

- Leakage is impossible to commit unnoticed: the registry will not load.
- Byte-identical copies of one image are one sample, so they cannot straddle splits;
  re-encoded or resized copies are different bytes and are not caught (a perceptual
  near-duplicate check is a possible later addition).
- Assignment does not depend on file order, and growing a dataset moves few samples.
- Documents are capped at 1 MiB (about 12,000 samples); larger datasets will keep
  sample lists as artifacts referenced by digest.

## Alternatives considered

- **Split by file name or index**: breaks when files are renamed or reordered.
- **Random split with a seed**: reproducible only with the same file order and the same
  random number generator.
- **Store only split digests**: proves a split did not change but cannot show which
  sample leaked.

## Revisit when

A dataset exceeds the document cap, or near-duplicate images are found across splits.
