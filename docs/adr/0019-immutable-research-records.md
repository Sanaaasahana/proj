# 0019. Registered hypotheses and protocols are immutable, hash-pinned records

- Status: Accepted
- Date: 2026-12-15
- Deciders: Sahana

## Context

Sahana approved hypotheses H1 to H4 with methodological adjustments and asked that
registered hypotheses be immutable records, with status updates and results stored
separately, and that each experiment's datasets, workloads, sample sizes, seeds,
metrics and stopping criteria be frozen before it runs. Git history alone shows when a
file changed but does not stop an edit.

## Decision

We will keep one file per registered hypothesis in `docs/research/hypotheses/` and one
file per frozen protocol in `docs/research/protocols/`. A test pins the SHA-256 of every
such file and fails if one is edited, deleted, or added without its hash. A change is a
new file that names the one it supersedes. Status, the protocol in use and results live
in `docs/research/hypothesis-status.md`, which is the only research record that is
edited. The rules shared by all hypotheses (exploratory three-device scope, no
pseudoreplication, statistics, frozen protocols, separate tuning, shift reporting,
video split by sequence) are themselves a pinned record.

## Consequences

- An accidental or quiet edit of a registered hypothesis cannot pass CI.
- Adding a record takes one extra step: its hash goes into the test in the same commit.
- Rewording even a typo means a superseding file; that is the intended cost.

## Alternatives considered

- **One hypotheses file with status columns**: status edits would touch the registered
  text, which is exactly what has to stay fixed.
- **Rely on git history only**: proves the order but does not prevent edits.

## Revisit when

Research records move to an external pre-registration service.
