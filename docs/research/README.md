# Research notes and methodology

EdgeForge's intelligence engines (ForgePredict, ForgePlan, ForgeSearch, the adaptive
runtime, ForgeRoute) make research claims. Every claim follows the methodology in the
plan (section "Research methodology"); this folder holds what that methodology commits
to in writing.

| File | What it is | Rule |
| --- | --- | --- |
| [`hypotheses.md`](hypotheses.md) | Each experiment's question, metric and success threshold | Registered (status `Registered`) in a commit **before** the experiment runs; git history proves the order. Never edited after registration: a change is a new entry. |
| `split-registry.yaml` | Frozen dataset splits and the held-out devices and model families | Committed before any predictor is trained. Added with the first frozen COCO subsets. Loading it fails if any sample appears in two splits. |
| `notes/<topic>.md` | One literature note per component | Names the closest prior work and what EdgeForge claims differently. Drafted in Phases 1 to 3, updated before each experiment. |

## Dataset splits

Every dataset is split into disjoint `train`, `calibration`, `tuning` and `final_test`
sets (`edgeforge.contracts.research`, ADR 0018):

- A sample is identified by the SHA-256 of its file bytes, so renames do not matter and
  byte-identical copies are the same sample.
- `assign_splits(samples, fractions, salt=...)` assigns samples by hash order with a
  fixed salt: the result does not depend on file order and is reproducible.
- Each split stores its sorted sample hashes and a digest over them. Changing a sample
  breaks the digest; `verify_files` checks the files on disk against a frozen split.
- `final_test` is used only for reported results.

A registry document is capped at 1 MiB like every contract, which is about 12,000
samples. Larger datasets will store each split's sample list as an artifact and keep
only its digest in the registry.

## Statistics

At least 5 repeats per configuration (more when the coefficient of variation is above
5%); medians with 95% bootstrap intervals; paired Wilcoxon signed-rank tests with Holm
correction; effect sizes; negative results reported. The lab has one unit of each
device model, so devices, not runs, are the unit of analysis: intervals resample
devices (cluster bootstrap). In-distribution and shifted conditions are reported
separately. Helpers for these arrive in `edgeforge.research.stats`.
