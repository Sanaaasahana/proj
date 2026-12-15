# Experiment protocols

Before an experiment runs, its protocol is committed here as `P<n>-<hypothesis>.md` and
from then on is never edited (the same hash pin as registered hypotheses). A run that
needs a change gets a new protocol file that names the one it supersedes. The status
file records which protocol each hypothesis uses.

A protocol fixes, in advance:

- **Hypothesis:** which registered hypothesis it tests.
- **Data:** split registry file and digest, datasets and splits used; for video, the
  sequences or scenes, never individual frames.
- **Workloads:** models, variants, deployment specs, contention schedules.
- **Devices:** fingerprint ids, driver and runtime versions, power and thermal setup.
- **Sample sizes:** repeats per configuration, runs per repeat, seeds (list them),
  search budgets, few-shot k.
- **Metrics:** exact metric names (manifest v2) and how each outcome is computed.
- **Stopping criteria:** when a run ends, when a configuration is abandoned, and what
  happens to failed runs (reported, never silently dropped).
- **Analysis:** tests, corrections, effect sizes, the code and command that produce
  every table and figure.

## Required in specific protocols

Sahana asked (15 Dec) that the frozen protocols state these explicitly:

- **ForgePlan (H5):** how each spec's verdict (feasible, infeasible, insufficient
  evidence) is decided by the oracle, and which specs of the missing-evidence suite
  are expected to fall in each verdict.
- **ForgeSearch (H6):** the budget, and the rank-based scoring of searches that find no
  feasible configuration, with the sensitivity analysis on successful searches only.
- **Adaptive runtime (H7):** the window length W, every constraint checked per window
  including the memory budget, and quality scored on every labelled frame with skipped
  and dropped frames carrying the last emitted output.
- **Every protocol:** that results from the initial three devices are exploratory,
  reported per device with effect sizes, with no generalisation beyond them.
