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
