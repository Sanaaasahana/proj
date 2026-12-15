# Registered hypotheses

Each file `H<n>-<component>.md` is one registered hypothesis. Registration is the commit
that adds it; git history proves it came before its experiment. **A registered file is
never edited.** `tests/test_research_records.py` pins the SHA-256 of every file here, so
an edit fails CI. To change a hypothesis, add a new file that names the one it
supersedes, and record the change in [`../hypothesis-status.md`](../hypothesis-status.md).
Status changes and results never go in these files; they go in the status file and in
experiment reports.

## Rules for every hypothesis

These apply to all registered hypotheses and are part of each registration.

1. **Exploratory at first.** The first experiments use three wave 1 devices (laptop
   CPU, Raspberry Pi, RTX 5080), one physical unit each. They are exploratory: results
   are reported per device with effect sizes, and no claim is generalised beyond those
   devices or device classes.
2. **No pseudoreplication.** Repeated runs, seeds and frames are not independent units.
   They are aggregated (median) within their unit before any test. The unit is named in
   each hypothesis. Across devices, n = 3 supports description, not significance
   testing; pooled results are descriptive only.
3. **Statistics.** Paired Wilcoxon signed-rank tests across the named units, Holm
   correction across the comparisons in one hypothesis, two-sided, alpha 0.05. Effect
   sizes: median paired difference with a 95% bootstrap interval, and the matched-pairs
   rank-biserial correlation. Negative and null results are reported.
4. **Protocol frozen first.** Before an experiment runs, its protocol (datasets and
   split registry entries, workloads, sample sizes, seeds, metrics, stopping criteria,
   analysis) is committed under [`../protocols/`](../protocols/) and is then immutable
   like these files.
5. **Tuning is separate from evaluation.** Anything tuned (hyperparameters, thresholds,
   search settings) is tuned on `train`/`tuning` splits and tuning workloads only;
   `final_test` data and evaluation workloads are touched once, for the reported run.
6. **Shift reported separately.** In-distribution and shifted conditions (unseen model
   family, unseen device, other runtime or driver versions, hot vs cold thermal state,
   other concurrency, unseen scene types) are reported separately.
7. **Video is split by sequence or scene**, never by frame, so frames of one sequence
   never appear in two splits.

## Template

```text
# H<n>. <component>: <question>
- Registered: <date> (the commit adding this file)
- Supersedes: none | H<m>
## Question
## Settings and units of analysis
## Primary outcomes and success thresholds
## Secondary outcomes (reported, no pass threshold)
## Baselines
## Analysis
## Data
```
