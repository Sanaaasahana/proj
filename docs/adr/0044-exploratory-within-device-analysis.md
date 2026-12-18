# 0044. An exploratory within-device analysis, kept apart from the registered H1 analysis

- Status: Accepted
- Date: 2026-12-18
- Deciders: Sahana

## Context

P2-H1 data now exists for one device, the laptop: 75 cells, of which 9 are flagged
noisy. The registered H1 analysis needs all three devices. It evaluates across devices
(zero-shot, few-shot), on the held-out model family, and once on `final_test`. The 18 Dec
evening plan asked for a laptop-only look at ForgePredict now. That look must use only
train and calibration configurations, leave out noisy cells, and be labelled
exploratory. If P2-H1 does not name such an analysis, it must stay separate from the
registered one.

P2-H1 names no within-device analysis. Its sensitivity analyses, such as seeds and
noisy or busy exclusion, are variations of the registered settings.

## Decision

- **`edgeforge predict evaluate P2-H1 --exploratory-within-device NAME`** runs
  `edgeforge.predict.explore` instead of the registered analysis. The registered code
  in `edgeforge.predict.analysis` is not changed.
- **What it reads, so nothing leaks into the registered analysis:**
  - only the training family, so the held-out `nanodet-plus` models are not looked at
    in any role;
  - only configurations whose frozen role is `train` or `calibration`, so `final_test`
    is never read, and `--final-test` is refused with this flag;
  - only the named device;
  - no noisy variants. `--exclude busy` is allowed as well.
- **Two splits:**
  - `within_device_split`: fit on train-role configurations and evaluate on
    calibration-role ones. There is no interval, because the calibration variants are
    the test set.
  - `within_device_leave_one_model_out`: for each training model, fit on the other two
    and evaluate on it. The three folds are pooled into one cell.
- **Labelling:** the report has `analysis: exploratory_within_device`,
  `registered: false` and a statement, printed before and after the tables. It says the
  result is one device, is not evidence for or against H1, and has unadjusted,
  descriptive p-values. There are no primary outcomes and no Holm correction.
  Its results are not written to `hypothesis-status.md` as H1 results.
- **Running it away from the laptop.** Smart App Control may block scikit-learn's
  compiled extensions on the laptop. So `edgeforge predict export P2-H1 --db DB --out
  FILE` writes the settled variants to JSON. That needs the database but not
  scikit-learn. `predict evaluate --examples FILE` then reads the export instead of a
  database, in the registered or the exploratory mode. The export records the
  protocol's id and file hash, and each row's configuration key is checked on reading.
- **No protocol amendment is needed.** The analysis adds a separately labelled look at
  data the registered analysis also uses. It changes no registered setting, split,
  holdout or threshold, and it does not read `final_test` or the held-out family.
  ForgePredict's hyperparameter grid is fixed in code (ADR 0040), so there is nothing
  for these results to tune. If they lead to a change in ForgePredict before the
  registered run, that change is a deviation to record in `hypothesis-status.md`.

## Consequences

- ForgePredict can be checked on real laptop data today without touching the
  registered evaluation.
- The within-device numbers will look better than the registered cross-device ones,
  because the device is seen in training. The statement and the setting names make
  that clear.

## Alternatives considered

- **Run the registered analysis on the laptop alone.** Zero-shot and few-shot need
  other devices, and the in-distribution setting reads `final_test`. That would use
  up the final test.
- **Amend P2-H1 to add the analysis.** That is heavier than needed for a labelled,
  non-confirmatory look. An amendment would be right if this analysis became a
  primary outcome.

## Revisit when

- Data from the Raspberry Pi and the RTX box arrive and the registered analysis runs.
- A within-device result is wanted as a registered outcome: amend the protocol first.
