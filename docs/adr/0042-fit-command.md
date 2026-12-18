# 0042. `edgeforge fit`: evidence, plan, file, one report

- Status: Accepted
- Date: 2026-12-18
- Deciders: Sahana

## Context

By 18 Dec the pieces existed but had to be run by hand in order: `profile` measures a
grid, `quantize` makes copies, `plan` (ForgePlan v0, ADR 0037) picks a variant, and
ForgePredict v0 (ADR 0040) predicts latency and memory. The 18 Dec plan asked for one
command: model + device + constraints, then profile or predict, then ForgePlan, then
quantize if needed, then one report.

## Decision

- **One command, two kinds of evidence.** `edgeforge fit SPEC --model M --db DB` with
  `--evidence measure` (default, this machine) or `--evidence predict` (any device with a
  discovery profile, nothing run). The plan spec is the existing plan-spec v1.
- **Measuring is staged so quantization happens only when needed.** Stage 1 profiles FP32
  and FP16 on every installed backend and device (or those given). If that yields a
  feasible plan, fit stops: INT8 is not made, because quantizing costs time and accuracy.
  Otherwise, if a calibration set is given, stage 2 quantizes and profiles INT8, and the
  plan is made again over both stages. A stage stopped by the free-memory floor never
  leads to stage 2. Without a calibration set the report says INT8 may help and how to
  get one.
- **The plan covers exactly this run's cells**, including cells recorded before under the
  same conditions (resumable, nothing rerun), and never older records measured under
  other conditions.
- **Predictions are checked at the upper end of the 90% split-conformal interval.**
  ForgePredict is refitted from the protocol data in the database (no saved model, as in
  ADR 0040): train-role variants train it, calibration-role variants set its interval,
  and final-test variants are never read, so `fit` cannot leak into the H1 final test.
  A predicted variant is feasible only if it is feasible at that bound. An unbounded
  interval is no evidence. Metrics ForgePredict v0 does not predict (anything but p50
  latency and peak memory) are no evidence, so a spec that limits them gets
  "insufficient evidence" and a pointer to measure.
- **Predicted setups:** the target's own setups when the data has any; otherwise only CPU
  setups seen elsewhere (every device has a CPU, not every GPU backend), with a note.
- **The plan's file is made if needed:** an INT8 copy (curated model with a calibration
  set), or an FP16 copy for a backend that does not convert on load. `--no-make` only
  reports it. A newly made INT8 file's accuracy is not measured by fit; the report says
  to run `edgeforge eval quantized`.
- **A model family** (added 18 Dec evening): `--model` may repeat when measuring. Every
  model's variants go into one ForgePlan run, so the objective (e.g. `coco_map50_95` with
  a `--quality` file) chooses the model as well as backend and precision. Stage 2
  quantizes only the models given a calibration set (`--calibration MODEL=DIR`); the
  report names the others. Prediction stays one model at a time. The report lists
  `models` (fit report version 2).
- **One report:** printed summary, and with `--out` a JSON document (fit report version 2)
  with the spec, stages and cell outcomes, candidates, predictions with intervals, the
  ForgePlan result, the model file and notes. Exit status 0 only with a feasible plan.

## Consequences

- Users get one entry point; the existing commands stay for finer control.
- Measuring on the laptop keeps the profile safety rules: one cell at a time, the
  free-memory floor, per-repeat memory and time limits.
- Predicted plans are conservative by construction; with few calibration variants they
  give "insufficient evidence" rather than a guess.
- Accuracy limits on INT8 plans need an accuracy evidence file (`--quality`) for the
  quantized file; fit does not run COCO evaluation itself.

## Alternatives considered

- **Profile FP32, FP16 and INT8 in one pass.** Simpler, but quantizes even when FP32
  already fits, and spends the most expensive step first.
- **Check predicted limits at the point prediction.** Plans more often, but the point
  prediction is a central estimate: a variant predicted just inside a limit breaks it
  about as often as not.
- **Save a trained ForgePredict model for fit.** Faster, but pickle files are unsafe to
  load and would drift from the data; refitting takes seconds.

## Revisit when

- ForgePredict predicts more metrics (throughput, load time, accelerator memory).
- Fit should evaluate accuracy itself (needs datasets on the measuring machine).
- The server runs fit as a job on remote agents (Phase 4).
