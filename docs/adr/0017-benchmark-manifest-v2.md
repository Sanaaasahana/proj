# 0017. Benchmark manifest and result version 2, and how old versions upgrade

- Status: Accepted
- Date: 2026-12-15
- Deciders: Sahana

## Context

Plan revision 3 expands what a benchmark records: p99 latency, end-to-end latency with
a per-stage breakdown (decode, preprocess, inference, postprocess), accelerator memory,
thermal behaviour with throttling detection, and concurrent-workload profiles. Version 1
files must upgrade automatically, and a quantity that was not measured must never read
as zero. Version 1 results name their manifest by its conditions hash, and that link
must survive the upgrade. The job protocol embeds manifests and results, so it is
affected too.

## Decision

We will release schema version 2 of the manifest and the result:

- **New metrics**: `latency_ms_p99`; `e2e_latency_ms_p50/p95/p99`; `decode_ms_*`,
  `preprocess_ms_*`, `postprocess_ms_*` at p50, p95 and p99;
  `peak_accelerator_memory_mb`; `temperature_c_max`; `throttled_time_fraction`.
  Existing latency metrics stay model-only, as in version 1.
- **New protocol fields**: `thermal_sample_interval_s` (null: not sampled) and
  `background` (null: no deliberate load; otherwise CPU busy threads with a duty
  cycle). Both are measurement conditions, so they are part of the conditions hash.
- **Rules**: p99 needs at least 100 timed runs per repeat; end-to-end and per-stage
  metrics need dataset input, because random tensors skip decoding; thermal metrics
  need sampling switched on.
- **Not measured is explicit**: a requested metric without a value is stored as
  `{"not_measured": "unavailable" | "unsupported" | "failed", "detail": ...}`; a
  metric that was never requested is absent and `BenchmarkResult.outcome()` returns
  None. Neither is ever zero. Estimates cannot be "not measured", and a measured
  result needs at least one real value.
- **Upgrade from version 1** only changes `schema_version`: version 1 timed the model
  only, sampled nothing and started no load, which is exactly what the version 2
  defaults state, so nothing is invented. Upgraded results keep their version 1
  manifest hash; `BenchmarkManifest.answered_by()` accepts both the version 2 hash and,
  for manifests that use nothing new, the hash version 1 computed.
- **Job protocol**: `JobAssignment` and `JobReport` move to version 2 because they
  embed these documents; their version 1 messages upgrade by upgrading the embedded
  document. The other agent messages stay at version 1.
- **Old JSON Schemas are frozen**: the last generated schema of each superseded
  version is kept byte for byte in the package and still exported to `schemas/`, with
  a test that pins its hash.

## Consequences

- Every stored version 1 manifest and result still loads and still links.
- Queue latency, frame drops and switching overhead arrive with the runtime (plan
  Phases 3 and 5) as further metrics; adding enum values does not need a version bump,
  because older documents stay valid.
- `schemas/` now holds both versions of the four affected schemas.

## Alternatives considered

- **Store the version 1 hash in upgraded manifests**: extra field that every reader
  must understand; computing it on demand gives the same answer.
- **Zero or null for unmeasured metrics**: zero is indistinguishable from a real
  measurement and null carries no reason.
- **Upgrade embedded documents inside version 1 agent messages**: the version 1 JSON
  Schema would then describe something different from what the version 1 messages
  contain.

## Revisit when

A third manifest version is needed; at that point move version-specific upgrade code
into its own module per version.
