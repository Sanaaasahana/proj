# H4. Adaptive runtime: does adaptation reduce constraint violations under contention?

- Registered: 2026-12-15
- Supersedes: none

## Question

Under CPU contention, does the adaptive runtime (variant switching and detection-rate
adaptation with hysteresis) keep a deployment within its constraints for longer than the
best static configuration, without giving up more quality than the spec permits?

## Definitions

- **Window:** consecutive non-overlapping windows of W seconds of stream time; W is set
  in the deployment spec and fixed in the protocol.
- **Violated window:** a window in which any hard constraint of the deployment spec is
  broken, evaluated on that window's frames: end-to-end latency at the spec's
  percentile above its limit, throughput below the required frame rate, or dropped
  frames above the permitted share.
- **Violation-seconds:** the number of violated windows times W, normalised to 10
  minutes of stream time.

## Settings and units of analysis

- Contention: background CPU load profiles from manifest v2, schedule fixed in the
  protocol.
- Video: labelled sequences not used for tuning, split by sequence or scene.
- Unit of analysis: a (device, sequence) pair; repeated runs are reduced to their
  median first.

## Primary outcomes and success thresholds

- When the best static configuration has violation-seconds above zero: at least 30%
  fewer violation-seconds for the adaptive runtime, with the 95% interval of the
  difference excluding zero.
- When the best static configuration has zero violation-seconds, a relative reduction
  is undefined: the adaptive runtime must also have zero, and these cases are counted
  and reported separately rather than dropped.
- In both cases: quality on the labelled video within the spec's permitted
  degradation.

## Secondary outcomes (reported, no pass threshold)

- Throughput (frames per second processed).
- Dropped frames (share of input frames).
- End-to-end latency at p50, p95 and p99.
- Switching overhead: number of switches per minute, and time from a switch decision
  to the first frame served by the new variant.
- Scheduler overhead: CPU time of the controller as a share of total CPU time, and the
  latency it adds per frame.

## Baselines

- Best static configuration chosen with hindsight on the evaluation run.
- Best static configuration chosen on tuning data only (the deployable baseline).
- A simple adaptive baseline: threshold-based detection-rate adaptation without
  variant switching or hysteresis.

## Analysis

The primary comparison is against the hindsight static baseline; the other two
baselines are reported the same way as secondary comparisons. Per device: paired
Wilcoxon across sequences on violation-seconds, Holm-corrected;
95% bootstrap intervals of the paired difference; effect sizes as in the shared rules.
Tuned scene types and unseen scene types reported separately.

## Data

Labelled video sequences from the split registry; workloads and contention schedule
from the protocol.
