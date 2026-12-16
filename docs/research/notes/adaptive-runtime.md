# Adaptive runtime and ForgeRecover: prior work

- Status: draft, references unchecked
- Supports: H7 (fewer constraint violations under contention, quality on every
  labelled frame)

## Problem

Keep a running video pipeline within its latency, throughput, dropped-frame and
memory constraints when the device is contended or throttles. The runtime switches
model variants and the detection rate, with hysteresis. ForgeRecover is the state
machine that steps down and back up a violation ladder, and recovers from runtime
failures.

## Closest prior work

- **Configuration adaptation in video analytics.**
  - VideoStorm (Zhang et al., NSDI 2017) trades quality for resources across queries.
  - Chameleon (Jiang et al., SIGCOMM 2018) re-profiles configurations periodically,
    exploiting temporal correlation.
  - AWStream (Zhang et al., SIGCOMM 2018) adapts to network bandwidth.
- **Adaptation on the device under contention.**
  - ApproxDet (Xu et al., SenSys 2020) adapts a detector's knobs to content and
    contention on embedded boards. It is the closest work to H7.
  - LiteReconfig (Xu et al., EuroSys 2022) adds a cost-aware scheduler for switching.
  - NestDNN (Fang et al., MobiCom 2018) uses nested models for multi-tenant resource
    changes.
- **Frame filtering.** NoScope (Kang et al., VLDB 2017) and Reducto (Li et al.,
  SIGCOMM 2020) skip frames cheaply. This matters because H7 scores skipped frames by
  carrying the last output forward.
- **Serving systems.** Clipper (Crankshaw et al., NSDI 2017) and INFaaS (Romero et al.,
  USENIX ATC 2021) choose variants per request in the data centre.
- **Recovery patterns.** Circuit breakers and bulkheads (Nygard, *Release It!*, 2007)
  are the engineering basis for ForgeRecover's failure states.

## Baselines to include in H7

1. The best static configuration chosen with hindsight on the same trace (registered).
2. A static configuration chosen by ForgePlan without contention, which is what a user
   would deploy.
3. A threshold controller without hysteresis, which isolates the value of hysteresis
   by counting oscillations.
4. If it can be reproduced within the time box, an ApproxDet-style controller using
   the same variants.

## What EdgeForge claims differently

- Violations are measured against the user's deployment spec, including memory budgets.
- Quality is scored on every labelled frame, including skipped ones. A controller
  cannot look good by dropping hard frames.
- Contention traces are recorded and replayed, so every controller sees the same
  conditions (background load, ADR 0023).

## Risks

- Lab contention is synthetic (CPU load processes). Report that results may not carry
  over to real co-located workloads.
