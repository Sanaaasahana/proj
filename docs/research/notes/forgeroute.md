# ForgeRoute: prior work

- Status: draft, references unchecked
- Supports: no hypothesis yet. ForgeRoute is Phase 9, and a hypothesis will be
  registered before its experiment.

## Problem

Run a cheap model first and send an input to a larger model, or to another device,
only when the cheap model is likely to be wrong. The aim is close to the large model's
accuracy at close to the small model's cost.

## Closest prior work

- **Cascades.** The Viola and Jones detector cascade (CVPR 2001) is the classic.
  Big/little networks (Park et al., CODES+ISSS 2015) apply the idea to DNNs on low-power
  devices.
- **Learning when to defer.**
  - IDK cascades (Wang et al., UAI 2018) learn "I don't know" outputs that route to the
    next model.
  - Selective classification (Geifman and El-Yaniv, NeurIPS 2017) chooses rejection
    thresholds with risk guarantees.
  - Learning to defer (Madras et al., NeurIPS 2018) trains the deferral decision.
- **Early exits.** BranchyNet (Teerapittayanon et al., ICPR 2016) exits inside one
  network when confident.
- **Cascades for large models.** FrugalGPT (Chen et al., 2023) routes queries between
  LLM APIs by a learned scorer. Its method is general, not limited to vision.

## Baselines to include

1. Small model only, and large model only (the two ends).
2. A confidence-threshold cascade (maximum score below t goes to the large model),
   with t tuned on the tuning split.
3. An oracle router that knows which inputs the small model gets wrong. This is the
   upper bound.

## What EdgeForge claims differently

- The router predicts the small model's error for detection, where confidence is per
  box, not per image.
- Routing decisions respect the deployment spec's latency and device constraints,
  including cross-device hops measured by the agent.

## Risks

- Error predictors are often only slightly better than confidence thresholds.
  Report the gap to the oracle router, whatever it is.
