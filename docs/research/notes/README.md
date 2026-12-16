# Literature notes

There is one note per EdgeForge engine. Each note names the closest prior work, the
baselines our experiments must include, and what EdgeForge claims that is different.
Notes are drafts until the experiment they support starts.

| Note | Engine | Hypothesis |
| --- | --- | --- |
| [forgepredict.md](forgepredict.md) | ForgePredict: latency and memory prediction with uncertainty | H1 |
| [forgeplan.md](forgeplan.md) | ForgePlan: constraint planning and minimal relaxation | H5 |
| [forgesearch.md](forgesearch.md) | ForgeSearch: constrained multi-fidelity search | H6 |
| [adaptive-runtime.md](adaptive-runtime.md) | Adaptive runtime and ForgeRecover | H7 |
| [forgeroute.md](forgeroute.md) | ForgeRoute: error-predicting cascade routing | none yet (Phase 9) |

Rules:

- **References are first drafts written from memory on 16 December 2026.** Before the
  experiment a note supports, check each one against the paper (authors, venue, year,
  and the claim attributed to it), then mark the note "checked".
- A baseline listed under "Baselines to include" is either run in the experiment, or
  the protocol says why not.
- A claim of novelty must name the closest work and the concrete difference. "Nobody
  has done X" is not allowed without a search record (query, date, sources).
