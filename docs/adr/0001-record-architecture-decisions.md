# 0001. Record architecture decisions

- Status: Proposed
- Date: 2026-12-15
- Deciders: Sahana

## Context

EdgeForge is built by Claude writing pull requests and Sahana reviewing and approving
them, about six hours a day alongside a day job. Decisions made in chat or in a pull
request thread are hard to find weeks later, and a daily report of decisions taken
needs one place to read them from.

## Decision

We will record every significant architecture decision as a short Markdown ADR in
`docs/adr/`, numbered sequentially, using the template in `0000-template.md`. An ADR is
`Proposed` while its pull request is open and `Accepted` when it merges. Accepted ADRs
are not rewritten; a changed decision gets a new ADR that supersedes the old one. Each
pull request also lists the decisions it takes in its description.

## Consequences

- Anyone can see why the system looks the way it does without reading chat history.
- The daily report can be compiled from merged ADRs and pull request descriptions.
- Writing an ADR adds a few minutes to each decision; small, local choices stay in the
  pull request description only.

## Alternatives considered

- **Decisions only in the planning document**: one document drifts from the code and
  has no review trail.
- **Decisions only in pull request descriptions**: searchable on GitHub but not in the
  repository, and lost if the hosting changes.

## Revisit when

Not expected.
