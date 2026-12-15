# 0013. Security baseline for a server that runs untrusted models

- Status: Proposed
- Date: 2026-12-15
- Deciders: Sahana

## Context

Once anyone besides Sahana uses the hosted server, every uploaded model, calibration set
and archive is untrusted input that the server inspects, compiles and runs.

## Decision

We will apply this baseline from the first hosted release:

- Accounts by invitation only; two roles (admin, user); session login for the UI and
  revocable API tokens for the CLI and agents.
- Authentication on every route except login and health, checked by an automated test
  that walks every route.
- Uploads: ONNX only (ADR 0008), size caps, hashed on upload, stored by hash.
- Compile and benchmark jobs run in containers with no network, no secrets, a non-root
  user, and CPU, memory and time limits.
- Dependency audit in CI, and a container isolation check before each release.

## Consequences

- Invited users can be onboarded without building sign-up abuse controls.
- Every job pays container start-up time.
- Opening public sign-up needs further work first (quotas, rate limits, external
  review).

## Alternatives considered

- **Open sign-up from the start**: needs abuse controls and a review before any real
  users, delaying the beta.
- **No sandboxing for trusted users**: one compromised account would expose the server.

## Revisit when

Public sign-up is opened; then add quotas, rate limits and an external security review.
