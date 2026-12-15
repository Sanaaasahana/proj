# 0003. FastAPI for the API and a React single-page app for the web UI

- Status: Proposed
- Date: 2026-12-15
- Deciders: Sahana

## Context

The design document proposed Next.js with TypeScript for the UI and FastAPI for the
API. The hosted tool needs sign-in, device and model lists, live telemetry and charts,
but no public, search-indexed pages. Every backend and ML library EdgeForge uses is
Python-first.

## Decision

We will build the API with FastAPI and the web UI as a React + TypeScript single-page
app built with Vite. In production the API serves the built UI as static files, so no
Node process runs. The UI's API client is generated from the server's OpenAPI schema.
TypeScript runs in strict mode; pnpm, ESLint and Vitest are the UI tooling, with
Playwright for end-to-end tests.

## Consequences

- One container fewer in production than with Next.js, and one language on the server.
- UI types are generated from the API, so a changed endpoint breaks the UI build instead
  of failing at runtime.
- No server-side rendering: acceptable for a signed-in tool, not for marketing pages.
- FastAPI gives async handlers for long polls and server-sent events (ADR 0007).

## Alternatives considered

- **Next.js (design document)**: needs a Node server in production, and its main
  benefits (server rendering, routing for public pages) do not apply to a signed-in
  tool.
- **Server-rendered templates with HTMX**: fewer moving parts, but live charts, a
  Pareto explorer and pipeline views are easier in a component framework.

## Revisit when

Public marketing or documentation pages need server-side rendering.
