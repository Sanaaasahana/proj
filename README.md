# EdgeForge

EdgeForge fits AI models to the limits of edge hardware and adapts them at runtime.
You describe a workload (task, device, streams, latency, memory and quality limits);
EdgeForge measures, plans, compiles and packages a deployment that meets it, and the
runtime keeps it within those limits under load.

It runs in two modes on one core library:

- **Server mode**: a self-hosted web tool (web UI, API, job queue, device agents).
- **Local mode**: the same core as a command-line tool on one machine, with no server.

> Status: Phase 0 (foundations). Nothing here is usable yet. The architecture and the
> phase plan are recorded as [architecture decision records](docs/adr/).

## Development

Requirements: Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). Linux and
Windows are supported and tested in CI. On Windows with Smart App Control, see
[docs/windows.md](docs/windows.md).

```sh
uv sync                 # create .venv with the package and dev tools
uv run pytest           # tests
uv run ruff check       # lint
uv run ruff format      # format
uv run mypy             # strict type check
uv run edgeforge --version
```

### Data contracts

The formats that tie EdgeForge together live in `src/edgeforge/contracts/` as Pydantic
models. So far: the benchmark manifest (how a measurement is taken), the benchmark
result (what it produced), the deployment spec (the YAML a user writes to say what a
deployment must achieve), the Model Passport (the generated record of a model, its
licence, variants, accuracy and benchmarks) and the device agent protocol messages. Their JSON Schemas are generated into [`schemas/`](schemas/);
after changing a contract model, regenerate and commit them:

```sh
uv run edgeforge schemas export          # rewrite schemas/
uv run edgeforge schemas export --check  # exit 1 if schemas/ is stale (a test does this too)
```

To see what the agent reports about a machine (fingerprint, PCI and USB inventory,
warnings, and with `--bench` about a second of CPU microbenchmarks):

```sh
uv run edgeforge device discover --bench
```

To run a benchmark manifest with ONNX Runtime on the CPU (install the extra with
`pip install 'edgeforge[onnxruntime]'`; the dev environment already has it):

```sh
uv run edgeforge bench run manifest.yaml model.onnx --out result.json
```

To run benchmarks as jobs through the device agent (local mode, ADR 0024): create the
job database, queue a job, run the agent on the device, then read the report. `--db`
takes a SQLite file path or a PostgreSQL URL shared by the lab machines.

```sh
uv run edgeforge db upgrade --db lab.db
uv run edgeforge jobs submit --db lab.db --store store/ manifest.yaml model.onnx
uv run edgeforge agent run --db lab.db --store store/ --once
uv run edgeforge jobs show --db lab.db JOB_ID
```

Files under `tests/fixtures/contracts/v1/` and `v2/` are compatibility fixtures: every
later release must still load them, so they are never edited, only added to. When a
contract's `schema_version` goes up, copy its last generated schema file into
`src/edgeforge/contracts/frozen_schemas/` first; frozen schemas are exported unchanged
so tools reading old documents keep a schema for them.

### Database tests

Database tests always run on SQLite. To also run them on PostgreSQL (CI does), point
them at a server whose user may create databases; each test creates and drops its own:

```sh
EDGEFORGE_TEST_POSTGRES_URL=postgresql+psycopg://postgres:postgres@localhost:5432/postgres \
  uv run pytest tests/db
```

`uv.lock` is committed; CI runs with `UV_LOCKED=1`, so after changing dependencies in
`pyproject.toml` run `uv lock` and commit the result.

### Web UI

The web UI in [`web/`](web/) is a React + TypeScript single-page app built with Vite
(ADR 0003). It needs Node.js 22.12 or newer and pnpm (the version is pinned in
`web/package.json`; `corepack enable` picks it up).

```sh
cd web
pnpm install            # dependencies, from the committed pnpm-lock.yaml
pnpm dev                # dev server; /api is forwarded to EDGEFORGE_API_URL (default http://127.0.0.1:8000)
pnpm lint               # ESLint, strict type-aware rules
pnpm typecheck          # tsc, strict
pnpm test               # Vitest + Testing Library
pnpm build              # type check, then build into web/dist
```

## How changes land

Every change is a pull request with its tests. CI must pass (lint, strict type check,
and tests on Linux and Windows with Python 3.11 and 3.12) and the maintainer approves
every merge. Each design decision is written down as an ADR in [`docs/adr/`](docs/adr/)
and summarised in the pull request description.

## Licence

No licence has been chosen yet, so all rights are reserved. A licence will be chosen
before the repository is made public or accepts outside contributions.
