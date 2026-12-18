# Running EdgeForge on Windows

## Smart App Control and SQLAlchemy

Smart App Control (Windows 11) can block compiled Python extensions that it does not
recognise. SQLAlchemy's wheels ship such modules (for example
`sqlalchemy/engine/_util_cy.cp312-win_amd64.pyd`), and Python loads them in preference
to the pure-Python copies next to them. When they are blocked, any command that opens
the job database fails with an `ImportError` ("DLL load failed ... Application Control
policy").

Measurement commands do not need the database and keep working: `gate phase1`,
`bench run`, `device discover|check|status`, `models`, `eval`, `quantize`, `doctor`.
Commands that store or read records do need it: `db`, `jobs`, `agent`, `profile`,
`plan`.

To use those with Smart App Control on, reinstall SQLAlchemy without its compiled
modules. In the environment EdgeForge runs in (cmd):

```
set DISABLE_SQLALCHEMY_CEXT=1
python -m pip install --force-reinstall --no-deps --no-binary sqlalchemy "sqlalchemy==<installed version>"
```

`DISABLE_SQLALCHEMY_CEXT` is read by SQLAlchemy's build, so it only has an effect
together with `--no-binary` (building from the source distribution). The result is
pure Python and slower on large result sets, which does not matter for EdgeForge's
local database. Check it with:

```
python -c "from sqlalchemy.util import has_compiled_ext; print(has_compiled_ext())"
```

which prints `False` after the reinstall. The repository's lock file and CI keep the
normal wheels; this is a per-machine change.

## Running the CLI

Where Smart App Control blocks the `edgeforge.exe` launcher that pip or uv creates,
run the CLI as `python -m edgeforge ...` instead.
