---
name: setup-venv
description: Create the Python virtualenv (.venv) at the repo root used by the Python analysis tooling (analyze-run scripts, arenai_agent/python). Run when `./.venv/bin/python` is absent. Not needed to format, check or commit.
---

# Setup venv

Idempotent. From the repo root:

```shell
[ -d .venv ] || python -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python --version
```

- Never recreate an existing `.venv`.
- Call `./.venv/bin/…` directly; never `source` the activate script (non-interactive shell).
- Windows: `.venv\Scripts\python.exe`.
- Packages of the Python tooling: `docs/USAGE.md` (`arenai_agent/python/requirements.txt`).
- Formatting and checks need no Python: skill `final-check`.
- Report: venv created or already present, Python version.
