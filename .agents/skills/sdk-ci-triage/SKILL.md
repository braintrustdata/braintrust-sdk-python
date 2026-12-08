---
name: sdk-ci-triage
description: Triage and reproduce Braintrust Python SDK CI failures. Use when asked why CI failed, to fix broken CI on a PR, to inspect a failing GitHub Actions job, or to map a failing matrix job back to the exact local nox session, provider version, or workflow step that must be reproduced.
---

# SDK CI Triage

Use this skill when the task is about GitHub Actions failures in the Braintrust Python SDK repo.

CI here is heavily matrixed, so a job name rarely tells you which local command failed. The goal is to map the failing job to the exact workflow step, nox session, provider version, and Python version, reproduce that locally, and fix the root cause. Triage is done when the exact failing command passes locally and you can explain why it failed. Broaden to more sessions only when the fix touches shared code; a full local run is slow and rarely reproduces one job.

## Where Things Live

- `.github/workflows/checks.yaml`: job definitions, the Python/OS/shard matrix, and the exact commands CI runs
- `py/noxfile.py`: session names, parametrized versions, and what each session installs
- `py/scripts/nox-matrix.py` and `py/scripts/session-weights.json`: how sessions are filtered by Python/OS compatibility and assigned to shards
- `py/nox_session_constraints.py`: per-session Python limits, such as `min_python` for one version
- `.github/workflows/adk-py-test.yaml`, `.github/workflows/langchain-py-test.yaml`: reusable workflows for the separate packages under `integrations/`
- `py/src/braintrust/conftest.py`: VCR record modes and test fixtures
- `py/Makefile`: lint, build, and wheel targets

## CI Shape In This Repo

`checks.yaml` has these jobs:

- `lint`: pre-commit on the PR diff
- `ensure-pinned-actions`: checks that workflow actions are pinned to SHAs
- `api-codegen`: tests the API client generator and checks committed output (`make -C py test-api-codegen check-api-client-codegen`)
- `static_checks`: Ubuntu-only Python matrix for `pylint` and `test_types`
- `smoke`: install/import matrix across Python and OS
- `nox`: provider and core test matrix, sharded through `py/scripts/nox-matrix.py`
- `adk-py`, `langchain-py`: reusable workflows for the `integrations/` packages
- `upload-wheel`: builds the wheel and runs the `test_wheel` smoke tests against it
- `checks-passed`: aggregates the jobs above into one pass/fail result

The most common failure source is the `nox` matrix job; `pylint` and `test_types` failures surface through `static_checks`, not `nox`.

## GitHub CLI Playbook

`gh` answers most log questions faster than the web UI:

```bash
gh pr checks <pr-number> --repo braintrustdata/braintrust-sdk-python
gh run list --repo braintrustdata/braintrust-sdk-python --limit 10
gh run view <run-id> --repo braintrustdata/braintrust-sdk-python
gh run view <run-id> --repo braintrustdata/braintrust-sdk-python --log-failed
gh run view --job <job-id> --repo braintrustdata/braintrust-sdk-python --log-failed
```

When you need structured data for job names, statuses, and ids:

```bash
gh api repos/braintrustdata/braintrust-sdk-python/actions/runs/<run-id>/jobs \
  --jq '.jobs[] | {name: .name, status: .status, conclusion: .conclusion, id: .id}'
```

When you already know the job id and want raw logs:

```bash
gh api repos/braintrustdata/braintrust-sdk-python/actions/jobs/<job-id>/logs
```

## Reproducing On The Job's Python

`mise exec python@<version>` does not change the interpreter nox runs on: `mise.toml` activates `py/.venv`, so `nox`, `uv run`, and `mise exec python@<version> -- nox` all use `py/.venv`'s Python. CI builds `py/.venv` with the matrix Python, so a failure that only happens on one Python version won't reproduce this way. Run nox from an interpreter of that version with its own envdir instead:

```bash
mise install python@3.10
env -u VIRTUAL_ENV uvx --python "$(mise where python@3.10)/bin/python3.10" --from nox \
  nox -f ./py/noxfile.py -s "<session>" --envdir <scratch>/nox310
```

`uvx` is on `PATH` only in a mise-activated shell; otherwise prefix the command with `mise exec --`.

## How To Triage By Job Type

### `nox` matrix jobs

Job names look like this:

```text
nox (3.10, ubuntu-24.04, 0)
```

That means Python `3.10`, OS `ubuntu-24.04`, shard `0` of 6. The workflow runs:

```bash
mise exec python@<python-version> -- python ./py/scripts/nox-matrix.py <shard> 6 \
  --python-version '<python-version>' --os '<os>' \
  --exclude-static-checks \
  --exclude-session test_api_codegen
```

Add `--dry-run` to list the shard's sessions. Pass the job's `--python-version` and `--os`: the script drops sessions incompatible with them, and without the flags it uses your local interpreter and platform, so the shard can differ from CI's.

Then find the exact session in the failing logs, for example:

```text
nox > Running session test_google_genai(1.30.0)
...
nox > Session test_google_genai(1.30.0) failed.
```

Reproduce that session from `py/`, narrowing with `-- -k` if the logs name a test:

```bash
cd py
nox -s "test_google_genai(1.30.0)"
nox -s "test_google_genai(1.30.0)" -- -k "interactions"
```

Use the pinned version from the logs, not `latest`: older pins are where missing APIs and version gates show up. If the failure is specific to one Python version, see [Reproducing On The Job's Python](#reproducing-on-the-jobs-python).

### `lint`

The lint job runs pre-commit against the PR diff; reproduce it the same way:

```bash
mise exec -- pre-commit run --from-ref origin/main --to-ref HEAD
```

`cd py && make lint` runs the hooks on all files and then `pylint`.

### `static_checks`

The `static_checks` job runs `pylint` and `test_types` for each configured Python version:

```bash
mise exec python@<python-version> -- uv run --project ./py nox -f ./py/noxfile.py -s pylint test_types
```

Locally, `cd py && nox -s pylint` or `nox -s test_types` reproduces most failures. A failure on one Python version only, such as a vendor package whose `latest` pin requires a newer Python, needs that interpreter; see [Reproducing On The Job's Python](#reproducing-on-the-jobs-python).

### `smoke`

The smoke job validates install and import across OS and Python versions, so failures here happen before any tests start:

```bash
mise exec python@3.10 -- uv sync --project ./py --all-extras
mise exec python@3.10 -- uv run --project ./py python -c 'import braintrust'
```

### `upload-wheel`

Reproduce from `py/`:

```bash
cd py
make install-dev
make build
make test-wheel
```

The build rewrites `py/src/braintrust/version.py` temporarily.

`make test-wheel` runs the `test_wheel` nox session, which runs `py/tests/wheel/test_wheel.py` against the wheel in `dist/`. It is a non-default session (`nox -l` shows it with `- `), so a bare `nox`/`make test` and the sharded `nox` matrix skip it, and it fails if `dist/` has no wheel or more than one. Colocated tests are kept out of the wheel by `py/_build_hooks.py`. If `test_does_not_ship_tests` fails, a new test-only module or data file needs excluding there or in `[tool.setuptools.*]` in `py/pyproject.toml`. If `test_all_modules_import` fails, a shipped module imports a file or module that is missing from the wheel. `braintrust.test_helpers` is deliberately shipped because downstream test suites import it.

### Reusable workflows (`adk-py`, `langchain-py`)

These test the separate packages under `integrations/` with `uv sync`, `ruff check`, and `pytest` run from that package's directory, not through `py/noxfile.py`. Read the workflow file for the exact commands and run them from the same directory.

## Common Failure Patterns In This Repo

### 1. Version-matrix mismatch

This is the most common CI triage mistake.

Symptoms:

- import errors on older provider versions
- missing attributes or methods in pinned versions
- tests written against `latest` behavior only

Checklist:

- read the relevant version tuple in `py/noxfile.py`
- reproduce the exact pinned session from CI
- inspect `py/src/braintrust/integrations/versioning.py` when version routing is involved
- prefer feature detection or declarative version gating over ad hoc branching

### 2. Optional dependency assumptions

Symptoms:

- local machine passes because extra packages are installed
- CI fails in `test_core` or a focused provider session

Checklist:

- read the session in `py/noxfile.py` to see what gets installed
- remember `test_core` intentionally runs without vendor packages

### 3. VCR / cassette issues

Symptoms:

- cassette mismatch
- tests that work locally only with real credentials
- CI failures in VCR-marked provider tests

Checklist:

- local default is `record_mode="once"` and CI is `record_mode="none"` (`py/src/braintrust/conftest.py`), so a local run may have silently recorded a cassette that was never committed
- re-record only when behavior intentionally changed; a re-record otherwise hides the regression
- rerun narrowly with `-- -k <test>` under the exact nox session

### 4. Auto-instrument / import-order regressions

Symptoms:

- subprocess auto-instrument tests fail
- import-before-setup versus setup-before-import behavior diverges
- patcher idempotence regressions

Checklist:

- inspect `py/src/braintrust/auto.py`
- inspect `py/src/braintrust/integrations/auto_test_scripts/`
- run the narrowest affected provider session first

### 5. OS-specific failures

Symptoms:

- Windows-only path or shell issues
- Linux-only import/install behavior

Checklist:

- use the exact job's Python version and read the failing job name carefully
- avoid assuming POSIX-only shell behavior in Python-facing logic
- inspect path normalization and file handling code first when Windows alone fails

## What To Report Back

When answering a CI-triage question, report:

1. the exact failing workflow job
2. the exact failing nox session or command
3. the root cause, not just the symptom
4. the smallest local reproduction command
5. the likely fix path

Good example structure:

```text
The failing job is `nox (3.10, ubuntu-24.04, 0)`.
Within that shard, the failing session is `test_google_genai(1.30.0)`.
The root cause is that the tests import a symbol that does not exist in google-genai 1.30.0, even though it exists in newer versions.
You can reproduce it locally with `cd py && nox -s "test_google_genai(1.30.0)"`.
The fix is to gate the behavior for older versions or stop assuming the newer API exists in the pinned minimum version.
```
