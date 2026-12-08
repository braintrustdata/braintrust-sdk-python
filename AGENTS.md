# Braintrust SDK Agent Guide

This guide is for development of the Braintrust Python SDK in this repository.
If you need to learn more about Braintrust itself, see the Braintrust docs: https://docs.braintrust.dev

## Core Rules

- **Work from `py/`.** SDK source, tests, nox sessions, and the authoritative `Makefile` live there. The repo-root `Makefile` is a thin `mise exec` wrapper; use it for repo-level tasks such as `make develop` and `make fixup`.
- **Use `mise` for tools and the environment.** `mise.toml` pins the toolchain and activates `py/.venv`, and CI runs its steps through `mise exec`, so tools outside `mise` won't match CI.
- **Look up test commands and version coverage; don't infer them.** Session names, version pins, and CI membership are generated from config, so a name that looks right is often wrong:
  - `py/pyproject.toml` `[tool.braintrust.matrix]`: provider version pins, including what `latest` resolves to.
  - `py/noxfile.py`: reads those pins; session names, parametrized version matrices, and what each session installs.
  - `.github/workflows/checks.yaml`: which sessions CI runs, on which Python versions and OSes, and in which job.
  - `py/src/braintrust/integrations/versioning.py`: version gates for provider and integration code.
- **Fix bugs red -> green.** Add or update a test that fails on the bug, then fix it, so the test proves it catches the regression. Take a different approach only if the user asks.
- **Test provider behavior with cassettes, not mocks or fakes.** A mock encodes our guess of the provider's payload; a VCR cassette records the real one, and the matrix replays it for each provider version. This includes bugs in tracing or span shaping that happen after the SDK gets a real provider response.
  - Hand-written stand-ins for provider or framework objects count as fakes, even without `unittest.mock`: a plain function posing as a tool, a stub client or transport, or a dict/object built by hand to look like a provider response. Use the library's real classes (for example its built-in tools and real clients) and drive them with cassettes.
  - Provider integration tests (`py/src/braintrust/integrations/<provider>/test_*.py`) don't use `MagicMock`/`Mock`. Purely local tests such as `integrations/test_utils.py` are exempt, and a narrow `monkeypatch` that injects an error path recordings cannot provoke is allowed.
  - A mock or fake is the primary regression test only when you can say why a cassette is impractical; state that reason in the PR. "It's faster", "the bug is in local post-processing", or "a mock already exists nearby" are not reasons.
- **Don't assume optional provider packages are installed.** Each nox session installs only what it needs, and `test_core` runs without vendor packages, so a pass that relies on globally installed packages won't hold in CI.
- **Avoid `from __future__ import annotations`.** It changes runtime annotation behavior in ways that can break introspection. Prefer quoted forward references or `TYPE_CHECKING` guards, and add it only when those don't work.

## Repo Map

- `py/`: main Python package, tests, examples, nox sessions, build/release workflow
- `py/pyproject.toml`: single source of truth for package metadata, dependency groups, and provider version matrix
- `py/uv.lock`: committed lockfile for reproducible auxiliary dep resolution
- `py/src/braintrust/`: SDK source
  - top-level package files: core SDK
  - `wrappers/`: wrappers
  - `integrations/`: integrations API
  - `contrib/temporal/`: Temporal support
  - `cli/`, `devserver/`: CLI and devserver
  - `type_tests/`: static + runtime type tests
  - colocated `test_*.py`: local unit/integration tests
- `py/benchmarks/`: pyperf benchmarks
- `integrations/`: separate integration packages
- `docs/`: supporting docs

## Setup

Repo bootstrap:

```bash
mise install
make develop
```

SDK-focused setup:

```bash
cd py
make install-dev
```

Note: `install-dev` uses `uv sync` under the hood, reading dependency groups from `py/pyproject.toml`. There is no separate `requirements-dev.txt`.

## Done Criteria

A change is ready to hand off when:

- a test reproduces the bug or covers the new behavior, and the narrowest nox session(s) covering the change pass;
- version-gated provider changes pass on every matrix version the change can affect, not only `latest`;
- `cd py && make fixup` passes; it runs the pre-commit hooks across the repo, and CI's `lint` job runs the same hooks on the diff. For larger changes, `cd py && make lint` also runs `pylint`;
- integration changes pass the review checks in the [SDK integrations skill](.agents/skills/sdk-integrations/SKILL.md).

## Testing

Common commands:

```bash
cd py
make test-core
make lint      # pre-commit hooks, then pylint
make pylint    # pylint only
nox -l
nox -s "test_openai(latest)"
nox -s "test_openai(latest)" -- -k "test_chat_metrics"
```

Start with the narrowest session that covers the change and widen only when shared code changed: `nox -l` lists over 100 sessions, and CI runs them across six Python versions and two OSes. To reproduce a CI failure, run the exact session and version CI ran; the [CI triage skill](.agents/skills/sdk-ci-triage/SKILL.md) maps jobs to sessions.

### Provider and integration changes

Use the [SDK integrations skill](.agents/skills/sdk-integrations/SKILL.md) when changing integration patchers, tracing, or tests.

CI runs every version in a provider's matrix, and integrations carry version gates, fallbacks, and feature checks for older releases. Before changing provider behavior, read the provider's sessions in `py/noxfile.py` and its gates in `py/src/braintrust/integrations/versioning.py`, and test each matrix version the change can affect.

### Key test facts

- `test_core` runs without optional vendor packages.
- `test_types` runs pyright, mypy, and pytest on `py/src/braintrust/type_tests/`.
- CI runs `pylint` and `test_types` in the dedicated `static_checks` job on Ubuntu across the configured Python matrix, not inside the sharded `nox` job.
- The sharded `nox` job runs `py/scripts/nox-matrix.py` with `--exclude-static-checks`; run the same command from `checks.yaml` with `--dry-run` to list a shard's sessions locally.
- Wrapper coverage is split across dedicated nox sessions by provider/version.
- `make test-wheel` runs the `test_wheel` nox session (`py/tests/wheel/`) against the built wheel and requires `make build` first. Colocated tests are excluded from the wheel by `py/_build_hooks.py`.

## Type Tests

Use `py/src/braintrust/type_tests/` when changing generic type signatures such as:

- `Eval`
- `EvalCase`
- `EvalScorer`
- `EvalHooks`

Rules:

- add or update a type test for the intended usage pattern
- name files `test_*.py`
- use absolute imports such as `from braintrust.framework import ...`

Run with:

```bash
cd py
nox -s test_types
```

## VCR and Cassettes

The [VCR workflows skill](.agents/skills/sdk-vcr-workflows/SKILL.md) covers choosing coverage, re-recording rules, and recording failures. The facts most changes need:

- `py/src/braintrust/conftest.py` sets `record_mode="once"` locally and `"none"` in CI, so a local run can silently record a cassette that CI then can't find. Its fixtures also inject dummy API keys and reset global state.
- Integration cassettes are per version: `py/src/braintrust/integrations/<provider>/cassettes/<version>/` (e.g. `latest/`, `1.71.0/`). Nox sessions set `BRAINTRUST_TEST_PACKAGE_VERSION`, which `py/src/braintrust/integrations/conftest.py` uses to pick the subdirectory. Without it (a test file run directly), cassettes resolve to the base `cassettes/` directory, so record through nox. Test files don't define their own `vcr_cassette_dir` fixtures.
- Other cassette locations: `py/src/braintrust/cassettes/`, `py/src/braintrust/wrappers/cassettes/`, `py/src/braintrust/devserver/cassettes/`.
- Claude Agent SDK tests don't use HTTP VCR. They record the bundled `claude` subprocess's stdin/stdout transport with transport-level cassette helpers, also per version under `integrations/claude_agent_sdk/cassettes/<version>/`.
- Re-record HTTP or subprocess cassettes only when the behavior change is intentional; otherwise the re-record hides the regression the cassette would catch. If unsure, ask the user.

```bash
cd py
nox -s "test_openai(latest)" -- --disable-vcr
nox -s "test_openai(latest)" -- --vcr-record=all -k "test_openai_chat_metrics"
BRAINTRUST_CLAUDE_AGENT_SDK_RECORD_MODE=all nox -s "test_claude_agent_sdk(latest)" -- -k "test_calculator_with_multiple_operations"
```

Cassette hygiene:

- **Stale version directories.** When versions are dropped from `[tool.braintrust.matrix]`, their cassette subdirectories become orphaned. `cd py && make check-stale-cassettes` finds them (the pre-commit hook runs it when `pyproject.toml` or `cassettes/` change), and `python scripts/check-stale-cassettes.py --clean` deletes them. It maps directories to matrix keys through `[tool.braintrust.cassette-dirs]` in `py/pyproject.toml`; add an entry when a new integration gets versioned cassettes.
- **Unused files.** After deleting or renaming a cassette-backed test, run `cd py && make check-unused-cassettes INTEGRATIONS="<provider>"`. It replays every session that reads those cassettes across all matrix versions and reports files no test opened; `python scripts/check-unused-cassettes.py run <provider> --clean` deletes them. Omitting `INTEGRATIONS` checks every integration and is slow. An integration is skipped, not reported, if any of its sessions fails or is skipped (e.g. on the current Python version), and files next to skipped tests are listed for manual review rather than deleted. The script's docstring explains how reads are tracked.

## Benchmarks

When a change touches a hot path such as serialization, deep-copy, span creation, or logging, compare before/after results with `cd py && make bench` and `make bench-compare`. The [benchmarking skill](.agents/skills/sdk-benchmarking/SKILL.md) has the commands and the conventions for new modules in `py/benchmarks/benches/`.

## Build Notes

Build from `py/`:

```bash
cd py
make build
```

The build uses `pyproject.toml` with the setuptools backend. There is no `setup.py`.

`py/scripts/template-version.py` rewrites `py/src/braintrust/version.py` during the build, and `py/Makefile` restores it afterward with `git checkout`, so edits to `version.py` made while a build runs are lost.

## Publishing Notes

Releases run only through GitHub Actions, gated by the `publish` environment approval (`publish-dry-run` for dry runs). Stable releases start with the `Prepare Stable Python SDK Release` workflow, which opens a `release/py-sdk-v<version>` PR; after it merges, `Publish Python SDK` runs with the merge commit's full SHA and `release_type=stable`. Prereleases run `Publish Python SDK` with `release_type=prerelease` against a commit that already contains the prerelease version. `docs/publishing.md` has the full playbook.

Don't create or push release tags locally: for stable releases the publish workflow creates the `py-sdk-v<version>` tag and GitHub Release, and its validation checks that the tag doesn't already exist.

## Dependency Pinning

All nox session dependency pins are centralized in `py/pyproject.toml`:

- **`[dependency-groups]`** (PEP 735): base test deps, session-specific auxiliary deps (e.g. `test-litellm`, `test-langchain`), lint deps, build deps, and dev deps. These participate in `uv lock` and produce `py/uv.lock`.
- **`[tool.braintrust.matrix]`**: provider version matrix pins (e.g. `openai`, `anthropic`). Each provider has a `latest` key pinned to an explicit version and additional older version keys. The noxfile reads these at import time to derive the parametrized version tuples; its `LATEST` sentinel maps to the `latest` key, not a floating install.
- **`[tool.uv.conflicts]`**: declares which dependency groups cannot coexist in one resolution (e.g. groups pinning different `openai` versions).

A weekly GitHub Actions workflow (`.github/workflows/dependency-updates.yml`) bumps the `latest` pins, runs `uv lock --upgrade`, and opens a PR labeled `needs-cassette-rerecord` (provider SDK bumps) or `auto-merge-candidate` (infra-only bumps). The [dependency updates skill](.agents/skills/sdk-dependency-updates/SKILL.md) covers reviewing those PRs.

## Editing Guidelines

- Keep tests close to the code they cover.
- Reuse existing fixtures and cassette patterns; extend an existing cassette-backed test before adding a new one.
- If a change affects examples or integrations, update the nearest example or focused test.
- For CLI/devserver changes, consider whether wheel-mode behavior also needs coverage: CI runs the suite against source, and only `test_wheel` exercises the built wheel.
