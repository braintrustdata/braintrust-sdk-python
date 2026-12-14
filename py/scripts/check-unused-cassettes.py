#!/usr/bin/env python3
"""Find integration cassette files that no test loads.

``check-stale-cassettes.py`` catches whole version directories that fell out of
the matrix. This script catches individual files inside valid directories that
nothing reads any more: cassettes left behind by deleted or renamed tests, and
cassettes for tests that always skip at that version (e.g. a feature the old
SDK doesn't have).

It works from what tests actually open rather than from name matching. Tests
record every cassette they read when ``BRAINTRUST_CASSETTE_USAGE_DIR`` is set
(see ``src/braintrust/_test_cassette_usage.py``), and this script compares
those reads with the files on disk.

Tests also log when they skip. A skipped test may be the only reader of a
cassette on another platform or Python version, so unused files in a cassette
version directory whose sessions skipped anything are listed for review with
the skip reasons, but never deleted by ``--clean``.

Usage:
    # Run every nox session that reads the given integrations' cassettes
    # (all matrix versions, replay-only) and report unused files.
    python scripts/check-unused-cassettes.py run anthropic openai
    python scripts/check-unused-cassettes.py run --all
    python scripts/check-unused-cassettes.py run anthropic --clean

    # Report from usage logs collected elsewhere (e.g. merged CI artifacts).
    # Only meaningful when the logs cover every session that reads the
    # reported integrations' cassettes.
    python scripts/check-unused-cassettes.py report --usage-dir DIR [INTEGRATION ...]
"""

import argparse
import ast
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict


_PROJECT_DIR = pathlib.Path(__file__).resolve().parent.parent
_PACKAGE_DIR = _PROJECT_DIR / "src" / "braintrust"
_INTEGRATIONS_DIR = _PACKAGE_DIR / "integrations"
_NOXFILE = _PROJECT_DIR / "noxfile.py"

USAGE_DIR_ENV = "BRAINTRUST_CASSETTE_USAGE_DIR"


def integrations_with_cassettes() -> list[str]:
    return sorted(
        d.name
        for d in _INTEGRATIONS_DIR.iterdir()
        if d.is_dir() and d.name != "__pycache__" and (d / "cassettes").is_dir()
    )


def cassette_files(integrations: list[str]) -> set[str]:
    """Cassette files on disk, as POSIX paths relative to the braintrust package."""
    files = set()
    for name in integrations:
        for path in (_INTEGRATIONS_DIR / name / "cassettes").rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                files.add(path.relative_to(_PACKAGE_DIR).as_posix())
    return files


def load_usage(usage_dir: pathlib.Path) -> set[str]:
    used = set()
    for log in usage_dir.rglob("usage-*.txt"):
        used.update(line.strip() for line in log.read_text(encoding="utf-8").splitlines() if line.strip())
    return used


def load_skips(usage_dir: pathlib.Path) -> list[dict]:
    return [
        json.loads(line)
        for log in usage_dir.rglob("skips-*.jsonl")
        for line in log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _version_prefix(integration: str, version: str | None) -> str:
    return f"integrations/{integration}/cassettes/" + (f"{version}/" if version else "")


def skipped_prefixes(skips: list[dict], integrations: list[str]) -> dict[str, set[str]]:
    """Map cassette directory prefix -> skip reasons, attributing each skip by its test path.

    Skips from tests outside ``integrations/<name>/`` (e.g. btx specs) can't be
    attributed, so they mark that version's directory in every integration.
    """
    prefixes: dict[str, set[str]] = defaultdict(set)
    for skip in skips:
        parts = skip["path"].split("/")
        owners = [parts[1]] if parts[0] == "integrations" and len(parts) > 2 else integrations
        for name in owners:
            prefixes[_version_prefix(name, skip["version"])].add(skip["reason"])
    return dict(prefixes)


def prepare_usage_dir(usage_dir: pathlib.Path | None) -> pathlib.Path:
    """Return an absolute usage directory with no logs from earlier runs.

    Absolute because test processes resolve the env var from their own cwd
    (some sessions run from a temp dir). Emptied because stale reads would mark
    cassettes as used that the current tests no longer open.
    """
    usage_dir = (usage_dir or pathlib.Path(tempfile.mkdtemp(prefix="cassette-usage-"))).resolve()
    usage_dir.mkdir(parents=True, exist_ok=True)
    for stale in usage_dir.glob("session-*"):
        shutil.rmtree(stale)
    for stale in [*usage_dir.glob("usage-*.txt"), *usage_dir.glob("skips-*.jsonl")]:
        stale.unlink()
    return usage_dir


def find_unused(integrations: list[str], used: set[str]) -> list[str]:
    return sorted(cassette_files(integrations) - used)


def split_skipped(unused: list[str], skipped: dict[str, set[str]]) -> tuple[list[str], dict[str, list[str]]]:
    """Split unused files into (safe to delete, {skipped dir prefix: files kept for review})."""
    deletable = []
    kept: dict[str, list[str]] = defaultdict(list)
    for path in unused:
        prefix = next((p for p in sorted(skipped, key=len, reverse=True) if path.startswith(p)), None)
        if prefix is None:
            deletable.append(path)
        else:
            kept[prefix].append(path)
    return deletable, dict(kept)


def _render_test_path(node: ast.expr) -> str | None:
    """Render the test-path argument of ``_run_tests`` (a literal or f-string)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts = []
        for value in node.values:
            if isinstance(value, ast.Constant):
                parts.append(str(value.value))
            elif isinstance(value, ast.FormattedValue) and isinstance(value.value, ast.Name):
                if value.value.id != "INTEGRATION_DIR":
                    return None
                parts.append("braintrust/integrations")
            else:
                return None
        return "".join(parts)
    return None


def _test_path_nodes(node: ast.expr | None) -> list[ast.expr]:
    """Flatten a ``test_path``/``tests`` value: one path, or a list/tuple of paths."""
    if node is None:
        return []
    if isinstance(node, (ast.List, ast.Tuple)):
        return list(node.elts)
    return [node]


def sessions_by_integration(noxfile: pathlib.Path = _NOXFILE) -> dict[str, set[str]]:
    """Map integration directory -> nox session function names that read its cassettes.

    A session reads ``integrations/<name>/cassettes`` when it runs tests under
    ``integrations/<name>/`` (``_run_tests`` takes one path or a list of them),
    or when it passes ``<name>`` as an env value to
    ``_run_tests`` (the btx sessions select their provider's cassettes that way).
    Sessions are either functions that call ``_run_tests`` or spec dicts passed
    to ``_register_matrix_sessions`` (with ``tests`` and optional ``env`` keys).
    """
    known = set(integrations_with_cassettes())
    mapping: dict[str, set[str]] = defaultdict(set)

    def add(session: str, test_paths: list[ast.expr], env: ast.expr | None) -> None:
        prefix = "braintrust/integrations/"
        for node in test_paths:
            path = _render_test_path(node)
            if path and path.startswith(prefix):
                name = path[len(prefix) :].split("/")[0]
                if name in known:
                    mapping[name].add(session)
        if isinstance(env, ast.Dict):
            for value in env.values:
                if isinstance(value, ast.Constant) and value.value in known:
                    mapping[value.value].add(session)

    tree = ast.parse(noxfile.read_text())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            for call in ast.walk(node):
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "_run_tests":
                    keywords = {k.arg: k.value for k in call.keywords}
                    test_path = call.args[1] if len(call.args) > 1 else keywords.get("test_path")
                    add(node.name, _test_path_nodes(test_path), keywords.get("env"))
        elif (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "_register_matrix_sessions"
            and node.value.args
            and isinstance(node.value.args[0], ast.List)
        ):
            for spec in node.value.args[0].elts:
                if not isinstance(spec, ast.Dict):
                    continue
                fields = {k.value: v for k, v in zip(spec.keys, spec.values) if isinstance(k, ast.Constant)}
                name = fields.get("name")
                if not (isinstance(name, ast.Constant) and isinstance(name.value, str)):
                    continue
                add(name.value, _test_path_nodes(fields.get("tests")), fields.get("env"))
    return dict(mapping)


def _nox_command() -> list[str]:
    nox = shutil.which("nox")
    return [nox] if nox else [sys.executable, "-m", "nox"]


def run_sessions(
    integrations: list[str], usage_dir: pathlib.Path, reuse_venv: bool = False
) -> tuple[list[str], dict[str, list[str]], dict[str, set[str]]]:
    """Run every session that reads these integrations' cassettes.

    Returns (integrations that ran completely, {integration: [problem sessions]},
    {cassette dir prefix: skip reasons} for sessions that skipped tests).
    """
    mapping = sessions_by_integration()
    listing = json.loads(
        subprocess.run(
            [*_nox_command(), "-l", "--json"], cwd=_PROJECT_DIR, check=True, capture_output=True, text=True
        ).stdout
    )
    concrete: dict[str, list[str]] = defaultdict(list)
    versions: dict[str, str | None] = {}
    for entry in listing:
        concrete[entry["name"]].append(entry["session"])
        versions[entry["session"]] = entry.get("call_spec", {}).get("version")

    to_run: dict[str, list[str]] = {}
    incomplete: dict[str, list[str]] = {}
    for name in integrations:
        funcs = sorted(mapping.get(name, ()))
        if not funcs:
            incomplete[name] = ["no nox session found that runs these tests"]
            continue
        to_run[name] = [s for func in funcs for s in concrete.get(func, [])]

    sessions = sorted({s for group in to_run.values() for s in group})
    results: dict[str, str] = {}
    skipped: dict[str, set[str]] = defaultdict(set)
    for session in sessions:
        print(f"==> nox -s {session}", flush=True)
        # One directory per session so skips can be attributed to its cassette dirs.
        session_dir = usage_dir / f"session-{len(results):03d}"
        session_dir.mkdir()
        report_path = session_dir / "report.json"
        env = {**os.environ, USAGE_DIR_ENV: str(session_dir), "CI": "1"}
        proc = subprocess.run(
            [
                *_nox_command(),
                "-s",
                session,
                "--report",
                str(report_path),
                *(["--reuse-venv=yes"] if reuse_venv else []),
            ],
            cwd=_PROJECT_DIR,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            outcome = json.loads(report_path.read_text())["sessions"][0]["result"]
        except (OSError, ValueError, KeyError, IndexError):
            outcome = "success" if proc.returncode == 0 else "failed"
        results[session] = outcome
        print(f"    {outcome}", flush=True)
        if outcome == "failed":
            print("\n".join(f"    | {line}" for line in proc.stdout.splitlines()[-15:]), flush=True)
        reasons = {skip["reason"] for skip in load_skips(session_dir)}
        for name, group in to_run.items():
            if reasons and session in group:
                skipped[_version_prefix(name, versions.get(session))] |= reasons

    complete = []
    for name, group in to_run.items():
        problems = [f"{s} ({results[s]})" for s in group if results.get(s) != "success"]
        if problems:
            incomplete[name] = problems
        else:
            complete.append(name)
    return complete, incomplete, dict(skipped)


def _print_files(paths: list[str]) -> None:
    by_dir: dict[str, list[str]] = defaultdict(list)
    for path in paths:
        parent, _, filename = path.rpartition("/")
        by_dir[parent].append(filename)
    for parent in sorted(by_dir):
        print(f"  src/braintrust/{parent}/")
        for filename in by_dir[parent]:
            print(f"    {filename}")


def print_report(unused: list[str], skipped: dict[str, set[str]], clean: bool) -> bool:
    """Print (and with ``clean``, delete) unused files. Returns True if any are deletable."""
    deletable, kept = split_skipped(unused, skipped)
    if kept:
        count = sum(len(files) for files in kept.values())
        print(f"Kept {count} unread cassette file{'' if count == 1 else 's'} next to skipped tests (review by hand):")
        for prefix in sorted(kept):
            reasons = sorted(skipped[prefix])
            print(
                f"  src/braintrust/{prefix}  (skipped: {'; '.join(reasons[:3])}{'; ...' if len(reasons) > 3 else ''})"
            )
            for path in kept[prefix]:
                print(f"    {path[len(prefix) :]}")
        print()
    if not deletable:
        print("No unused cassette files found.")
        return False
    action = "Deleted" if clean else "Found"
    print(f"{action} {len(deletable)} unused cassette file{'' if len(deletable) == 1 else 's'}:")
    _print_files(deletable)
    if clean:
        for path in deletable:
            (_PACKAGE_DIR / path).unlink()
    else:
        print("\nRun with --clean to delete them.")
    return True


def _resolve_integrations(names: list[str]) -> list[str]:
    """Validate integration names; an empty list means all of them."""
    available = integrations_with_cassettes()
    if not names:
        return available
    unknown = sorted(set(names) - set(available))
    if unknown:
        sys.exit(f"No cassette directory for: {', '.join(unknown)}. Choose from: {', '.join(available)}")
    return sorted(set(names))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="Run the relevant nox sessions, then report")
    run_parser.add_argument("integrations", nargs="*", help="Integration directory names (e.g. anthropic)")
    run_parser.add_argument("--all", action="store_true", help="Check every integration with cassettes")
    run_parser.add_argument(
        "--usage-dir", type=pathlib.Path, help="Write usage logs here (cleared first) instead of a temp dir"
    )
    run_parser.add_argument("--clean", action="store_true", help="Delete unused cassette files")
    run_parser.add_argument(
        "--reuse-venv", action="store_true", help="Reuse existing nox virtualenvs instead of recreating them"
    )

    report_parser = sub.add_parser("report", help="Report from existing usage logs")
    report_parser.add_argument("integrations", nargs="*", help="Limit the report to these integrations")
    report_parser.add_argument("--usage-dir", type=pathlib.Path, required=True)
    report_parser.add_argument("--clean", action="store_true", help="Delete unused cassette files")

    args = parser.parse_args()

    if args.command == "run":
        if not args.integrations and not args.all:
            parser.error("pass integration names or --all")
        integrations = _resolve_integrations([] if args.all else args.integrations)
        usage_dir = prepare_usage_dir(args.usage_dir)
        complete, incomplete, skipped = run_sessions(integrations, usage_dir, reuse_venv=args.reuse_venv)
        print()
        if incomplete:
            print("Skipped these integrations because not every session that reads their cassettes succeeded:")
            for name, problems in sorted(incomplete.items()):
                print(f"  {name}: {', '.join(problems)}")
            print()
        found = print_report(find_unused(complete, load_usage(usage_dir)), skipped, args.clean)
        sys.exit(1 if found or incomplete else 0)

    integrations = _resolve_integrations(args.integrations)
    used = load_usage(args.usage_dir)
    if not used:
        sys.exit(f"No usage recorded in {args.usage_dir}. Run tests with {USAGE_DIR_ENV}={args.usage_dir} first.")
    skipped = skipped_prefixes(load_skips(args.usage_dir), integrations)
    found = print_report(find_unused(integrations, used), skipped, args.clean)
    sys.exit(1 if found else 0)


if __name__ == "__main__":
    main()
