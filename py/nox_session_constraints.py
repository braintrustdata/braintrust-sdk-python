"""Python and platform constraints shared by nox and its CI sharder."""

import re


CONSTRAINTS = {
    "test_audio_codecs": {"min_python": "3.12"},
    "test_audio_numpy": {
        # numpy 2.5 requires Python 3.12, and 1.26 has no wheels for 3.13.
        "versions": {"latest": {"min_python": "3.12"}, "not_latest": {"max_python_exclusive": "3.13"}},
    },
    "test_ai_sdk": {"min_python": "3.12"},
    # Python 3.15 gaps below are upstream packaging, not SDK code: dependencies
    # without cp315 wheels whose sdists cannot build yet (mostly PyO3 < 0.27
    # extensions such as fastuuid, ormsgpack, jiter 0.10, pydantic-core 2.41),
    # or packages that declare Requires-Python < 3.15. Drop each cap once the
    # session installs cleanly on 3.15.
    "test_litellm": {"versions": {"latest": {"min_python": "3.11", "max_python_exclusive": "3.15"}}},  # fastuuid
    "test_livekit_agents": {"max_python_exclusive": "3.15", "ci_platforms": ["linux"]},
    "test_pipecat": {"min_python": "3.11", "max_python_exclusive": "3.14"},
    "test_agentscope": {"versions": {"latest": {"min_python": "3.11"}}},
    "test_google_adk": {"versions": {"latest": {"min_python": "3.11"}}},  # google-adk 2.12 requires 3.11
    "test_google_genai": {"versions": {"latest": {"min_python": "3.11"}}},  # google-genai 2.34 requires 3.11
    "test_pydantic_ai_integration": {"versions": {"latest": {"min_python": "3.11"}}},
    "test_pydantic_ai_harness": {"min_python": "3.11"},
    "test_pydantic_ai_logfire": {"versions": {"latest": {"min_python": "3.11"}}},
    "test_pydantic_ai_wrap_openai": {"versions": {"latest": {"min_python": "3.11"}}},
    "test_dspy": {"versions": {"latest": {"min_python": "3.11", "max_python_exclusive": "3.15"}}},  # fastuuid
    "test_crewai": {"max_python_exclusive": "3.14"},
    "test_deepagents": {"min_python": "3.11", "max_python_exclusive": "3.15"},  # ormsgpack
    "test_transformers": {
        "max_python_exclusive": "3.15",  # sentencepiece
        # transformers 5.22 requires Python 3.11.
        "versions": {"latest": {"min_python": "3.11"}, "not_latest": {"max_python_exclusive": "3.13"}},
    },
    "test_harbor": {"min_python": "3.12", "max_python_exclusive": "3.15"},  # fastuuid
    "test_instructor": {"max_python_exclusive": "3.15"},  # jiter 0.10
    "test_langchain": {
        "max_python_exclusive": "3.15",  # ormsgpack
        "versions": {"latest": {"min_python": "3.11"}},  # langchain-core 1.8 requires 3.11
    },
    # Installs the langchain-core latest pin, which requires Python 3.11.
    "test_mcp_interop": {"min_python": "3.11"},
    # Windows CI intermittently fails downloading the Temporal test server from
    # temporal.download (request/response decoding errors). Keep CI coverage on
    # Linux, where the server binary is cached; local Windows runs remain available.
    "test_temporal": {
        "ci_platforms": ["linux"],
        "versions": {"latest": {"min_python": "3.11"}},  # temporalio 1.36 requires 3.11
    },
    "test_llamaindex": {"versions": {"latest": {"min_python": "3.11"}}},  # llama-index-core 0.14.26 requires 3.11
    "test_openrouter": {"versions": {"latest": {"max_python_exclusive": "3.15"}}},  # pydantic-core 2.41
    "test_openai_ddtrace": {"max_python_exclusive": "3.15"},  # ddtrace requires Python < 3.15
    # fastmcp 2.x depends on lupa, which has no cp315 wheels and does not build on Windows.
    # fastmcp/fastmcp-slim 4.2 require Python 3.11.
    "test_fastmcp": {
        "versions": {
            "latest": {"min_python": "3.11"},
            "not_latest_below": {"version": "3.0.0", "max_python_exclusive": "3.15"},
        }
    },
    "test_fastmcp_slim": {"versions": {"latest": {"min_python": "3.11"}}},
    "test_mcp": {"versions": {"latest": {"min_python": "3.11"}}},  # mcp 2.4 requires 3.11
    "test_typesafe": {"versions": {"latest": {"min_python": "3.11"}}},  # typesafe-sdk 0.7.6 requires 3.11
}


def _version_key(value: str) -> tuple[int, ...]:
    """Compare the numeric release versions used by this session matrix."""
    return tuple(int(component) for component in re.findall(r"\d+", value))


def _normalize_platform(operating_system: str) -> str:
    platform_name = operating_system.lower()
    if platform_name.startswith("windows"):
        return "windows"
    if platform_name.startswith(("ubuntu", "linux")):
        return "linux"
    if platform_name.startswith(("macos", "darwin")):
        return "darwin"
    return platform_name


def _session_rules(session_id: str) -> tuple[dict, list[dict]]:
    match = re.fullmatch(r"([^()]+)(?:\(([^()]*)\))?", session_id)
    if not match:
        return {}, []
    name, version = match.groups()
    constraint = CONSTRAINTS.get(name)
    if not constraint:
        return {}, []

    version_rules = constraint.get("versions", {})
    selected = []
    if version is not None:
        if version == "latest":
            selected.append(version_rules.get("latest", {}))
        else:
            selected.append(version_rules.get("not_latest", {}))
            threshold = version_rules.get("not_latest_below")
            if threshold and _version_key(version) < _version_key(threshold["version"]):
                selected.append(threshold)
    return constraint, selected


def incompatibility_reason(
    session_id: str,
    python_version: str,
    operating_system: str,
    *,
    check_ci_platforms: bool = False,
) -> str | None:
    """Return the declared reason a session is incompatible, if any."""
    python = _version_key(python_version)
    platform_name = _normalize_platform(operating_system)
    constraint, version_rules = _session_rules(session_id)
    for rule in [constraint, *version_rules]:
        if check_ci_platforms and "ci_platforms" in rule and platform_name not in rule["ci_platforms"]:
            return f"not supported on {operating_system}"
        if "min_python" in rule and python < _version_key(rule["min_python"]):
            return f"requires Python {rule['min_python']}+"
        if "max_python_exclusive" in rule and python >= _version_key(rule["max_python_exclusive"]):
            return f"does not support Python {rule['max_python_exclusive']}+"
        if "skip_from_python" in rule and python >= _version_key(rule["skip_from_python"]):
            return f"skips on Python {rule['skip_from_python']}+"
    return None


def session_is_compatible(
    session_id: str,
    python_version: str,
    operating_system: str,
    *,
    check_ci_platforms: bool = False,
) -> bool:
    """Return whether the requested nox session has work for this target."""
    return (
        incompatibility_reason(
            session_id,
            python_version,
            operating_system,
            check_ci_platforms=check_ci_platforms,
        )
        is None
    )
