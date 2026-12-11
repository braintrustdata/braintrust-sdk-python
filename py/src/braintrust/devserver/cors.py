import os
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import urlsplit

from ..env import resolve_app_url


# CORS configuration
ALLOWED_ORIGINS = frozenset(
    {
        "https://www.braintrust.dev",
        "https://www.braintrustdata.com",
    }
)
PREVIEW_HOST_SUFFIX = ".preview.braintrust.dev"

ALLOWED_HEADERS = [
    "Content-Type",
    "X-Amz-Date",
    "Authorization",
    "X-Api-Key",
    "X-Amz-Security-Token",
    "x-bt-auth-token",
    "x-bt-parent",
    "x-bt-org-name",
    "x-bt-project-id",
    "x-bt-stream-fmt",
    "x-bt-use-cache",
    "x-bt-use-gateway",
    "x-stainless-os",
    "x-stainless-lang",
    "x-stainless-package-version",
    "x-stainless-runtime",
    "x-stainless-runtime-version",
    "x-stainless-arch",
]

EXPOSED_HEADERS = [
    "x-bt-cursor",
    "x-bt-found-existing-experiment",
    "x-bt-span-id",
    "x-bt-span-export",
]


_DEFAULT_PORTS = {"http": 80, "https": 443}


def url_origin(url: str | None) -> str | None:
    """Return the browser-style origin (`scheme://host[:port]`) of a URL, or None if it has none.

    Drops credentials, path, query, fragment, and the scheme's default port, and
    lowercases the scheme and host, matching how browsers serialize Origin.
    """
    if not url:
        return None
    try:
        parsed = urlsplit(url.strip())
        port = parsed.port
    except ValueError:
        return None
    scheme = parsed.scheme.lower()
    host = parsed.hostname
    if scheme not in _DEFAULT_PORTS or not host:
        return None
    if ":" in host:
        host = f"[{host}]"
    if port is None or port == _DEFAULT_PORTS[scheme]:
        return f"{scheme}://{host}"
    return f"{scheme}://{host}:{port}"


def check_origin(origin: str, app_url: str | None = None) -> bool:
    """Check if the origin is allowed.

    Besides the built-in origins, this allows the origins of WHITELISTED_ORIGIN and
    of the app URL the devserver logs in against: `app_url` if given, otherwise
    BRAINTRUST_APP_URL. Configured URLs are reduced to their origin, so a trailing
    slash, path, or default port still matches what the browser sends.
    """
    if origin in ALLOWED_ORIGINS:
        return True

    if not origin.isascii() or not origin.isprintable() or any(char in origin for char in " %\\<>^|,"):
        return False

    try:
        parsed = urlsplit(origin)
        port = parsed.port
    except ValueError:
        return False

    host = parsed.hostname
    if parsed.scheme not in ("http", "https") or not host or parsed.username is not None:
        return False

    if origin != f"{parsed.scheme}://{parsed.netloc}" or parsed.netloc.endswith(":"):
        return False

    if parsed.scheme == "https" and port is None and not host.startswith(".") and host.endswith(PREVIEW_HOST_SUFFIX):
        return True

    configured = {url_origin(os.getenv("WHITELISTED_ORIGIN")), url_origin(resolve_app_url(app_url))}
    return origin in configured - {None}


def create_cors_middleware(app_url: str | None = None) -> type:
    """Create a Starlette CORS middleware class."""

    class CORSMiddleware:
        def __init__(self, app: Any) -> None:
            self.app = app

        async def __call__(
            self,
            scope: dict[str, Any],
            receive: Callable[[], Awaitable[dict[str, Any]]],
            send: Callable[[dict[str, Any]], Awaitable[None]],
        ) -> None:
            if scope["type"] != "http":
                await self.app(scope, receive, send)
                return

            request_headers = scope["headers"]
            origins = [value for name, value in request_headers if name == b"origin"]
            origin = origins[0] if len(origins) == 1 else b""
            allow_origin = bool(origin) and check_origin(origin.decode("latin-1"), app_url)

            async def send_with_cors(message: dict[str, Any]) -> None:
                if allow_origin and message["type"] == "http.response.start":
                    headers = dict(message.get("headers", []))
                    headers[b"access-control-allow-origin"] = origin
                    headers[b"access-control-allow-methods"] = b"GET, POST, PUT, DELETE, OPTIONS, PATCH"
                    headers[b"access-control-allow-headers"] = ", ".join(ALLOWED_HEADERS).encode()
                    headers[b"access-control-expose-headers"] = ", ".join(EXPOSED_HEADERS).encode()
                    headers[b"access-control-allow-credentials"] = b"true"
                    headers[b"access-control-max-age"] = b"86400"
                    if dict(request_headers).get(b"access-control-request-private-network"):
                        headers[b"access-control-allow-private-network"] = b"true"
                    message["headers"] = list(headers.items())
                await send(message)

            if scope["method"] == "OPTIONS":
                await send_with_cors({"type": "http.response.start", "status": 200, "headers": []})
                await send({"type": "http.response.body", "body": b""})
                return

            await self.app(scope, receive, send_with_cors)

    return CORSMiddleware
