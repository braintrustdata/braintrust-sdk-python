from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from ..logger import BraintrustState


BRAINTRUST_AUTH_TOKEN_HEADER = "x-bt-auth-token"
BRAINTRUST_ORG_NAME_HEADER = "x-bt-org-name"
BRAINTRUST_PROJECT_ID_HEADER = "x-bt-project-id"


@dataclass
class RequestContext:
    token: str | None
    org_name: str | None
    project_id: str | None
    state: BraintrustState | None


def parse_braintrust_auth_header(headers: dict[str, str]) -> str | None:
    """Parse the authorization token from headers."""
    # Check x-bt-auth-token first
    token = headers.get(BRAINTRUST_AUTH_TOKEN_HEADER)
    if token:
        return token

    # Check Authorization header
    auth_header = headers.get("authorization")
    if auth_header:
        # Handle Bearer token format
        if auth_header.lower().startswith("bearer "):
            return auth_header[7:]  # Remove "Bearer " prefix
        return auth_header

    return None


class AuthorizationMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        try:
            # Create context
            ctx = RequestContext(
                token=None,
                org_name=request.headers.get(BRAINTRUST_ORG_NAME_HEADER),
                project_id=request.headers.get(BRAINTRUST_PROJECT_ID_HEADER),
                state=None,
            )

            # Extract token from headers
            if "authorization" in request.headers or BRAINTRUST_AUTH_TOKEN_HEADER in request.headers:
                token_text = parse_braintrust_auth_header(dict(request.headers))
                if not token_text:
                    return JSONResponse({"error": "Invalid authorization token format"}, status_code=400)

                # Handle "null" token
                if token_text.lower() != "null":
                    ctx.token = token_text

            # Attach context to request state
            request.state.ctx = ctx

            # Proceed to next middleware/handler
            response = await call_next(request)
            return response

        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)
