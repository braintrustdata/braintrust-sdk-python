"""Transport policy for the Simulation API's single-attempt writes and event stream."""

import os
import ssl
from urllib.parse import urlsplit

import requests
from requests.utils import DEFAULT_CA_BUNDLE_PATH, get_netrc_auth, select_proxy

from .api._transport import HTTPConnection, _BraintrustSession
from .util import _urljoin


def check_bearer_route(url):
    if get_netrc_auth(url):
        raise ValueError(
            "A netrc entry matches the SDK endpoint and can replace bearer authentication. Exclude this host from NETRC."
        )


class SimulationHTTPConnection(HTTPConnection):
    """Own a zero-retry session. Snapshot the selected route before issuing a write."""

    def __init__(self, source: HTTPConnection, path: str, *, observe: bool):
        if not source.token:
            raise ValueError("Missing authenticated API token")
        url = _urljoin(source.base_url, path)
        endpoint = urlsplit(url)
        if endpoint.scheme not in ("http", "https") or not endpoint.hostname or endpoint.username is not None:
            raise ValueError("Expected an HTTP(S) API endpoint without embedded credentials")
        session = source.session
        if (
            type(session) not in (requests.Session, _BraintrustSession)
            or session.auth
            or any(session.hooks.values())
            or session.params
        ):
            raise ValueError(
                "Simulation needs a bearer-only SDK session without custom hooks, default query parameters, or session authentication"
            )
        if session.trust_env:
            check_bearer_route(url)
        selected = session.get_adapter(url)
        # The acknowledged ID is unknown until launch. A path-specific adapter for
        # its events, cancel or recovery route also cannot safely be transplanted.
        descendants = url.lower() + "/"
        if selected is not source._sdk_adapter or (
            observe
            and any(k.lower().startswith(descendants) and v is not selected for k, v in session.adapters.items())
        ):
            raise ValueError(
                "A custom HTTP adapter covers a simulation route. Use the SDK default adapter for that route."
            )
        settings = session.merge_environment_settings(url, {}, None, None, None)
        proxy = select_proxy(url, settings["proxies"])
        self.stream_ssl: ssl.SSLContext | bool = True
        if proxy:
            try:
                address = urlsplit(proxy)
                valid_proxy = address.hostname and address.scheme in ("http", "https") and address.port != 0
            except ValueError:
                valid_proxy = False
            if not valid_proxy:
                raise ValueError("Configure a valid HTTP(S) proxy URL for the simulation API route")
        if observe and proxy and urlsplit(proxy).scheme != "http":
            raise ValueError(
                "Event observation supports an HTTP forward proxy. Configure an HTTP proxy or bypass it for the API endpoint."
            )
        if observe and endpoint.scheme == "https":
            verify = settings["verify"]
            if not verify or settings["cert"]:
                raise ValueError(
                    "Event observation requires verified TLS without a client certificate. Use a verified API route."
                )
            ca = DEFAULT_CA_BUNDLE_PATH if verify is True else verify
            try:
                self.stream_ssl = (
                    ssl.create_default_context(capath=ca)
                    if os.path.isdir(ca)
                    else ssl.create_default_context(cafile=ca)
                )
            except (ValueError, OSError):
                raise ValueError("Cannot load the configured CA bundle for simulation observation") from None

        super().__init__(source.base_url)
        self.session.trust_env = False
        self.session.headers.update(session.headers)
        self.session.cookies = session.cookies.copy()
        self.session.proxies = {endpoint.scheme: proxy} if proxy else {}
        self.session.verify = settings["verify"]
        self.session.cert = settings["cert"]
        self.stream_proxy = proxy
        self.set_token(source.token)
