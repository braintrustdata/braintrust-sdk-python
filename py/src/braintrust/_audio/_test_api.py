"""A local stand-in for Braintrust's API, for tests of what a real process delivers."""

import contextlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace


@contextlib.contextmanager
def braintrust_api(*, hang=None, seconds=60):
    """A local Braintrust that keeps logged rows, and holds back its answers on the path ``hang``."""
    seen = SimpleNamespace(rows=[], files=[], hanging=threading.Event(), env={})
    release = threading.Event()

    class Api(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.reply({})

        def do_PUT(self):
            seen.files.append(self.rfile.read(int(self.headers["Content-Length"])))
            self.reply({})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
            if self.path == hang:
                seen.hanging.set()
                release.wait(seconds)
            elif self.path == "/logs3":
                seen.rows.extend(body["rows"])
            url = f"http://127.0.0.1:{self.server.server_port}"
            organization = {"id": "org", "name": "org", "api_url": url, "proxy_url": url}
            self.reply({"org_info": [organization], "signedUrl": f"{url}/file", "headers": {}})

        def reply(self, value):
            data = json.dumps(value).encode()
            # The process can be gone already.
            with contextlib.suppress(OSError):
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

    with ThreadingHTTPServer(("127.0.0.1", 0), Api) as api:
        threading.Thread(target=api.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{api.server_port}"
        seen.env = {
            "BRAINTRUST_API_KEY": "test-key",
            "BRAINTRUST_API_URL": url,
            "BRAINTRUST_APP_URL": url,
            # The logger normally holds rows this long, so nothing else delivers them in time.
            "BRAINTRUST_FLUSH_DELAY_MS": "60000",
        }
        try:
            yield seen
        finally:
            release.set()
            api.shutdown()


def merged(rows, wanted):
    """The input, output, metadata and metrics logged for the one span with this name."""
    (span_id,) = {row["span_id"] for row in rows if (row.get("span_attributes") or {}).get("name") == wanted}
    span = {"input": {}, "metadata": {}, "metrics": {}}
    output = None
    for row in rows:
        if row["span_id"] == span_id:
            output = row.get("output", output)
            for field, logged in span.items():
                logged.update(row.get(field) or {})
    return SimpleNamespace(output=output, **span)
