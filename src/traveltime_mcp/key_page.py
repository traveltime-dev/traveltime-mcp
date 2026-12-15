"""The page a user enters their TravelTime keys on, for a client that can't pass
them to the server: a Codex plugin can't set its server's environment.

The page is served once, on this machine only, at an unguessable URL the client
opens for the user (MCP URL elicitation), so the keys never pass through the
client or the model. They are saved to `config.CREDENTIALS_PATH`.
"""

from __future__ import annotations

import html
import json
import os
import secrets
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs

import anyio
from mcp.server.mcpserver import Context

from traveltime_mcp import config

MESSAGE = (
    "Enter your TravelTime Application ID and API key, from "
    "account.traveltime.com, to use the TravelTime tools."
)

_STYLE = "font: 16px system-ui, sans-serif; max-width: 28rem; margin: 4rem auto; line-height: 1.5"
FORM = f"""<!doctype html><meta charset="utf-8"><title>TravelTime keys</title>
<body style="{_STYLE}"><h1>TravelTime keys</h1>
<p>From your account at <a href="https://account.traveltime.com">account.traveltime.com</a>.
They are saved on this computer only, readable by you alone.</p>
<form method="post">
<p><label>Application ID<br><input name="app_id" required size="40"></label></p>
<p><label>API key<br><input name="api_key" type="password" required size="40"></label></p>
<p><button>Save</button></p></form>"""
FAILED = f"""<!doctype html><meta charset="utf-8"><title>TravelTime keys not saved</title>
<body style="{_STYLE}"><h1>Not saved</h1><p>The keys couldn't be saved on this computer:
{{error}}</p>"""
SAVED = f"""<!doctype html><meta charset="utf-8"><title>TravelTime keys saved</title>
<body style="{_STYLE}"><h1>Saved</h1><p>Close this tab and go back to your chat.</p>"""


def can_open_links(context: Context) -> bool:
    """Whether the client can send its user to a URL the server names. A
    2026-07-28 connection takes no request from the server mid-call."""
    caps = context.session.client_capabilities
    return bool(
        context.session.can_send_request and caps and caps.elicitation and caps.elicitation.url is not None
    )


def save(app_id: str, api_key: str) -> None:
    path = config.CREDENTIALS_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    # mkstemp makes the file 0600; the rename swaps it in whole.
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump({"app_id": app_id, "api_key": api_key}, file)
        os.replace(tmp, path)
    except OSError:
        os.unlink(tmp)
        raise


async def ask(context: Context) -> bool:
    """Sends the user to the key page and waits for the form; True once the
    keys are saved."""
    token = secrets.token_urlsafe(24)
    saved = threading.Event()

    class Page(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self._reply(FORM if self.path == f"/{token}" else None)

        def do_POST(self) -> None:
            # Read first: closing on an unread body resets the connection on macOS.
            # A form is a few hundred bytes; the cap bounds what a tokenless caller costs.
            try:
                length = max(0, min(int(self.headers.get("Content-Length", 0)), 1 << 16))
            except ValueError:
                length = 0
            body = self.rfile.read(length).decode(errors="replace")
            if self.path != f"/{token}":
                return self._reply(None)
            form = {name: values[0].strip() for name, values in parse_qs(body).items()}
            if not (form.get("app_id") and form.get("api_key")):
                return self._reply(FORM)
            try:
                save(form["app_id"], form["api_key"])
            except OSError as exc:
                return self._reply(FAILED.format(error=html.escape(str(exc))))
            self._reply(SAVED)
            saved.set()

        def _reply(self, page: str | None) -> None:
            self.send_response(200 if page else 404)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            if page:
                self.wfile.write(page.encode())

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Page)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/{token}"
        if (await context.elicit_url(MESSAGE, url, token)).action != "accept":
            return False
        # Ten minutes for the form once the user has opened the link, checked
        # often enough that a cancelled call stops waiting at once.
        with anyio.move_on_after(600):
            while not saved.is_set():
                await anyio.sleep(0.25)
        if not saved.is_set():
            return False
        await context.session.send_elicit_complete(token)
        return True
    finally:
        server.shutdown()
        server.server_close()
