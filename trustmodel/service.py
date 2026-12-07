"""An HTTP service around an ``Answerer``: what ``trustmodel serve`` runs.

    GET  /health     what answers: the snapshot, its index, the model and the settings
    POST /answer     {"question": ...} -> the question's trace record, and the seconds
                     retrieval and generation took
    POST /retrieve   {"question": ...} -> the passages and the prompt, as chat messages and
                     as text, for a client that generates itself (to stream the answer)

A request may also set ``sources`` (1 to 16), ``min_tier`` and, for /answer,
``max_new_tokens`` (up to the service's own setting, which is the ceiling). A field the
service does not know is refused, so a misspelt one is not silently ignored.

Every reply is JSON. An error is ``{"error": ...}``: 400 for a request the client can
correct, 401 without the bearer token when one is set, 404 and 405 for another path or
method, 411 and 413 for a body without a length or over 64 KiB, 502 when the server that
generates did not answer, 500 for a fault, whose traceback goes to the log and not to the
client.

This is the standard library's threading server: one thread per connection, no TLS. Run
it next to the application that calls it or behind a gateway, and listen on another
address than 127.0.0.1 only where the network is trusted or a token is set. Each request
is logged as one JSON line (path, status, milliseconds), never with its question.
"""

import hmac
import json
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import IO, Any

from trustmodel import ask
from trustmodel.errors import InputError
from trustmodel.serve import Answerer, UpstreamError

MAX_BODY = 64 * 1024
MAX_SOURCES = 16
ROUTES = {"/health": "GET", "/answer": "POST", "/retrieve": "POST"}
_FIELDS = {"/answer": {"question", "sources", "min_tier", "max_new_tokens"}}
_FIELDS["/retrieve"] = _FIELDS["/answer"] - {"max_new_tokens"}


def _number(request: dict[str, Any], field: str, highest: int) -> int | None:
    value = request.get(field)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= highest:
        raise InputError(f"{field} must be a whole number from 1 to {highest}")
    return value


class Service:
    """The service, listening from the moment it is made; ``url`` is where."""

    def __init__(
        self,
        answerer: Answerer,
        host: str = "127.0.0.1",
        port: int = 8000,
        *,
        token: str | None = None,
        log: IO[str] | None = None,
    ) -> None:
        self.answerer = answerer
        self.requests = 0
        self._token = token
        self._log = log
        self._lock = threading.Lock()
        service = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            timeout = 30  # seconds a connection may stay silent

            def do_GET(self) -> None:
                service._handle(self, b"")

            def do_POST(self) -> None:
                try:
                    length = int(self.headers.get("Content-Length", ""))
                except ValueError:
                    length = -1
                if length < 0:
                    service._handle(self, b"", (411, "the request needs a Content-Length"))
                elif length > MAX_BODY:
                    service._handle(self, b"", (413, f"the body is over {MAX_BODY} bytes"))
                else:
                    service._handle(self, self.rfile.read(length))

            def log_message(self, format: str, *args: Any) -> None:
                pass  # requests are logged by the service, as JSON

        self._server = ThreadingHTTPServer((host, port), Handler)
        self._server.daemon_threads = True
        self.url = "http://{}:{}".format(*self._server.server_address[:2])

    def serve_forever(self) -> None:
        self._server.serve_forever()

    def shutdown(self) -> None:
        """Stop ``serve_forever``, from another thread."""
        self._server.shutdown()

    def close(self) -> None:
        self._server.server_close()

    def respond(
        self, method: str, path: str, authorization: str | None, body: bytes
    ) -> tuple[int, dict[str, Any]]:
        """The status and the document of a reply."""
        route = path.split("?", 1)[0].rstrip("/") or "/"
        if route not in ROUTES:
            return 404, {"error": f"no such path: {route}"}
        if method != ROUTES[route]:
            return 405, {"error": f"{route} takes {ROUTES[route]}"}
        allowed = self._token is None or hmac.compare_digest(
            (authorization or "").encode(), f"Bearer {self._token}".encode()
        )
        if route == "/health":
            # A probe without the token learns that the service is up, and nothing else.
            return 200, {"status": "ok", **(self.answerer.describe() if allowed else {})}
        if not allowed:
            return 401, {"error": "a bearer token is required"}
        try:
            return 200, self._answer(route, body)
        except InputError as error:
            return 400, {"error": str(error)}
        except UpstreamError as error:
            return 502, {"error": str(error)}

    def _answer(self, route: str, body: bytes) -> dict[str, Any]:
        try:
            request = json.loads(body)
        except ValueError:
            raise InputError("the body must be a JSON object") from None
        if not isinstance(request, dict):
            raise InputError("the body must be a JSON object")
        unknown = sorted(set(request) - _FIELDS[route])
        if unknown:
            raise InputError(f"unknown field: {', '.join(unknown)}")
        question = request.get("question")
        if not isinstance(question, str):
            raise InputError("question must be text")
        min_tier = request.get("min_tier")
        if min_tier is not None and not isinstance(min_tier, str):
            raise InputError("min_tier must be text")
        sources = _number(request, "sources", MAX_SOURCES)
        answerer = self.answerer
        if route == "/answer":
            limit = _number(request, "max_new_tokens", answerer.max_new_tokens)
            answered = answerer.answer(
                question, sources=sources, min_tier=min_tier, max_new_tokens=limit
            )
            seconds = {
                "retrieval": round(answered.retrieval_seconds, 4),
                "generation": round(answered.generation_seconds, 4),
            }
            return {**answered.record, "seconds": seconds}
        [found] = answerer.retrieve([question], sources=sources, min_tier=min_tier)
        conversation, text = answerer.model.conversation(question, ask.sources(found))
        return {
            "question": question,
            "retrieval": {"passages": ask.passages(found)},
            "messages": conversation,
            "prompt": text,
        }

    def _handle(
        self,
        handler: BaseHTTPRequestHandler,
        body: bytes,
        refused: tuple[int, str] | None = None,
    ) -> None:
        """Reply to a request and log it; ``refused`` is a body that was not read, and why."""
        started = time.perf_counter()
        if refused is not None:
            status, document = refused[0], {"error": refused[1]}
        else:
            try:
                status, document = self.respond(
                    handler.command, handler.path, handler.headers.get("Authorization"), body
                )
            except Exception:
                status, document = 500, {"error": "internal error"}
                self._write({"error": traceback.format_exc()})
        data = json.dumps(document, ensure_ascii=False).encode("utf-8")
        # Counted and logged before the reply leaves: a client holding its reply finds the
        # request in both, instead of racing the thread that answered it.
        with self._lock:
            self.requests += 1
        route = handler.path.split("?", 1)[0]
        milliseconds = round((time.perf_counter() - started) * 1000, 1)
        self._write(
            {"method": handler.command, "path": route, "status": status, "ms": milliseconds}
        )
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json; charset=utf-8")
        handler.send_header("Content-Length", str(len(data)))
        if status in (411, 413):
            # The body was not read: what follows on this connection is not a request.
            handler.send_header("Connection", "close")
            handler.close_connection = True
        handler.end_headers()
        handler.wfile.write(data)

    def _write(self, line: dict[str, Any]) -> None:
        if self._log is not None:
            with self._lock:
                print(json.dumps(line, ensure_ascii=False), file=self._log, flush=True)
