"""Ask a running ``trustmodel serve`` from Python, with the standard library only.

    uv run trustmodel --lake lake serve <snapshot> --run runs/constitution --port 8000
    python examples/server/python/client.py http://127.0.0.1:8000 "대통령의 임기는 몇 년인가요?"

``ask`` is the whole client: one POST, the service's record as a dict, and an error that
says whether the request (``status`` 400), the service (500) or the server it generates
with (502) is at fault. The bearer token, when the service wants one, is read from the
environment variable TRUSTMODEL_TOKEN.
"""

import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any


class ServiceError(RuntimeError):
    """The service refused or failed a request; ``status`` is its HTTP status (0: no reply)."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def ask(
    url: str, question: str, *, token: str | None = None, timeout: float = 120.0, **settings: Any
) -> dict[str, Any]:
    """The service's record of a question; ``settings``: sources, min_tier, max_new_tokens."""
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"the address must start with http:// or https://: {url}")
    body = json.dumps({"question": question, **settings}, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(f"{url.rstrip('/')}/answer", data=body, headers=headers)  # noqa: S310
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:  # noqa: S310
            record: dict[str, Any] = json.loads(reply.read())
    except urllib.error.HTTPError as error:
        with error:
            raw = error.read()
        try:
            message = str(json.loads(raw)["error"])
        except (ValueError, KeyError, TypeError):  # not the service: a proxy in between
            message = raw[:200].decode("utf-8", "replace")
        raise ServiceError(error.code, message) from None
    except OSError as error:  # refused, unreachable or timed out
        raise ServiceError(0, f"{url} gave no answer: {error}") from None
    return record


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    for stream in (sys.stdout, sys.stderr):  # the answers are UTF-8 on every platform
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    url, questions = argv[0], argv[1:]
    token = os.environ.get("TRUSTMODEL_TOKEN") or None
    for question in questions:
        try:
            record = ask(url, question, token=token)
        except ServiceError as error:
            print(f"error {error.status}: {error}", file=sys.stderr)
            return 1
        print(f"Q: {question}")
        print(f"A: {record['generation']['output']}")
        for citation in record["answer"]["citations"]:
            print(f"   [{citation['n']}] {citation['source_uri']} ({citation['tier']})")
        if record["answer"]["abstained"]:
            print("   (the sources do not hold the answer)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
