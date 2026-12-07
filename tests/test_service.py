"""The HTTP service of ``trustmodel serve``, asked as a client asks it."""

import http.client
import io
import json
import signal
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator, Sequence
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any

import pytest
from conftest import Completions, Lake
from corpus import PRIMARY, QUESTION
from test_serve import Echo

from trustmodel.cli import main
from trustmodel.prompt import NO_ANSWER_EN, Source
from trustmodel.serve import Answerer, Generation, UpstreamError
from trustmodel.service import MAX_BODY, Service


class Failing(Echo):
    """A model whose server is down, or which breaks, depending on the question."""

    def generate(self, question: str, sources: Sequence[Source], max_new_tokens: int) -> Generation:
        if "upstream" in question:
            raise UpstreamError("http://vllm:8000/v1/chat/completions gave no answer")
        raise RuntimeError("a secret detail of the fault")


def call(
    url: str, body: Any = None, *, token: str | None = None, method: str | None = None
) -> tuple[int, dict[str, Any]]:
    data = None if body is None else body if isinstance(body, bytes) else json.dumps(body).encode()
    headers = {} if token is None else {"Authorization": f"Bearer {token}"}
    request = urllib.request.Request(url, data=data, headers=headers, method=method)  # noqa: S310
    try:
        with urllib.request.urlopen(request, timeout=60) as reply:  # noqa: S310
            return reply.status, json.loads(reply.read())
    except urllib.error.HTTPError as error:
        with error:
            return error.code, json.loads(error.read())


@pytest.fixture
def running(built_lake: Lake) -> Iterator[tuple[Service, Echo, io.StringIO]]:
    """A service on a free port with a model that echoes, and what it logs."""
    model, log = Echo(), io.StringIO()
    with Answerer(built_lake.index, model, max_new_tokens=20) as answerer:
        service = Service(answerer, port=0, log=log)
        thread = threading.Thread(target=service.serve_forever)
        thread.start()
        try:
            yield service, model, log
        finally:
            service.shutdown()
            thread.join()
            service.close()


def test_a_question_is_answered_with_its_trace_record(
    running: tuple[Service, Echo, io.StringIO],
) -> None:
    service, model, log = running
    status, health = call(f"{service.url}/health")
    assert (status, health["status"]) == (200, "ok")
    assert {key: health[key] for key in service.answerer.describe()} == service.answerer.describe()
    status, record = call(f"{service.url}/answer", {"question": QUESTION})
    assert status == 200
    assert set(record) == {"question", "retrieval", "generation", "answer", "seconds"}
    assert record["generation"] == {"prompt_tokens": 7, "output": "the registry [1]"}
    assert record["answer"]["citations"] == [{"n": 1, "source_uri": PRIMARY, "tier": "primary"}]
    assert len(record["retrieval"]["passages"]) == 4
    assert record["seconds"]["retrieval"] > 0
    assert record["seconds"]["generation"] >= 0
    request = {"question": QUESTION, "sources": 2, "min_tier": "primary", "max_new_tokens": 5}
    status, record = call(f"{service.url}/answer/?pretty=1", request)
    assert status == 200
    assert model.asked[-1] == (QUESTION, 2, 5)
    assert [passage["tier"] for passage in record["retrieval"]["passages"]] == ["primary"] * 2
    assert service.requests == 3
    # One JSON line a request, without the question.
    lines = [json.loads(line) for line in log.getvalue().splitlines()]
    assert [(line["method"], line["path"], line["status"]) for line in lines] == [
        ("GET", "/health", 200),
        ("POST", "/answer", 200),
        ("POST", "/answer/", 200),
    ]
    assert all(line["ms"] >= 0 for line in lines)
    assert QUESTION not in log.getvalue()


def test_a_request_is_counted_and_logged_before_its_reply_leaves(
    running: tuple[Service, Echo, io.StringIO], monkeypatch: pytest.MonkeyPatch
) -> None:
    # A client that has its reply reads the count and the log without waiting for the server.
    service, _, log = running
    seen: list[tuple[int, int]] = []
    send_response = BaseHTTPRequestHandler.send_response

    def recording(handler: BaseHTTPRequestHandler, code: int, message: str | None = None) -> None:
        seen.append((service.requests, len(log.getvalue().splitlines())))
        send_response(handler, code, message)

    monkeypatch.setattr(BaseHTTPRequestHandler, "send_response", recording)
    assert call(f"{service.url}/health")[0] == 200
    assert call(f"{service.url}/nope")[0] == 404
    assert seen == [(1, 1), (2, 2)]


def test_a_client_that_generates_itself_gets_the_passages_and_the_prompt(
    running: tuple[Service, Echo, io.StringIO],
) -> None:
    service, model, _ = running
    status, reply = call(f"{service.url}/retrieve", {"question": QUESTION, "sources": 3})
    assert status == 200
    assert reply["question"] == QUESTION
    assert [passage["n"] for passage in reply["retrieval"]["passages"]] == [1, 2, 3]
    assert reply["messages"] == [{"role": "user", "content": QUESTION}]
    assert reply["prompt"] == f"prompt: {QUESTION}"
    assert model.asked == []  # nothing was generated
    status, reply = call(f"{service.url}/retrieve", {"question": QUESTION, "max_new_tokens": 5})
    assert (status, reply) == (400, {"error": "unknown field: max_new_tokens"})


@pytest.mark.parametrize(
    ("body", "error"),
    [
        (b"{", "the body must be a JSON object"),
        (b"\xff", "the body must be a JSON object"),
        ([QUESTION], "the body must be a JSON object"),
        ({}, "question must be text"),
        ({"question": 5}, "question must be text"),
        ({"question": " "}, "a question must not be empty"),
        ({"question": "q", "k": 3, "top": 1}, "unknown field: k, top"),
        ({"question": "q", "sources": 0}, "sources must be a whole number from 1 to 16"),
        ({"question": "q", "sources": 17}, "sources must be a whole number from 1 to 16"),
        ({"question": "q", "sources": True}, "sources must be a whole number from 1 to 16"),
        ({"question": "q", "sources": "3"}, "sources must be a whole number from 1 to 16"),
        (
            {"question": "q", "max_new_tokens": 21},
            "max_new_tokens must be a whole number from 1 to 20",
        ),
        ({"question": "q", "min_tier": 1}, "min_tier must be text"),
        ({"question": "q", "min_tier": "gold"}, "min_tier must be one of primary, "),
    ],
)
def test_a_request_that_can_be_corrected_is_refused_with_the_reason(
    running: tuple[Service, Echo, io.StringIO], body: Any, error: str
) -> None:
    service, model, _ = running
    status, reply = call(f"{service.url}/answer", body)
    assert status == 400
    assert reply["error"].startswith(error)
    assert model.asked == []


def test_other_paths_methods_and_bodies_are_refused(
    running: tuple[Service, Echo, io.StringIO],
) -> None:
    service, _, log = running
    assert call(f"{service.url}/nope") == (404, {"error": "no such path: /nope"})
    assert call(service.url) == (404, {"error": "no such path: /"})
    assert call(f"{service.url}/answer") == (405, {"error": "/answer takes POST"})
    assert call(f"{service.url}/health", {}) == (405, {"error": "/health takes GET"})
    host, port = service.url.removeprefix("http://").split(":")

    def raw(*headers: tuple[str, str]) -> tuple[int, dict[str, Any], str | None]:
        connection = http.client.HTTPConnection(host, int(port), timeout=60)
        try:
            connection.putrequest("POST", "/answer")
            for name, value in headers:
                connection.putheader(name, value)
            connection.endheaders()
            reply = connection.getresponse()
            return reply.status, json.loads(reply.read()), reply.getheader("Connection")
        finally:
            connection.close()

    # A body that is not read ends the connection: what follows it is not a request.
    assert raw() == (411, {"error": "the request needs a Content-Length"}, "close")
    assert raw(("Content-Length", "many")) == (
        411,
        {"error": "the request needs a Content-Length"},
        "close",
    )
    too_long = raw(("Content-Length", str(MAX_BODY + 1)))
    assert too_long == (413, {"error": f"the body is over {MAX_BODY} bytes"}, "close")
    statuses = [json.loads(line)["status"] for line in log.getvalue().splitlines()]
    assert statuses == [404, 404, 405, 405, 411, 411, 413]


def test_a_connection_is_kept_for_the_next_request(
    running: tuple[Service, Echo, io.StringIO],
) -> None:
    service, _, _ = running
    host, port = service.url.removeprefix("http://").split(":")
    connection = http.client.HTTPConnection(host, int(port), timeout=60)
    try:
        for _ in range(2):
            connection.request("POST", "/answer", json.dumps({"question": QUESTION}))
            reply = connection.getresponse()
            assert reply.status == 200
            assert json.loads(reply.read())["question"] == QUESTION
    finally:
        connection.close()


def test_a_token_is_required_when_one_is_set(built_lake: Lake) -> None:
    with Answerer(built_lake.index, Echo()) as answerer:
        service = Service(answerer, port=0, token="s3cret")
        thread = threading.Thread(target=service.serve_forever)
        thread.start()
        try:
            question = {"question": QUESTION}
            required = (401, {"error": "a bearer token is required"})
            assert call(f"{service.url}/answer", question) == required
            assert call(f"{service.url}/answer", question, token="guess") == required
            assert call(f"{service.url}/retrieve", question, token="s3cre") == required
            assert call(f"{service.url}/answer", question, token="s3cret")[0] == 200
            # A probe without the token learns that the service is up, and nothing else.
            assert call(f"{service.url}/health") == (200, {"status": "ok"})
            assert "snapshot" in call(f"{service.url}/health", token="s3cret")[1]
        finally:
            service.shutdown()
            thread.join()
            service.close()
        # A header that is not ASCII is a wrong token, not a fault.
        assert service.respond("POST", "/answer", "Bearer 비밀", b"{}")[0] == 401


def test_a_fault_is_logged_and_kept_from_the_client(built_lake: Lake) -> None:
    log = io.StringIO()
    with Answerer(built_lake.index, Failing()) as answerer:
        service = Service(answerer, port=0, log=log)
        thread = threading.Thread(target=service.serve_forever)
        thread.start()
        try:
            status, reply = call(f"{service.url}/answer", {"question": "upstream is down"})
            assert status == 502
            assert reply == {"error": "http://vllm:8000/v1/chat/completions gave no answer"}
            status, reply = call(f"{service.url}/answer", {"question": "a fault"})
            assert (status, reply) == (500, {"error": "internal error"})
        finally:
            service.shutdown()
            thread.join()
            service.close()
    lines = [json.loads(line) for line in log.getvalue().splitlines()]
    assert [line.get("status") for line in lines] == [502, None, 500]
    assert "RuntimeError: a secret detail of the fault" in lines[1]["error"]
    # Without a log, nothing is written.
    quiet = Service(answerer, port=0)
    quiet._write({"status": 200})
    quiet.close()


def serve_once(
    monkeypatch: pytest.MonkeyPatch, requests: list[tuple[str, Any, str | None]], *, stop: bool
) -> list[tuple[int, dict[str, Any]]]:
    """Make ``serve_forever`` answer the given requests and return, or be told to stop."""
    forever = Service.serve_forever
    replies: list[tuple[int, dict[str, Any]]] = []

    def exchange(self: Service) -> None:
        thread = threading.Thread(target=forever, args=(self,))
        thread.start()
        try:
            for path, body, token in requests:
                replies.append(call(self.url + path, body, token=token))
        finally:
            self.shutdown()
            thread.join()
        if stop:
            signal.raise_signal(signal.SIGTERM)  # what a supervisor sends to end the service

    monkeypatch.setattr(Service, "serve_forever", exchange)
    return replies


def test_serve_answers_until_it_is_stopped(
    built_lake: Lake,
    base_model: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("TRUSTMODEL_TOKEN", "s3cret")
    asked = [("/answer", {"question": QUESTION}, "s3cret"), ("/answer", {"question": "q"}, None)]
    replies = serve_once(monkeypatch, asked, stop=True)
    before = signal.getsignal(signal.SIGTERM)
    argv = ["--lake", str(built_lake.root), "serve", built_lake.snapshot, "--port", "0"]
    argv += ["--base-model", str(base_model), "--max-new-tokens", "2", "--device", "cpu"]
    assert main(argv) == 0
    assert signal.getsignal(signal.SIGTERM) is before
    assert [status for status, _ in replies] == [200, 401]
    assert replies[0][1]["retrieval"]["passages"][0]["source_uri"] == PRIMARY
    started, stopped = (json.loads(line) for line in capsys.readouterr().out.splitlines())
    assert started["command"] == "serve"
    assert started["url"].startswith("http://127.0.0.1:")
    assert started["snapshot"] == built_lake.snapshot
    assert started["model"]["base_model"] == str(base_model)
    assert started["settings"] == {"sources": 4, "min_tier": None, "max_new_tokens": 2}
    assert (stopped["command"], stopped["requests"]) == ("serve", 2)
    assert stopped["duration_ms"] > 0


def test_serve_needs_no_lake_and_runs_in_any_thread(
    built_lake: Lake,
    base_model: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("TRUSTMODEL_TOKEN", raising=False)
    replies = serve_once(monkeypatch, [("/health", None, None)], stop=False)
    # An index directory is all of the lake a server holds; --lake names nothing here.
    argv = ["--lake", str(tmp_path / "none"), "serve", built_lake.snapshot, "--port", "0"]
    argv += ["--index", str(built_lake.index), "--base-model", str(base_model), "--device", "cpu"]
    codes: list[int] = []
    thread = threading.Thread(target=lambda: codes.append(main(argv)))
    thread.start()  # not the main thread: it serves without asking for signals
    thread.join()
    assert codes == [0]
    assert replies[0][1]["snapshot"] == built_lake.snapshot
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["requests"] == 1
    for extra, message in [
        (["--sources", "0"], "--sources and --max-new-tokens must be at least 1"),
        (["--api-model", "tiny"], "--api-model is only read with --api-url"),
        (["--api-url", "http://127.0.0.1:9/v1"], "--api-url needs --api-model"),
    ]:
        with pytest.raises(SystemExit):
            main([*argv, *extra])
        assert message in capsys.readouterr().err


def test_ask_generates_with_another_server(
    built_lake: Lake,
    base_model: Path,
    completions: Completions,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("TRUSTMODEL_API_KEY", "s3cret")
    questions = tmp_path / "questions.jsonl"
    questions.write_text(json.dumps({"question": QUESTION}), encoding="utf-8")
    out = tmp_path / "trace.json"
    argv = ["--lake", str(built_lake.root), "ask", built_lake.snapshot]
    argv += ["--questions", str(questions), "--output", str(out), "--base-model", str(base_model)]
    completions.reply({"choices": [{"text": "the registry [1]"}]})
    remote = ["--api-url", completions.url, "--api-model", "tiny", "--max-new-tokens", "9"]
    assert main([*argv, *remote]) == 0
    report = json.loads(capsys.readouterr().out)
    assert (report["api"], report["api_model"], report["cited"]) == (completions.url, "tiny", 1)
    [(path, headers, body)] = completions.requests
    assert path == "/v1/completions"  # the tiny model has no chat template
    assert headers["Authorization"] == "Bearer s3cret"
    assert (body["model"], body["max_tokens"], body["temperature"]) == ("tiny", 9, 0)
    document = json.loads(out.read_text(encoding="utf-8"))
    assert document["model"]["api_model"] == "tiny"
    assert document["questions"][0]["generation"]["output"] == "the registry [1]"
    assert "s3cret" not in out.read_text(encoding="utf-8")
    # Passages less similar than asked are dropped; with none left the model is not asked.
    assert main([*argv, *remote, "--min-cosine", "2"]) == 0
    assert json.loads(capsys.readouterr().out)["abstained"] == 1
    document = json.loads(out.read_text(encoding="utf-8"))
    assert document["settings"]["min_cosine"] == 2.0
    assert document["questions"][0]["generation"] == {"prompt_tokens": 0, "output": NO_ANSWER_EN}
    assert len(completions.requests) == 1
