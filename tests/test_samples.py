"""The constitution sample: its data holds what it claims, and its scripts work offline."""

import json
import subprocess
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from trustpipe.archive.warc import capture_from_record, iter_records, open_archive
from trustpipe.lake.schema import Acquisition

from trustmodel.raft import QAPair, parse_qa

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "constitution"
STATUTE = "https://www.law.go.kr/%EB%B2%95%EB%A0%B9/%EB%8C%80%ED%95%9C%EB%AF%BC%EA%B5%AD%ED%97%8C%EB%B2%95"


def script(name: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SAMPLE / name), *args], capture_output=True, text=True, check=False
    )


def prepare(lake: Path, *args: str) -> dict[str, Any]:
    done = script("prepare.py", str(lake), *args)
    assert done.returncode == 0, done.stderr
    report: dict[str, Any] = json.loads(done.stdout)
    return report


@pytest.fixture(scope="module")
def articles(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, str]]:
    work = tmp_path_factory.mktemp("sample")
    report = prepare(work / "lake", "--articles", str(work / "articles.jsonl"))
    assert (report["documents"], report["rejects"], report["chunks"]) == (131, 0, 131)
    lines = (work / "articles.jsonl").read_text(encoding="utf-8").splitlines()
    return {row["name"]: row for row in map(json.loads, lines)}


def test_the_preamble_and_every_article_are_documents(articles: dict[str, dict[str, str]]) -> None:
    assert list(articles) == ["전문", *(f"제{n}조" for n in range(1, 131))]
    assert articles["전문"]["source_uri"] == STATUTE
    assert articles["전문"]["text"].endswith("\n1987년 10월 29일")
    article = articles["제70조"]
    assert article["source_uri"] == f"{STATUTE}/%EC%A0%9C70%EC%A1%B0"
    assert article["text"] == "제70조 대통령의 임기는 5년으로 하며, 중임할 수 없다."
    assert articles["제1조"]["text"].split("\n") == [
        "제1조 ①대한민국은 민주공화국이다.",
        "②대한민국의 주권은 국민에게 있고, 모든 권력은 국민으로부터 나온다.",
    ]


def questions(name: str) -> list[QAPair]:
    return parse_qa((SAMPLE / name).read_text(encoding="utf-8"), name)


@pytest.mark.parametrize(("name", "count"), [("questions.jsonl", 30), ("train.jsonl", 99)])
def test_every_answer_is_in_its_evidence_and_the_evidence_in_its_article(
    articles: dict[str, dict[str, str]], name: str, count: int
) -> None:
    pairs = questions(name)
    assert len(pairs) == len({pair.question for pair in pairs}) == count
    by_uri = {row["source_uri"]: row["text"] for row in articles.values()}
    for pair in pairs:
        assert pair.evidence is not None
        assert pair.evidence in by_uri[pair.source_uri], pair.question
        assert pair.answer in pair.evidence, pair.question


def test_the_held_out_questions_are_about_articles_no_training_question_is_about() -> None:
    held_out, training = questions("questions.jsonl"), questions("train.jsonl")
    trained_on = {pair.source_uri for pair in training}
    assert len(trained_on) == len(training)  # one question an article
    assert not trained_on & {pair.source_uri for pair in held_out}
    assert not {pair.question for pair in training} & {pair.question for pair in held_out}
    # No held-out answer can be copied from the evidence a training question quotes.
    quoted = {pair.evidence for pair in training}
    assert not quoted & {pair.evidence for pair in held_out}


@pytest.fixture
def server() -> Iterator[tuple[str, dict[str, bytes]]]:
    """A local web server that answers every path with the page set in the returned dict."""
    page: dict[str, bytes] = {}

    class Page(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/html;charset=UTF-8")
            self.end_headers()
            self.wfile.write(page["body"])

        def log_message(self, *args: Any) -> None:
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Page)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/lsInfoR.do", page
    httpd.shutdown()
    httpd.server_close()


def test_a_fetched_page_is_recorded_and_cut_into_articles(
    server: tuple[str, dict[str, bytes]], tmp_path: Path
) -> None:
    url, page = server
    with open_archive(SAMPLE / "constitution.warc.gz") as stream:
        [record] = list(iter_records(stream))
    page["body"] = capture_from_record(record, Acquisition.HTTP_FETCH).raw
    warc = tmp_path / "copy.warc.gz"
    fetched = script("fetch.py", "--url", url, "--output", str(warc))
    assert fetched.returncode == 0, fetched.stderr
    assert "200 text/html;charset=UTF-8" in fetched.stdout
    assert prepare(tmp_path / "lake", "--warc", str(warc))["documents"] == 131
    page["body"] = b"<html><body><p>not the constitution</p></body></html>"
    assert script("fetch.py", "--url", url, "--output", str(warc)).returncode == 0
    refused = script("prepare.py", str(tmp_path / "other"), "--warc", str(warc))
    assert refused.returncode != 0
    assert "does not hold the preamble and articles 1 to 130" in refused.stderr
