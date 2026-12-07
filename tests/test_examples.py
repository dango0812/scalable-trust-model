"""The examples are what they say they are.

The server examples run as their README says: in process, over HTTP, behind Node. The
script of the sample fine-tunes trains, scores and traces, and every sample directory
holds the records of one run, with the figures its README states.
"""

import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from conftest import Completions, Lake
from corpus import PRIMARY, QUESTION
from test_serve import Echo

from trustmodel.cli import main
from trustmodel.evaluate import load as load_model
from trustmodel.serve import Answerer
from trustmodel.service import Service

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
SERVER = EXAMPLES / "server"
SAMPLE = EXAMPLES.parent / "samples" / "constitution"
# A sample fine-tune is a directory of examples/ with the manifest of a training run.
RUNS = sorted(path.parent for path in EXAMPLES.glob("*/train_manifest.json"))
RECORDS = ["eval-base.json", "eval-tuned.json", "trace.json", "train_log.jsonl"]
RECORDS.append("train_manifest.json")
SH = shutil.which("sh")


def example(name: str) -> ModuleType:
    """A Python example, imported from its file as a script of an application would be."""
    spec = importlib.util.spec_from_file_location(name, SERVER / "python" / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def service(built_lake: Lake) -> Iterator[Service]:
    """`trustmodel serve` with a model that echoes, wanting the token "s3cret"."""
    with Answerer(built_lake.index, Echo(), max_new_tokens=20) as answerer:
        running = Service(answerer, port=0, token="s3cret")
        thread = threading.Thread(target=running.serve_forever)
        thread.start()
        try:
            yield running
        finally:
            running.shutdown()
            thread.join()
            running.close()


def test_an_application_answers_in_process(
    built_lake: Lake, base_model: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    embed = example("embed")
    settings = {"base_model": str(base_model), "device": "cpu", "max_new_tokens": 2}
    with embed.open_answerer(built_lake.index, **settings) as answerer:
        status, body = embed.reply(answerer, QUESTION)
        assert status == 200
        assert set(body) == {"answer", "abstained", "citations", "seconds"}
        assert isinstance(body["answer"], str)
        assert body["seconds"] > 0
        assert embed.reply(answerer, " ") == (400, {"error": "a question must not be empty"})
        assert embed.reply(answerer, QUESTION, min_tier="gold")[0] == 400
    # The model on a server that is down: the application says so, as a gateway would.
    remote = {"base_model": str(base_model), "api_url": "http://127.0.0.1:9/v1"}
    with embed.open_answerer(built_lake.index, **remote) as answerer:
        assert answerer.model.context["api_model"] == "default"
        status, body = embed.reply(answerer, QUESTION)
        assert status == 502
        assert "gave no answer" in body["error"]
    argv = [str(built_lake.index), QUESTION, "--base-model", str(base_model)]
    assert embed.main([*argv, "--device", "cpu", "--max-new-tokens", "2"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert (printed["status"], printed["question"]) == (200, QUESTION)


def test_a_merged_run_is_a_model_of_its_own_that_answers_as_the_run_does(
    built_lake: Lake, base_model: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import torch

    merge = example("merge")
    qa = tmp_path / "qa.jsonl"
    row = {"question": QUESTION, "answer": "the registry", "source_uri": PRIMARY}
    row["evidence"] = QUESTION
    qa.write_text((json.dumps(row) + "\n") * 3, encoding="utf-8")
    run = tmp_path / "run"
    train = ["--lake", str(built_lake.root), "train", built_lake.snapshot, "--qa", str(qa)]
    train += ["--base-model", str(base_model), "--output", str(run), "--sources", "1"]
    train += ["--steps", "2", "--batch-size", "1", "--grad-accum", "1", "--seq-len", "384"]
    # A learning rate that moves the tiny model: the merge must carry a visible change.
    train += ["--lora-r", "4", "--lora-alpha", "8", "--rag-ratio", "1", "--learning-rate", "0.05"]
    assert main([*train, "--warmup-steps", "1"]) == 0
    capsys.readouterr()

    merged = tmp_path / "merged"
    made_from = merge.merge(run, merged)
    manifest = json.loads((run / "train_manifest.json").read_text(encoding="utf-8"))
    assert made_from == json.loads((merged / "merged_from.json").read_text(encoding="utf-8"))
    assert made_from["run"] == manifest
    assert made_from["base_revision"] == manifest["base_revision"]
    assert not (merged / "adapter_config.json").exists()

    tuned, tokenizer, _ = load_model(None, run, "cpu")
    alone, _, context = load_model(str(merged), None, "cpu")
    base, _, _ = load_model(str(base_model), None, "cpu")
    assert context["run"] is None
    ids = torch.tensor([tokenizer.encode(QUESTION)])
    with torch.no_grad():
        expected = tuned(input_ids=ids).logits
        assert torch.allclose(alone(input_ids=ids).logits, expected, atol=1e-4)
        assert not torch.allclose(base(input_ids=ids).logits, expected, atol=1e-4)

    # From the command line, with the base model in the directory a server keeps it in.
    again = tmp_path / "again"
    assert merge.main([str(run), str(again), "--base-model", str(base_model)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report == {
        "merged": str(again),
        "base_model": manifest["base_model"],
        "base_revision": manifest["base_revision"],
    }
    assert (again / "tokenizer.json").is_file()


def test_a_python_client_asks_the_service(
    service: Service,
    completions: Completions,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    client = example("client")
    record = client.ask(service.url, QUESTION, token="s3cret", sources=2)
    assert record["generation"]["output"] == "the registry [1]"
    assert len(record["retrieval"]["passages"]) == 2
    with pytest.raises(client.ServiceError, match="a bearer token is required") as refused:
        client.ask(service.url + "/", QUESTION)
    assert refused.value.status == 401
    with pytest.raises(client.ServiceError, match="min_tier must be one of") as corrected:
        client.ask(service.url, QUESTION, token="s3cret", min_tier="gold")
    assert corrected.value.status == 400
    with pytest.raises(client.ServiceError, match="gave no answer") as unreachable:
        client.ask("http://127.0.0.1:9", QUESTION, timeout=5)
    assert unreachable.value.status == 0
    completions.reply(b"<html>a proxy's page</html>", 502)
    with pytest.raises(client.ServiceError, match="a proxy's page") as proxied:
        client.ask(completions.url, QUESTION)
    assert proxied.value.status == 502
    with pytest.raises(ValueError, match="must start with http"):
        client.ask("ftp://example.org", QUESTION)

    monkeypatch.setenv("TRUSTMODEL_TOKEN", "s3cret")
    assert client.main([service.url, QUESTION]) == 0
    printed = capsys.readouterr().out
    assert f"Q: {QUESTION}\nA: the registry [1]\n   [1] {PRIMARY} (primary)\n" == printed
    monkeypatch.setenv("TRUSTMODEL_TOKEN", "wrong")
    assert client.main([service.url, QUESTION]) == 1
    assert "error 401: a bearer token is required" in capsys.readouterr().err
    assert client.main([]) == 2


def call(url: str, body: Any = None) -> tuple[int, dict[str, Any]]:
    data = None if body is None else body if isinstance(body, bytes) else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data)  # noqa: S310
    try:
        with urllib.request.urlopen(request, timeout=60) as reply:  # noqa: S310
            return reply.status, json.loads(reply.read())
    except urllib.error.HTTPError as error:
        with error:
            return error.code, json.loads(error.read())


@pytest.fixture
def gateway() -> Iterator[Any]:
    """Start the Node gateway in front of a service; skipped where Node is not installed."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    started: list[subprocess.Popen[str]] = []

    def start(upstream: str, token: str | None) -> str:
        environment = {**os.environ, "TRUSTMODEL_URL": upstream, "PORT": "0", "TIMEOUT_MS": "60000"}
        environment.pop("TRUSTMODEL_TOKEN", None)
        if token is not None:
            environment["TRUSTMODEL_TOKEN"] = token
        process = subprocess.Popen(
            [node, str(SERVER / "node" / "server.mjs")],
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        started.append(process)
        assert process.stdout is not None
        url: str = json.loads(process.stdout.readline())["url"]
        return url

    yield start
    for process in started:
        process.kill()
        process.communicate(timeout=30)


def test_a_node_gateway_answers_through_the_service(service: Service, gateway: Any) -> None:
    url = gateway(service.url, "s3cret")
    assert call(f"{url}/healthz") == (200, {"status": "ok"})
    status, body = call(f"{url}/ask", {"question": QUESTION, "sources": 2})
    assert status == 200
    assert (body["answer"], body["abstained"]) == ("the registry [1]", False)
    [citation] = body["citations"]
    assert (citation["n"], citation["sourceUri"], citation["tier"]) == (1, PRIMARY, "primary")
    assert QUESTION in citation["text"]  # the passage the answer cites, to show next to it
    assert body["seconds"]["retrieval"] > 0
    # What the client can correct comes back with the reason; the rest stays in the log.
    status, body = call(f"{url}/ask", {"question": QUESTION, "minTier": "gold"})
    assert status == 400
    assert body["error"].startswith("min_tier must be one of")
    assert call(f"{url}/ask", {"question": " "})[0] == 400
    assert call(f"{url}/ask", b"{") == (400, {"error": "the body must be JSON"})
    assert call(f"{url}/ask", b" " * 20_000)[0] == 413
    assert call(f"{url}/nope") == (404, {"error": "not found"})
    # A gateway without the service's token is misconfigured: its fault, not the client's.
    unauthorized = gateway(service.url, None)
    assert call(f"{unauthorized}/ask", {"question": QUESTION}) == (
        500,
        {"error": "the answering service failed"},
    )
    # The service is down.
    down = gateway("http://127.0.0.1:9", None)
    unreachable = (503, {"error": "the answering service is unreachable"})
    assert call(f"{down}/ask", {"question": QUESTION}) == unreachable
    assert call(f"{down}/healthz") == unreachable


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.skipif(SH is None, reason="needs a POSIX shell (Git for Windows has one)")
def test_the_fine_tuning_script_trains_scores_and_traces(
    built_lake: Lake, base_model: Path, tmp_path: Path
) -> None:
    assert SH is not None
    qa = tmp_path / "qa.jsonl"
    row = {"question": QUESTION, "answer": "the registry", "source_uri": PRIMARY}
    row["evidence"] = QUESTION
    qa.write_text((json.dumps(row) + "\n") * 3, encoding="utf-8")
    out = tmp_path / "records"
    environment = {
        **os.environ,
        "LAKE": built_lake.root.as_posix(),
        "SNAPSHOT": built_lake.snapshot,
        "QA": qa.as_posix(),
        "HELD_OUT": qa.as_posix(),
        "SOURCES": "1",
        "MAX_NEW_TOKENS": "2",
        "RUNS": (tmp_path / "runs").as_posix(),
        "OUT": out.as_posix(),
        "TRUSTMODEL": f"{Path(sys.executable).as_posix()} -m trustmodel",
    }
    settings = ["--steps", "2", "--batch-size", "1", "--grad-accum", "1", "--seq-len", "384"]
    settings += ["--lora-r", "4", "--lora-alpha", "8", "--warmup-steps", "1", "--rag-ratio", "1"]
    ran = subprocess.run(
        [SH, (EXAMPLES / "finetune.sh").as_posix(), "tiny", base_model.as_posix(), *settings],
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert ran.returncode == 0, ran.stderr
    assert sorted(path.name for path in out.iterdir()) == RECORDS
    manifest = load(out / "train_manifest.json")
    assert (manifest["result"]["steps"], manifest["data"]["qa"]["sources"]) == (2, 1)
    assert (tmp_path / "runs" / "tiny" / "adapter").is_dir()
    base, tuned = load(out / "eval-base.json"), load(out / "eval-tuned.json")
    assert (base["run"], base["qa"]["questions"]) == (None, 3)
    assert tuned["run"] is not None
    assert base["settings"] == tuned["settings"] == {"sources": 1, "seed": 0, "max_new_tokens": 2}
    assert len(load(out / "trace.json")["questions"]) == 3


def test_there_are_five_sample_fine_tunes_and_an_index_of_them() -> None:
    assert len(RUNS) == 5
    ET.parse(EXAMPLES / "results.svg")  # noqa: S314
    for name in ("README.md", "README-ko_kr.md"):
        index = (EXAMPLES / name).read_text(encoding="utf-8")
        assert all(f"](./{run.name}" in index for run in RUNS)


@pytest.mark.parametrize("run", RUNS, ids=lambda run: run.name)
def test_a_sample_fine_tune_holds_the_records_of_one_run(run: Path) -> None:
    manifest = load(run / "train_manifest.json")
    base, tuned = load(run / "eval-base.json"), load(run / "eval-tuned.json")
    # Trained on the sample's training questions, scored on the ones it holds out.
    assert manifest["data"]["qa"]["sha256"] == sha256(SAMPLE / "train.jsonl")
    assert base["qa"]["sha256"] == tuned["qa"]["sha256"] == sha256(SAMPLE / "questions.jsonl")
    # One base model at one commit, asked the same way before and after.
    pinned = (manifest["base_model"], manifest["base_revision"])
    assert (base["base_model"], base["base_revision"]) == pinned
    assert (tuned["base_model"], tuned["base_revision"]) == pinned
    assert base["run"] is None
    assert tuned["run"] is not None
    assert base["settings"] == tuned["settings"]
    assert base["settings"]["sources"] == manifest["data"]["qa"]["sources"]
    log = [json.loads(line) for line in (run / "train_log.jsonl").read_text("utf-8").splitlines()]
    assert log[-1]["step"] == manifest["result"]["steps"] == manifest["config"]["steps"]
    assert len(load(run / "trace.json")["questions"]) == base["qa"]["questions"]
    # Records and drawings only: the weights are not here.
    kept = {path.name for path in run.iterdir()}
    assert kept == {*RECORDS, "README.md", "README-ko_kr.md", "architecture.svg", "apply.svg"}
    assert all(path.stat().st_size < 1_000_000 for path in run.iterdir())
    for drawing in ("architecture.svg", "apply.svg"):
        ET.parse(run / drawing)  # noqa: S314


@pytest.mark.parametrize("run", RUNS, ids=lambda run: run.name)
@pytest.mark.parametrize("name", ["README.md", "README-ko_kr.md"])
def test_the_readme_of_a_sample_states_what_its_records_hold(run: Path, name: str) -> None:
    readme = (run / name).read_text(encoding="utf-8")
    manifest = load(run / "train_manifest.json")
    base, tuned = load(run / "eval-base.json"), load(run / "eval-tuned.json")
    assert manifest["base_model"] in readme
    assert manifest["base_revision"] in readme
    assert f"--steps {manifest['config']['steps']} " in readme
    scores = [("shown", "answer"), ("shown", "citation"), ("shown", "answer_and_citation")]
    scores += [("shown", "abstained"), ("withheld", "abstained")]
    rows = re.findall(r"\| (\d+%) +\| (\d+%) +\|\n", readme)
    stated = [
        (f"{base['metrics'][group][key]:.0%}", f"{tuned['metrics'][group][key]:.0%}")
        for group, key in scores
    ]
    assert rows == stated
