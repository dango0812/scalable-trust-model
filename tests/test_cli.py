import hashlib
import io
import json
import runpy
import shutil
import sys
from argparse import Namespace
from pathlib import Path
from typing import Any

import pytest
from conftest import EOS, Hub, Lake
from corpus import PRIMARY, QUESTION
from trustpipe.gold.tokens import tokenizer_id

from trustmodel import cli
from trustmodel.cli import main
from trustmodel.errors import InputError

SMALL = ["--steps", "2", "--batch-size", "1", "--grad-accum", "2", "--seq-len", "384"]
SMALL += ["--lora-r", "4", "--lora-alpha", "8", "--warmup-steps", "1", "--sources", "1"]


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> dict[str, Any]:
    assert main(list(argv)) == 0
    report: dict[str, Any] = json.loads(capsys.readouterr().out)
    return report


def refused(capsys: pytest.CaptureFixture[str], *argv: str) -> str:
    with pytest.raises(SystemExit) as exit_info:
        main(list(argv))
    assert exit_info.value.code == 2
    return capsys.readouterr().err


@pytest.fixture
def qa(tmp_path: Path) -> Path:
    path = tmp_path / "qa.jsonl"
    row = {"question": QUESTION, "answer": "the registry", "source_uri": PRIMARY}
    row["evidence"] = QUESTION
    path.write_text((json.dumps(row) + "\n") * 3, encoding="utf-8")
    return path


def test_train_on_a_snapshots_tokens_and_questions(
    built_lake: Lake,
    base_model: Path,
    qa: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "run"
    lake, snapshot = str(built_lake.root), built_lake.snapshot
    argv = ["--lake", lake, "train", snapshot, "--base-model", str(base_model)]
    report = run(capsys, *argv, "--output", str(out), "--qa", str(qa), *SMALL)
    assert report["command"] == "train"
    assert (report["snapshot"], report["output_dir"]) == (snapshot, str(out))
    assert (report["steps"], report["resumed_from"]) == (2, 0)
    assert report["answering_examples"] == 3
    assert report["skipped_examples"] == 0
    assert report["token_windows"] > 0
    assert report["tokens"] > 0
    assert report["duration_ms"] > 0
    assert report["manifest"] == str(out / "train_manifest.json")
    data = json.loads((out / "train_manifest.json").read_text(encoding="utf-8"))["data"]
    index = json.loads((built_lake.index / "manifest.json").read_text(encoding="utf-8"))
    tokenizer = base_model / "tokenizer.json"
    assert data["snapshot"] == snapshot
    assert data["tokens"]["tokenizer_sha256"] == tokenizer_id(tokenizer)
    assert data["tokens"]["eos_token"] == EOS
    assert data["index"] == {"index_id": index["index_id"], "embedder": index["embedder"]}
    assert data["qa"] == {
        "file": "qa.jsonl",
        "sha256": hashlib.sha256(qa.read_bytes()).hexdigest(),
        "questions": 3,
        "sources": 1,
        "oracle_rate": 0.8,
    }
    named = ["--output", str(tmp_path / "named"), "--qa", str(qa), "--index", str(built_lake.index)]
    assert run(capsys, *argv, *named, *SMALL)["answering_examples"] == 3


def test_train_on_one_kind_of_data(
    built_lake: Lake,
    base_model: Path,
    qa: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    argv = ["--lake", str(built_lake.root), "train", built_lake.snapshot]
    argv += ["--base-model", str(base_model), *SMALL]
    knowledge = run(capsys, *argv, "--output", str(tmp_path / "k"))
    assert (knowledge["answering_examples"], knowledge["token_windows"] > 0) == (0, True)
    manifest = json.loads((tmp_path / "k" / "train_manifest.json").read_text(encoding="utf-8"))
    assert (manifest["data"]["index"], manifest["data"]["qa"]) == (None, None)
    answering = run(
        capsys, *argv, "--output", str(tmp_path / "a"), "--qa", str(qa), "--rag-ratio", "1"
    )
    assert (answering["answering_examples"], answering["token_windows"]) == (3, 0)
    manifest = json.loads((tmp_path / "a" / "train_manifest.json").read_text(encoding="utf-8"))
    assert manifest["data"]["tokens"] is None


def test_a_run_is_asked_with_as_many_sources_as_it_was_trained_with(
    built_lake: Lake,
    base_model: Path,
    qa: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    lake = ["--lake", str(built_lake.root)]
    train = [*lake, "train", built_lake.snapshot, "--base-model", str(base_model), *SMALL]
    answering, knowledge = tmp_path / "answering", tmp_path / "knowledge"
    run(capsys, *train, "--output", str(answering), "--qa", str(qa), "--rag-ratio", "1")
    run(capsys, *train, "--output", str(knowledge))
    questions = tmp_path / "questions.jsonl"
    questions.write_text(json.dumps({"question": QUESTION}), encoding="utf-8")
    trace = tmp_path / "trace.json"
    ask = [*lake, "ask", built_lake.snapshot, "--questions", str(questions)]
    ask += ["--output", str(trace), "--max-new-tokens", "2", "--device", "cpu"]

    def asked(*model: str) -> tuple[int, int]:
        """The number of sources a trace says it used, and the passages it shows."""
        run(capsys, *ask, *model)
        document = json.loads(trace.read_text(encoding="utf-8"))
        shown = len(document["questions"][0]["retrieval"]["passages"])
        return document["settings"]["sources"], shown

    # SMALL trains with one source a question: the run is asked with one, unless told.
    assert asked("--run", str(answering)) == (1, 1)
    assert asked("--run", str(answering), "--sources", "2") == (2, 2)
    # A base model alone, and a run trained on text without questions, are asked with four.
    assert asked("--base-model", str(base_model))[0] == 4
    assert asked("--run", str(knowledge))[0] == 4
    # A scored run is shown as many as well.
    report = tmp_path / "eval.json"
    scored = [*lake, "eval", built_lake.snapshot, "--run", str(answering), "--qa", str(qa)]
    run(capsys, *scored, "--output", str(report), "--max-new-tokens", "2", "--device", "cpu")
    assert json.loads(report.read_text(encoding="utf-8"))["settings"]["sources"] == 1
    # A directory that holds no run is refused as before, whatever number it would get.
    nothing = refused(capsys, *ask, "--run", str(tmp_path / "nothing"))
    assert "holds no finished training run" in nothing


def test_a_run_outlives_a_commit_to_its_base_model(
    built_lake: Lake, hub: Hub, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "run"
    lake = ["--lake", str(built_lake.root)]
    train = [*lake, "train", built_lake.snapshot, "--base-model", hub.name, "--output", str(out)]
    assert run(capsys, *train, *SMALL)["resumed_from"] == 0
    hub.release(hub.second)
    # The same command resumes: the tokenizer and the weights of the commit it started on.
    assert run(capsys, *train, *SMALL)["resumed_from"] == 2
    manifest = json.loads((out / "train_manifest.json").read_text(encoding="utf-8"))
    assert manifest["base_revision"] == hub.first
    # The run answers as trained, also on a copy of its base in a directory of a server.
    questions = tmp_path / "questions.jsonl"
    questions.write_text(json.dumps({"question": QUESTION}), encoding="utf-8")
    ask = [*lake, "ask", built_lake.snapshot, "--run", str(out), "--questions", str(questions)]
    ask += ["--output", str(tmp_path / "trace.json"), "--sources", "1", "--max-new-tokens", "2"]
    ask += ["--device", "cpu"]
    assert run(capsys, *ask)["base_revision"] == hub.first
    volume = tmp_path / "volume"
    shutil.copytree(hub.snapshot(hub.first), volume)
    stored = run(capsys, *ask, "--base-model", str(volume))
    assert (stored["base_model"], stored["base_revision"]) == (str(volume), hub.first)
    assert "name the model with --run, --base-model or both" in refused(
        capsys, *lake, "ask", built_lake.snapshot, "--questions", str(questions), "--output", "o"
    )


def test_errors_a_user_can_fix_are_one_line(
    built_lake: Lake,
    base_model: Path,
    qa: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    argv = ["--lake", str(built_lake.root), "train", built_lake.snapshot]
    argv += ["--base-model", str(base_model), "--output", str(tmp_path / "run")]
    assert "--qa is never trained on with --rag-ratio 0" in refused(
        capsys, *argv, "--qa", str(qa), "--rag-ratio", "0"
    )
    assert "--index is only read with --qa" in refused(capsys, *argv, "--index", str(tmp_path))
    assert "must be at least 1" in refused(capsys, *argv, "--steps", "0")
    missing = ["--lake", str(built_lake.root), "train", "0" * 16, "--base-model", str(base_model)]
    error = refused(capsys, *missing, "--output", str(tmp_path / "run"))
    assert error.startswith("usage: trustmodel")
    assert "trustmodel: error: the lake" in error
    assert "has no snapshot 0000000000000000" in error


def test_a_file_that_cannot_be_read_is_one_line(
    built_lake: Lake, base_model: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["--lake", str(built_lake.root), "train", built_lake.snapshot]
    argv += ["--base-model", str(base_model), "--output", str(tmp_path / "run")]
    error = refused(capsys, *argv, "--qa", str(tmp_path / "missing.jsonl"), *SMALL)
    assert "trustmodel: error:" in error
    assert "missing.jsonl" in error


def test_faults_keep_their_traceback(monkeypatch: pytest.MonkeyPatch) -> None:
    def fault(args: Namespace) -> dict[str, Any]:
        raise ValueError("a library broke")

    monkeypatch.setitem(cli.COMMANDS, "train", fault)
    with pytest.raises(ValueError, match="a library broke"):
        main(["train", "0" * 16, "--base-model", "m", "--output", "o"])


def test_a_loss_that_is_not_finite_is_reported(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def diverge(args: Namespace) -> dict[str, Any]:
        raise FloatingPointError("step 3: the loss is nan")

    monkeypatch.setitem(cli.COMMANDS, "train", diverge)
    argv = ["train", "0" * 16, "--base-model", "m", "--output", "o"]
    assert "trustmodel: error: step 3: the loss is nan" in refused(capsys, *argv)


def test_python_dash_m_runs_the_cli(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(cli.COMMANDS, "train", lambda args: {"command": args.command})
    argv = ["trustmodel", "train", "0" * 16, "--base-model", "m", "--output", "o"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("trustmodel", run_name="__main__")
    assert exit_info.value.code == 0
    assert '"command": "train"' in capsys.readouterr().out


@pytest.mark.parametrize("code_page", ["cp949", "cp1252", "ascii"])
def test_the_report_is_utf8_whatever_the_code_page_of_the_pipe(
    monkeypatch: pytest.MonkeyPatch, code_page: str
) -> None:
    # A Windows pipe gets the ANSI code page; none of these three can encode this report.
    report = {"command": "ask", "trace": "보고서 ✓ café.json"}
    monkeypatch.setitem(cli.COMMANDS, "train", lambda args: dict(report))
    piped = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(piped, encoding=code_page))
    assert main(["train", "0" * 16, "--base-model", "m", "--output", "o"]) == 0
    sys.stdout.flush()
    printed = json.loads(piped.getvalue().decode("utf-8"))
    assert {key: printed[key] for key in report} == report


def test_an_error_is_utf8_too(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(args: Namespace) -> dict[str, Any]:
        raise InputError("질문 '임기는?' ✓")

    monkeypatch.setitem(cli.COMMANDS, "train", refuse)
    piped = io.BytesIO()
    monkeypatch.setattr(sys, "stderr", io.TextIOWrapper(piped, encoding="cp1252"))
    with pytest.raises(SystemExit):
        main(["train", "0" * 16, "--base-model", "m", "--output", "o"])
    sys.stderr.flush()
    assert "trustmodel: error: 질문 '임기는?' ✓" in piped.getvalue().decode("utf-8")


def test_a_stream_that_is_not_a_text_file_is_left_as_it_is(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(cli.COMMANDS, "train", lambda args: {"command": "train"})
    captured = io.StringIO()
    monkeypatch.setattr(sys, "stdout", captured)
    assert main(["train", "0" * 16, "--base-model", "m", "--output", "o"]) == 0
    assert json.loads(captured.getvalue())["command"] == "train"
