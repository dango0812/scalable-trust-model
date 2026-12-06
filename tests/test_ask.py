import json
from pathlib import Path
from typing import Any

import pytest
from conftest import Lake
from corpus import AGENCY, PRIMARY, QUESTION

from trustmodel.ask import Question, parse_questions, summary, trace
from trustmodel.cli import main
from trustmodel.errors import InputError
from trustmodel.prompt import NO_ANSWER_KO
from trustmodel.search import Found

TERM_70 = Found(
    "대통령의 임기는 5년으로 하며", "https://law.example/70", "primary", "L", "c70", 0.03, 0.9, 2.0
)
TERM_42 = Found(
    "국회의원의 임기는 4년으로 한다",
    "https://law.example/42",
    "primary",
    "L",
    "c42",
    0.02,
    None,
    1.5,
)
ASKED = Question("대통령의 임기는 몇 년인가요?", "5년", "https://law.example/70")


def test_question_files_need_a_question_and_may_give_the_answer() -> None:
    text = "\n".join(
        [
            json.dumps({"question": "q1"}),
            "",
            json.dumps({"question": "q2", "answer": "a", "source_uri": "u", "evidence": "e"}),
        ]
    )
    assert parse_questions(text, "q.jsonl") == [Question("q1"), Question("q2", "a", "u")]
    for line, problem in [
        ('{"question": ', "Expecting value"),
        ('"q"', "not a JSON object"),
        (json.dumps({"question": " "}), "missing question"),
        (json.dumps({"question": "q", "answer": 5}), "answer and source_uri must be text"),
    ]:
        with pytest.raises(InputError, match=rf"q\.jsonl line 1: {problem}"):
            parse_questions(line, "q.jsonl")


def test_a_trace_keeps_the_passages_the_output_and_what_it_cites() -> None:
    record = trace(ASKED, [TERM_42, TERM_70], 321, "임기는 5년입니다 [2] [7]")
    assert record["question"] == ASKED.question
    [first, second] = record["retrieval"]["passages"]
    assert first == {
        "n": 1,
        "source_uri": TERM_42.source_uri,
        "tier": "primary",
        "license": "L",
        "chunk_id": "c42",
        "score": 0.02,
        "cosine": None,
        "bm25": 1.5,
        "text": TERM_42.text,
    }
    assert second["n"] == 2
    assert record["generation"] == {"prompt_tokens": 321, "output": "임기는 5년입니다 [2] [7]"}
    assert record["answer"] == {
        "citations": [{"n": 2, "source_uri": TERM_70.source_uri, "tier": "primary"}],
        "unshown_citations": [7],
        "abstained": False,
    }
    assert record["expected"] == {
        "answer": "5년",
        "source_uri": TERM_70.source_uri,
        "retrieved": True,
        "cited": True,
        "answered": True,
    }


def test_a_trace_without_its_source_or_with_an_abstention() -> None:
    record = trace(ASKED, [TERM_42], 10, NO_ANSWER_KO)
    assert record["answer"]["abstained"]
    assert record["expected"]["retrieved"] is False
    assert record["expected"]["cited"] is False
    assert record["expected"]["answered"] is False
    only_answer = trace(Question("q", "5년"), [TERM_70], 10, "5년 [1]")["expected"]
    assert (only_answer["retrieved"], only_answer["cited"], only_answer["answered"]) == (
        None,
        None,
        True,
    )
    assert "expected" not in trace(Question("q"), [], 10, "")


def test_the_summary_counts_citations_abstentions_and_expectations() -> None:
    records = [
        trace(ASKED, [TERM_42, TERM_70], 1, "5년 [2]"),
        trace(ASKED, [TERM_42], 1, NO_ANSWER_KO),
        trace(Question("q"), [TERM_70], 1, "[1]"),
    ]
    assert summary(records) == {
        "questions": 3,
        "cited": 2,
        "abstained": 1,
        "expected_source_retrieved": 1,
        "expected_source_cited": 1,
        "expected_answer_given": 1,
    }
    assert summary([trace(Question("q"), [], 1, "")])["expected_source_cited"] is None


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> dict[str, Any]:
    assert main(list(argv)) == 0
    report: dict[str, Any] = json.loads(capsys.readouterr().out)
    return report


def test_ask_traces_retrieval_and_generation(
    built_lake: Lake, base_model: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    questions = tmp_path / "questions.jsonl"
    rows = [{"question": QUESTION, "answer": "registry", "source_uri": PRIMARY}, {"question": "q"}]
    questions.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    argv = ["--lake", str(built_lake.root), "ask", built_lake.snapshot]
    argv += ["--base-model", str(base_model), "--questions", str(questions)]
    argv += ["--sources", "3", "--max-new-tokens", "4", "--device", "cpu"]
    out = tmp_path / "traces" / "trace.json"
    report = run(capsys, *argv, "--output", str(out))
    assert report["command"] == "ask"
    assert (report["questions"], report["expected_source_retrieved"]) == (2, 1)
    assert report["trace"] == str(out)
    document = json.loads(out.read_text(encoding="utf-8"))
    assert b"\r" not in out.read_bytes()  # the same bytes on every platform
    manifest = json.loads((built_lake.index / "manifest.json").read_text(encoding="utf-8"))
    assert document["format"] == "trustmodel.trace/1"
    assert document["index"] == {"index_id": manifest["index_id"], "embedder": manifest["embedder"]}
    assert document["model"]["base_model"] == str(base_model)
    assert document["settings"] == {"sources": 3, "min_tier": None, "max_new_tokens": 4}
    first = document["questions"][0]
    assert len(first["retrieval"]["passages"]) == 3
    assert first["retrieval"]["passages"][0]["source_uri"] == PRIMARY
    assert first["generation"]["prompt_tokens"] > 0
    primary = run(capsys, *argv, "--output", str(out), "--min-tier", "primary")
    assert primary["questions"] == 2
    document = json.loads(out.read_text(encoding="utf-8"))
    tiers = {p["tier"] for q in document["questions"] for p in q["retrieval"]["passages"]}
    assert tiers == {"primary"}
    assert AGENCY not in out.read_text(encoding="utf-8")


def test_ask_refuses_settings_out_of_range_and_empty_files(
    built_lake: Lake, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    questions = tmp_path / "questions.jsonl"
    questions.write_text("\n", encoding="utf-8")
    argv = ["--lake", str(built_lake.root), "ask", built_lake.snapshot, "--base-model", "m"]
    argv += ["--questions", str(questions), "--output", str(tmp_path / "t.json")]
    for extra, message in [
        (["--sources", "0"], "--sources and --max-new-tokens must be at least 1"),
        ([], "questions.jsonl holds no questions"),
    ]:
        with pytest.raises(SystemExit):
            main([*argv, *extra])
        assert message in capsys.readouterr().err
