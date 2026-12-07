"""Answering questions end to end, keeping the data every stage produces.

A question passes through two models. The embedding model of the snapshot's retrieval
index finds passages (fused with keyword search), and a language model, a base model or a
training run on it, answers from the numbered passages and cites them. The trace of a
question keeps what each stage gave:

    retrieval   the passages, each with its source, trust tier, license and scores
    generation  the prompt's length in tokens and the model's output; with no passage to
                answer from the model is not asked: 0 tokens and the no-answer sentence
    answer      the passages the output cites, numbers it cites that were not shown, and
                whether it said that the sources do not hold the answer

A question file may also give the expected answer and its source (as training questions
do); the trace then says whether retrieval found that source, the output cited it and the
output holds the answer.
"""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from trustmodel.errors import InputError
from trustmodel.evaluate import letters
from trustmodel.prompt import Source, citations, no_answer
from trustmodel.search import Found

TRACE_FORMAT = "trustmodel.trace/1"
_CITATION = re.compile(r"\[(\d{1,3})\]")


@dataclass(frozen=True, slots=True)
class Question:
    question: str
    answer: str | None = None
    source_uri: str | None = None


def parse_questions(text: str, name: str) -> list[Question]:
    """Read every JSON Lines object's question, and its answer and source_uri if given."""
    questions: list[Question] = []
    for number, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise InputError(f"{name} line {number}: {error.msg}") from None
        if not isinstance(row, dict):
            raise InputError(f"{name} line {number}: not a JSON object")
        question = row.get("question")
        if not isinstance(question, str) or not question.strip():
            raise InputError(f"{name} line {number}: missing question")
        given = {field: row.get(field) for field in ("answer", "source_uri")}
        if any(value is not None and not isinstance(value, str) for value in given.values()):
            raise InputError(f"{name} line {number}: answer and source_uri must be text")
        questions.append(Question(question, given["answer"], given["source_uri"]))
    return questions


def sources(found: Sequence[Found]) -> tuple[Source, ...]:
    return tuple(Source(f.text, f.source_uri, f.tier) for f in found)


def passages(found: Sequence[Found]) -> list[dict[str, Any]]:
    """The retrieved passages as a trace lists them, numbered as the prompt shows them."""
    return [
        {
            "n": n,
            "source_uri": f.source_uri,
            "tier": f.tier,
            "license": f.license,
            "chunk_id": f.chunk_id,
            "score": f.score,
            "cosine": f.cosine,
            "bm25": f.bm25,
            "text": f.text,
        }
        for n, f in enumerate(found, start=1)
    ]


def trace(
    question: Question, found: Sequence[Found], prompt_tokens: int, output: str
) -> dict[str, Any]:
    shown = sources(found)
    cited = citations(output, shown)
    numbers = [int(number) for number in _CITATION.findall(output)]
    abstained = letters(no_answer(question.question)) in letters(output)
    record: dict[str, Any] = {
        "question": question.question,
        "retrieval": {"passages": passages(found)},
        "generation": {"prompt_tokens": prompt_tokens, "output": output},
        "answer": {
            "citations": [
                {"n": shown.index(source) + 1, "source_uri": source.source_uri, "tier": source.tier}
                for source in cited
            ],
            "unshown_citations": sorted({n for n in numbers if not 1 <= n <= len(shown)}),
            "abstained": abstained,
        },
    }
    if question.answer is not None or question.source_uri is not None:
        record["expected"] = {
            "answer": question.answer,
            "source_uri": question.source_uri,
            "retrieved": None
            if question.source_uri is None
            else any(f.source_uri == question.source_uri for f in found),
            "cited": None
            if question.source_uri is None
            else any(s.source_uri == question.source_uri for s in cited),
            "answered": None
            if question.answer is None
            else not abstained and letters(question.answer) in letters(output),
        }
    return record


def _count(records: Sequence[dict[str, Any]], *path: str) -> int | None:
    values = []
    for record in records:
        value: Any = record
        for key in path:
            value = value.get(key) if isinstance(value, dict) else None
        if value is not None:
            values.append(bool(value))
    return sum(values) if values else None


def summary(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """How many questions were cited from the sources, abstained, and matched expectations."""
    return {
        "questions": len(records),
        "cited": sum(bool(r["answer"]["citations"]) for r in records),
        "abstained": sum(r["answer"]["abstained"] for r in records),
        "expected_source_retrieved": _count(records, "expected", "retrieved"),
        "expected_source_cited": _count(records, "expected", "cited"),
        "expected_answer_given": _count(records, "expected", "answered"),
    }
