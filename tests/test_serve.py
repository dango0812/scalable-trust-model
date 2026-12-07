"""An index and a model kept open: what a server answers with."""

import json
import multiprocessing
import os
import shutil
import signal
import subprocess
import sys
from collections.abc import Sequence
from concurrent.futures.process import BrokenProcessPool
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from conftest import Completions, Lake
from corpus import AGENCY, PRIMARY, QUESTION

from trustmodel import ask, evaluate
from trustmodel import search as search_module
from trustmodel.ask import Question
from trustmodel.errors import InputError
from trustmodel.prompt import NO_ANSWER_EN, Message, Source, messages, prompt_ids, render
from trustmodel.search import Found, Retrieval, search
from trustmodel.serve import (
    Answerer,
    Generation,
    LocalModel,
    RemoteModel,
    UpstreamError,
    served,
)
from trustmodel.snapshot import SnapshotError

SOURCES = (Source("passage one", "https://a.example.org/1", "primary"),)
TEMPLATE = (
    "{% for m in messages %}<{{ m['role'] }}>{{ m['content'] }}{% endfor %}"
    "{% if add_generation_prompt %}<assistant>{% endif %}"
)


class Echo:
    """A model that records what it is asked and cites its first source."""

    context: dict[str, Any] = {"base_model": "echo", "base_revision": None, "run": None}  # noqa: RUF012

    def __init__(self) -> None:
        self.asked: list[tuple[str, int, int]] = []

    def conversation(
        self, question: str, sources: Sequence[Source]
    ) -> tuple[list[Message] | None, str]:
        return [{"role": "user", "content": question}], f"prompt: {question}"

    def generate(self, question: str, sources: Sequence[Source], max_new_tokens: int) -> Generation:
        self.asked.append((question, len(sources), max_new_tokens))
        return Generation("the registry [1]", 7)


def alike(found: Sequence[Found], other: Sequence[Found]) -> bool:
    """Whether two processes found the same passages with the same scores.

    Compared without the last bits of BM25: the pipeline adds the terms of a query up in
    an order that varies from one process to the next.
    """
    return [replace(f, bm25=None) for f in found] == [replace(f, bm25=None) for f in other] and [
        f.bm25 for f in found
    ] == pytest.approx([f.bm25 for f in other])


def test_an_index_stays_open_for_one_search_after_another(built_lake: Lake) -> None:
    with Retrieval(built_lake.index) as retrieval:
        manifest = json.loads((built_lake.index / "manifest.json").read_text(encoding="utf-8"))
        assert retrieval.manifest == manifest
        assert retrieval.passages == manifest["chunks"]
        [found] = retrieval.search([QUESTION], 3)
        assert len(found) == 3
        assert found[0].source_uri == PRIMARY
        # What the one-shot search of `trustmodel ask` finds, passage for passage.
        _, [once] = search(built_lake.root, built_lake.snapshot, [QUESTION], k=3)
        assert alike(found, once)
        both = retrieval.search(["agency statistics report", QUESTION], 2)
        assert [len(passages) for passages in both] == [2, 2]
        assert both[1] == found[:2]
        [primary] = retrieval.search([QUESTION], 4, "primary")
        assert {passage.tier for passage in primary} == {"primary"}
        with pytest.raises(InputError, match="min_tier must be one of primary, "):
            retrieval.search([QUESTION], 4, "gold")
        with pytest.raises(InputError, match="the number of passages must be at least 1"):
            retrieval.search([QUESTION], 0)
    with pytest.raises(SnapshotError, match="was built from snapshot"):
        Retrieval(built_lake.index, "f" * 16)
    Retrieval(built_lake.index, built_lake.snapshot).close()


def test_a_retrieval_process_that_died_is_replaced(built_lake: Lake) -> None:
    with Retrieval(built_lake.index) as retrieval:
        [before] = retrieval.search([QUESTION])
        process = retrieval._pool.submit(os.getpid).result()
        os.kill(process, signal.SIGTERM)
        [after] = retrieval.search([QUESTION])
        assert alike(after, before)
        assert retrieval._pool.submit(os.getpid).result() != process

        # Two threads find the process dead; the second one uses what the first opened.
        live = retrieval._pool

        class Dead:
            def submit(self, *args: Any) -> Any:
                retrieval._pool = live
                raise BrokenProcessPool

        retrieval._pool = Dead()  # type: ignore[assignment]
        assert retrieval.search([QUESTION]) == [after]
        assert retrieval._pool is live


def test_a_retrieval_process_ends_with_the_process_it_serves(
    built_lake: Lake, monkeypatch: pytest.MonkeyPatch
) -> None:
    serving = (
        "import sys, time; from pathlib import Path; from trustmodel.search import Retrieval\n"
        "if __name__ == '__main__':\n"
        "    retrieval = Retrieval(Path(sys.argv[1]))\n"
        "    print(retrieval.passages, flush=True)\n"
        "    time.sleep(600)\n"
    )
    script = built_lake.root.parent / "serving.py"
    script.write_text(serving, encoding="utf-8")
    process = subprocess.Popen(
        [sys.executable, str(script), str(built_lake.index)], stdout=subprocess.PIPE, text=True
    )
    assert process.stdout is not None
    assert int(process.stdout.readline()) > 0  # the index is open in its retrieval process
    process.kill()
    # The retrieval process holds this pipe too: it closes only when that process is gone.
    rest, _ = process.communicate(timeout=60)
    assert rest == ""

    # The process that started the tests has no parent to wait for; a child leaves with its.
    search_module._leave_with_parent()
    left: list[int] = []

    class Gone:
        def join(self) -> None:
            left.append(0)

    monkeypatch.setattr(multiprocessing, "parent_process", Gone)
    monkeypatch.setattr(os, "_exit", left.append)
    search_module._leave_with_parent()
    assert left == [0, 1]


def test_an_index_that_cannot_be_opened_leaves_no_process(lake: Lake) -> None:
    (lake.index / "chunks.parquet").unlink()
    with pytest.raises(FileNotFoundError):
        Retrieval(lake.index)


def test_a_local_model_answers_as_evaluation_does(base_model: Path) -> None:
    model = LocalModel(str(base_model), device="cpu")
    assert model.context["base_model"] == str(base_model)
    generation = model.generate(QUESTION, SOURCES, 4)
    case = evaluate.Case(QUESTION, SOURCES, None, "")
    [expected] = evaluate.generate(model._model, model.tokenizer, [case], max_new_tokens=4)
    assert generation.output == expected
    assert generation.prompt_tokens == len(prompt_ids(model.tokenizer, QUESTION, SOURCES))
    conversation, text = model.conversation(QUESTION, SOURCES)
    assert conversation is None  # the tiny model has no chat template
    assert text == render(model.tokenizer, QUESTION, SOURCES)


@pytest.fixture
def chat_tokenizer(base_model: Path, tmp_path: Path) -> Path:
    """The tiny model's tokenizer with a chat template, saved as a run saves one."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(base_model))
    tokenizer.chat_template = TEMPLATE
    tokenizer.save_pretrained(tmp_path / "tokenizer")
    return tmp_path / "tokenizer"


def test_a_remote_model_is_sent_the_conversation_of_the_prompt(
    completions: Completions, chat_tokenizer: Path
) -> None:
    model = RemoteModel(completions.url + "/", "constitution", chat_tokenizer, api_key="s3cret")
    completions.answer("  the registry [1]\n")
    generation = model.generate(QUESTION, SOURCES, 12)
    assert generation.output == "the registry [1]"
    assert generation.prompt_tokens == len(prompt_ids(model.tokenizer, QUESTION, SOURCES))
    [(path, headers, body)] = completions.requests
    assert path == "/v1/chat/completions"
    assert headers["Authorization"] == "Bearer s3cret"
    assert body == {
        "model": "constitution",
        "max_tokens": 12,
        "temperature": 0,
        "messages": messages(model.tokenizer, QUESTION, SOURCES),
    }
    assert model.conversation(QUESTION, SOURCES) == (
        body["messages"],
        render(model.tokenizer, QUESTION, SOURCES),
    )
    assert model.context == {
        "base_model": None,
        "base_revision": None,
        "run": None,
        "api": completions.url,
        "api_model": "constitution",
    }
    assert "s3cret" not in json.dumps(model.context)


def test_a_remote_model_without_a_chat_template_is_sent_the_prompt_as_text(
    completions: Completions, base_model: Path
) -> None:
    extra = {"temperature": 0.5, "seed": 1, "model": "another", "max_tokens": 999}
    model = RemoteModel(completions.url, "tiny", base_model, extra=extra)
    completions.reply({"choices": [{"text": " registry"}]})
    assert model.generate(QUESTION, SOURCES, 8).output == "registry"
    [(path, headers, body)] = completions.requests
    assert path == "/v1/completions"
    assert "Authorization" not in headers
    # Extra fields are added and may replace the temperature, not what the request is for.
    assert body == {
        "model": "tiny",
        "max_tokens": 8,
        "temperature": 0.5,
        "seed": 1,
        "prompt": render(model.tokenizer, QUESTION, SOURCES),
    }


@pytest.mark.parametrize(
    ("reply", "status", "message"),
    [
        (b'{"error": "the model is loading"}', 503, "answered 503: .*the model is loading"),
        (b"<html>a proxy's page</html>", 200, "gave no answer"),
        (b"[]", 200, "sent no completion"),
        (b'{"choices": []}', 200, "sent no completion"),
        (b'{"choices": ["text"]}', 200, "sent no completion"),
        (b'{"choices": [{"message": {"content": null}}]}', 200, "sent a completion without text"),
        (b'{"choices": [{"message": "text"}]}', 200, "sent a completion without text"),
    ],
)
def test_a_server_that_does_not_answer_is_an_upstream_error(
    completions: Completions, chat_tokenizer: Path, reply: bytes, status: int, message: str
) -> None:
    model = RemoteModel(completions.url, "constitution", chat_tokenizer, api_key="s3cret")
    completions.reply(reply, status)
    with pytest.raises(UpstreamError, match=message) as error:
        model.generate(QUESTION, SOURCES, 8)
    assert "s3cret" not in str(error.value)


def test_a_server_that_cannot_be_reached_is_an_upstream_error(
    completions: Completions, chat_tokenizer: Path, base_model: Path
) -> None:
    closed = RemoteModel("http://127.0.0.1:9/v1", "constitution", chat_tokenizer, timeout=5)
    with pytest.raises(UpstreamError, match=r"http://127\.0\.0\.1:9/v1/chat/completions gave no"):
        closed.generate(QUESTION, SOURCES, 8)
    with pytest.raises(InputError, match="must start with http:// or https://: file:///etc"):
        RemoteModel("file:///etc", "constitution", chat_tokenizer)
    completions.reply({"choices": [{"text": None}]})
    with pytest.raises(UpstreamError, match="sent a completion without text"):
        RemoteModel(completions.url, "tiny", base_model).generate(QUESTION, SOURCES, 8)


def test_a_run_or_a_base_model_that_another_server_generates_with(
    completions: Completions, base_model: Path, chat_tokenizer: Path, tmp_path: Path
) -> None:
    alone = served(completions.url, "tiny", str(base_model), None)
    assert alone.context["base_model"] == str(base_model)
    assert (alone.context["base_revision"], alone.context["run"]) == (None, None)
    assert alone.tokenizer.chat_template is None
    run = tmp_path / "run"
    run.mkdir()
    with pytest.raises(InputError, match="holds no finished training run"):
        served(completions.url, "constitution", None, run)
    manifest = {"base_model": "org/tiny", "base_revision": "a" * 40}
    (run / "train_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    shutil.copytree(chat_tokenizer, run / "tokenizer")
    # Neither the base model nor its weights are on this machine: the run's tokenizer is.
    tuned = served(completions.url, "constitution", None, run, api_key="s3cret")
    assert tuned.context == {
        **manifest,
        "run": str(run),
        "api": completions.url,
        "api_model": "constitution",
    }
    assert tuned.tokenizer.chat_template == TEMPLATE
    completions.answer("the registry [1]")
    assert tuned.generate(QUESTION, SOURCES, 8).output == "the registry [1]"
    assert completions.requests[0][1]["Authorization"] == "Bearer s3cret"
    for base, directory in ((None, None), (str(base_model), run)):
        with pytest.raises(InputError, match="a training run or a base model"):
            served(completions.url, "constitution", base, directory)


def test_an_answer_is_the_record_of_a_trace(built_lake: Lake) -> None:
    model = Echo()
    with Answerer(built_lake.index, model, sources=3, max_new_tokens=20) as answerer:
        answered = answerer.answer(QUESTION)
        [found] = answerer.retrieve([QUESTION])
        assert len(found) == 3
        assert answered.record == ask.trace(Question(QUESTION), found, 7, "the registry [1]")
        assert answered.record["answer"]["citations"] == [
            {"n": 1, "source_uri": PRIMARY, "tier": "primary"}
        ]
        assert answered.retrieval_seconds > 0
        assert answered.generation_seconds >= 0
        assert model.asked == [(QUESTION, 3, 20)]
        index = json.loads((built_lake.index / "manifest.json").read_text(encoding="utf-8"))
        assert answerer.describe() == {
            "format": "trustmodel.trace/1",
            "snapshot": built_lake.snapshot,
            "index": {"index_id": index["index_id"], "embedder": index["embedder"]},
            "model": Echo.context,
            "settings": {"sources": 3, "min_tier": None, "max_new_tokens": 20},
        }
        # One question may ask for other settings than the answerer's.
        other = answerer.answer(QUESTION, sources=2, min_tier="institutional", max_new_tokens=5)
        assert model.asked[-1] == (QUESTION, 2, 5)
        tiers = {passage["tier"] for passage in other.record["retrieval"]["passages"]}
        assert tiers <= {"primary", "institutional"}
        assert "expected" not in other.record
        # A question that names its answer and source is checked against them, as in `ask`.
        expected = answerer.answer(Question(QUESTION, "registry", PRIMARY)).record["expected"]
        assert expected == {
            "answer": "registry",
            "source_uri": PRIMARY,
            "retrieved": True,
            "cited": True,
            "answered": True,
        }
        with pytest.raises(InputError, match="a question must not be empty"):
            answerer.answer("  ")
        with pytest.raises(InputError, match="the number of new tokens must be at least 1"):
            answerer.answer(QUESTION, max_new_tokens=0)
        with pytest.raises(InputError, match="the number of passages must be at least 1"):
            answerer.answer(QUESTION, sources=0)


def test_an_answerer_of_a_snapshot_and_its_settings(built_lake: Lake) -> None:
    model = Echo()
    lake, snapshot = built_lake.root, built_lake.snapshot
    with Answerer.of_snapshot(lake, snapshot, model, min_tier="institutional") as answerer:
        assert answerer.retrieval.directory == built_lake.index
        record = answerer.answer("신뢰 출처 정책").record
        uris = {passage["source_uri"] for passage in record["retrieval"]["passages"]}
        assert uris <= {PRIMARY, AGENCY}  # the reviewed mirror is trusted less than asked
        assert answerer.describe()["settings"]["min_tier"] == "institutional"
    with pytest.raises(InputError, match="sources and of new tokens must be at least 1"):
        Answerer(built_lake.index, model, sources=0)
    with pytest.raises(InputError, match="sources and of new tokens must be at least 1"):
        Answerer(built_lake.index, model, max_new_tokens=0)
    with pytest.raises(InputError, match="min_tier must be one of"):
        Answerer(built_lake.index, model, min_tier="gold")


def test_passages_too_unlike_the_question_are_not_answered_from(built_lake: Lake) -> None:
    model = Echo()
    with Answerer(built_lake.index, model) as answerer:
        [found] = answerer.retrieve([QUESTION])
        cosines = sorted(passage.cosine for passage in found if passage.cosine is not None)
        assert cosines[0] < cosines[-1]
    floor = (cosines[0] + cosines[-1]) / 2
    with Answerer(built_lake.index, model, min_cosine=floor) as answerer:
        record = answerer.answer(QUESTION).record
        kept = [passage["cosine"] for passage in record["retrieval"]["passages"]]
        assert kept == [cosine for cosine in reversed(cosines) if cosine >= floor]
        assert model.asked == [(QUESTION, len(kept), 96)]
        assert answerer.describe()["settings"]["min_cosine"] == floor
    with Answerer(built_lake.index, model, min_cosine=2.0) as answerer:
        # No passage is that similar: the model is not asked, and the answer says so.
        record = answerer.answer(QUESTION).record
        assert record["retrieval"]["passages"] == []
        assert record["generation"] == {"prompt_tokens": 0, "output": NO_ANSWER_EN}
        assert record["answer"] == {"citations": [], "unshown_citations": [], "abstained": True}
        assert len(model.asked) == 1
