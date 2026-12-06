"""Answering questions in a process that stays: what a server is built on.

``trustmodel ask`` answers a file of questions and exits. A server answers one question
after another, so everything that is slow to open is opened once and kept:

- the retrieval index, in a retrieval process of its own (``search.Retrieval``), with the
  embedding model of its queries in this process;
- the language model, either in this process (``LocalModel``) or behind an
  OpenAI-compatible API such as vLLM, TGI, llama.cpp or Ollama (``RemoteModel``).

``Answerer`` joins the two. Its answer to a question is the record ``trustmodel ask``
writes for one: the passages with their source, trust tier and scores, the output, what it
cites and whether it abstained. The command itself answers through an ``Answerer``, so a
trace is what a server built on this module returns.

Both models read the prompt of training (prompt.py). A remote server is sent the
conversation that prompt is rendered from and applies the model's chat template itself,
which yields the same text; a model without a template is sent the text as a completion.

One ``Answerer`` serves several threads. A local model generates one answer at a time; a
remote server batches concurrent requests itself, so a gateway in front of vLLM scales with
its threads.
"""

import json
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Protocol, Self

from trustmodel import ask, evaluate
from trustmodel.ask import Question
from trustmodel.errors import InputError
from trustmodel.prompt import Message, Source, messages, no_answer, prompt_ids, render
from trustmodel.search import Found, Retrieval, checked_tier
from trustmodel.snapshot import find_index


class UpstreamError(RuntimeError):
    """The server that generates did not answer: a gateway reports it as 502, not 500."""


@dataclass(frozen=True, slots=True)
class Generation:
    output: str
    prompt_tokens: int


@dataclass(frozen=True, slots=True)
class Answered:
    record: dict[str, Any]  # the question's record, as `trustmodel ask` writes it
    retrieval_seconds: float
    generation_seconds: float


class Model(Protocol):
    """A language model that answers from numbered sources."""

    @property
    def context(self) -> dict[str, Any]:
        """What names the model in a trace: its base, the revision and the run."""

    def conversation(
        self, question: str, sources: Sequence[Source]
    ) -> tuple[list[Message] | None, str]:
        """The prompt as chat messages (None without a chat template) and as text."""

    def generate(
        self, question: str, sources: Sequence[Source], max_new_tokens: int
    ) -> Generation: ...


class LocalModel:
    """A base model, or a training run on its base, loaded in this process.

    The arguments are those of ``evaluate.load``: a run alone is loaded on the base it
    recorded, and a base model given with it says where that base is stored here.
    """

    def __init__(
        self, base_model: str | None = None, run: Path | None = None, device: str | None = None
    ) -> None:
        self._model, self.tokenizer, self.context = evaluate.load(base_model, run, device)
        self._lock = threading.Lock()

    def conversation(
        self, question: str, sources: Sequence[Source]
    ) -> tuple[list[Message] | None, str]:
        with self._lock:
            return _conversation(self.tokenizer, question, sources)

    def generate(self, question: str, sources: Sequence[Source], max_new_tokens: int) -> Generation:
        case = evaluate.Case(question, tuple(sources), None, "")
        with self._lock:  # one generation at a time: the model is one set of weights
            [output] = evaluate.generate(
                self._model, self.tokenizer, [case], max_new_tokens=max_new_tokens
            )
            tokens = len(prompt_ids(self.tokenizer, question, sources))
        return Generation(output, tokens)


class RemoteModel:
    """A model served behind an OpenAI-compatible API; the prompt is built here.

    ``tokenizer`` is the tokenizer of the served model: the ``tokenizer`` directory of a
    training run, or the name or directory of its base model. Its chat template decides
    how the prompt is sent, and it counts the prompt's tokens. ``model`` is the name the
    server knows the model by, such as the name a LoRA adapter was registered under.

    Decoding is greedy (``temperature`` 0), as in evaluation. ``extra`` adds fields to
    every request or replaces that default; ``api_key`` is sent as a bearer token and
    appears in no error and no trace.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        tokenizer: str | Path,
        *,
        api_key: str | None = None,
        timeout: float = 120.0,
        extra: Mapping[str, Any] | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> None:
        from transformers import AutoTokenizer

        if not base_url.startswith(("http://", "https://")):
            raise InputError(f"the API address must start with http:// or https://: {base_url}")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.tokenizer = AutoTokenizer.from_pretrained(str(tokenizer))
        self._lock = threading.Lock()  # a tokenizer is not safe to share between threads
        self._headers = {"Content-Type": "application/json"}
        if api_key:
            self._headers["Authorization"] = f"Bearer {api_key}"
        self._timeout = timeout
        self._extra = dict(extra or {})
        self.context: dict[str, Any] = {
            **(context or {"base_model": None, "base_revision": None, "run": None}),
            "api": self.base_url,
            "api_model": model,
        }

    def conversation(
        self, question: str, sources: Sequence[Source]
    ) -> tuple[list[Message] | None, str]:
        with self._lock:
            return _conversation(self.tokenizer, question, sources)

    def generate(self, question: str, sources: Sequence[Source], max_new_tokens: int) -> Generation:
        with self._lock:
            conversation, text = _conversation(self.tokenizer, question, sources)
            tokens = len(prompt_ids(self.tokenizer, question, sources))
        body = {"temperature": 0, **self._extra, "model": self.model, "max_tokens": max_new_tokens}
        if conversation is None:
            choice = self._post("completions", {**body, "prompt": text})
            output = choice.get("text")
        else:
            choice = self._post("chat/completions", {**body, "messages": conversation})
            message = choice.get("message")
            output = message.get("content") if isinstance(message, dict) else None
        if not isinstance(output, str):
            raise UpstreamError(f"{self.base_url} sent a completion without text")
        return Generation(output.strip(), tokens)

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        """The first choice of a completion request."""
        url = f"{self.base_url}/{path}"
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(url, data=data, headers=self._headers)  # noqa: S310
        try:
            # The scheme was checked to be http or https when this model was made.
            with urllib.request.urlopen(request, timeout=self._timeout) as reply:  # noqa: S310
                document = json.loads(reply.read())
        except urllib.error.HTTPError as error:
            with error:  # the reply of an error is an open connection too
                detail = error.read(300).decode("utf-8", "replace").strip()
            raise UpstreamError(f"{url} answered {error.code}: {detail}") from None
        except (OSError, ValueError) as error:  # unreachable, timed out, or not JSON
            raise UpstreamError(f"{url} gave no answer: {error}") from None
        choices = document.get("choices") if isinstance(document, dict) else None
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise UpstreamError(f"{url} sent no completion")
        first: dict[str, Any] = choices[0]
        return first


def served(
    base_url: str,
    model: str,
    base_model: str | None,
    run: Path | None,
    *,
    api_key: str | None = None,
) -> RemoteModel:
    """A training run, or a base model alone, that another server generates with.

    Only a tokenizer is read here: the one a run saved, or the base model's. A machine
    that hands generation to a server needs neither the weights nor the base of a run.
    """
    if (base_model is None) == (run is None):
        raise InputError("name what the server generates with: a training run or a base model")
    if run is None:
        context = {"base_model": base_model, "base_revision": None, "run": None}
        return RemoteModel(base_url, model, str(base_model), api_key=api_key, context=context)
    path = run / "train_manifest.json"
    if not path.is_file():
        raise InputError(f"{run} holds no finished training run (no train_manifest.json)")
    trained = json.loads(path.read_text(encoding="utf-8"))
    context = {
        "base_model": trained["base_model"],
        "base_revision": trained["base_revision"],
        "run": str(run),
    }
    return RemoteModel(base_url, model, run / "tokenizer", api_key=api_key, context=context)


def _conversation(
    tokenizer: Any, question: str, sources: Sequence[Source]
) -> tuple[list[Message] | None, str]:
    return messages(tokenizer, question, sources), render(tokenizer, question, sources)


class Answerer:
    """Retrieval and a language model kept open; every answer is a trace record.

    ``index`` is a retrieval index directory, all a server needs of the lake. ``sources``,
    ``min_tier`` and ``max_new_tokens`` are the defaults of a question, which one question
    may replace. ``min_cosine`` drops retrieved passages whose cosine similarity to the
    question is lower, or unknown because only the keyword search found them. When none is
    left the index holds no evidence: the answer is the no-answer sentence and the model is
    not asked. Read the cosines of a trace to choose it.
    """

    def __init__(
        self,
        index: Path,
        model: Model,
        *,
        snapshot: str | None = None,
        sources: int = 4,
        min_tier: str | None = None,
        min_cosine: float | None = None,
        max_new_tokens: int = 96,
    ) -> None:
        if sources < 1 or max_new_tokens < 1:
            raise InputError("the number of sources and of new tokens must be at least 1")
        self.model = model
        self.sources = sources
        self.min_tier = checked_tier(min_tier)
        self.min_cosine = min_cosine
        self.max_new_tokens = max_new_tokens
        self.retrieval = Retrieval(index, snapshot)

    @classmethod
    def of_snapshot(cls, lake: Path, snapshot: str, model: Model, **settings: Any) -> Self:
        """An answerer over the snapshot's own index in a lake."""
        return cls(find_index(lake, snapshot), model, snapshot=snapshot, **settings)

    def describe(self) -> dict[str, Any]:
        """What answers: the head of a trace, and what a health check reports."""
        manifest = self.retrieval.manifest
        settings: dict[str, Any] = {
            "sources": self.sources,
            "min_tier": self.min_tier,
            "max_new_tokens": self.max_new_tokens,
        }
        if self.min_cosine is not None:
            settings["min_cosine"] = self.min_cosine
        return {
            "format": ask.TRACE_FORMAT,
            "snapshot": manifest["snapshot"],
            "index": {"index_id": manifest["index_id"], "embedder": manifest["embedder"]},
            "model": self.model.context,
            "settings": settings,
        }

    def retrieve(
        self,
        questions: Sequence[str],
        *,
        sources: int | None = None,
        min_tier: str | None = None,
    ) -> list[list[Found]]:
        """The passages each question is answered from, best first."""
        if not all(question.strip() for question in questions):
            raise InputError("a question must not be empty")
        tier = self.min_tier if min_tier is None else min_tier
        found = self.retrieval.search(questions, self.sources if sources is None else sources, tier)
        if self.min_cosine is None:
            return found
        floor = self.min_cosine
        return [
            [f for f in passages if f.cosine is not None and f.cosine >= floor]
            for passages in found
        ]

    def complete(
        self,
        question: str | Question,
        found: Sequence[Found],
        *,
        max_new_tokens: int | None = None,
    ) -> dict[str, Any]:
        """The record of a question answered from the given passages."""
        asked = question if isinstance(question, Question) else Question(question)
        limit = self.max_new_tokens if max_new_tokens is None else max_new_tokens
        if limit < 1:
            raise InputError("the number of new tokens must be at least 1")
        if not found:
            # Nothing to answer from: say so, as the model is trained to, without asking it.
            return ask.trace(asked, found, 0, no_answer(asked.question))
        generation = self.model.generate(asked.question, ask.sources(found), limit)
        return ask.trace(asked, found, generation.prompt_tokens, generation.output)

    def answer(
        self,
        question: str | Question,
        *,
        sources: int | None = None,
        min_tier: str | None = None,
        max_new_tokens: int | None = None,
    ) -> Answered:
        """Retrieve and answer one question, timing both stages."""
        text = question.question if isinstance(question, Question) else question
        started = time.perf_counter()
        [found] = self.retrieve([text], sources=sources, min_tier=min_tier)
        retrieved = time.perf_counter()
        record = self.complete(question, found, max_new_tokens=max_new_tokens)
        return Answered(record, retrieved - started, time.perf_counter() - retrieved)

    def close(self) -> None:
        self.retrieval.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
