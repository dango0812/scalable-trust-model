"""Training examples for answering from retrieved sources (RAFT).

RAFT (Zhang et al., 2024, "RAFT: Adapting Language Model to Domain Specific RAG") trains a
model on questions shown together with retrieved documents: the "oracle" document that
holds the answer, mixed with distractor documents that do not. For a share ``oracle_rate``
of the questions the oracle is included; for the rest only distractors are shown. The
model learns to find the answer among distractors and to ignore what does not answer.

One deliberate change from the paper: when the oracle is withheld, RAFT still trains the
original answer, pushing the model to answer from memory. A model whose answers must be
traceable to trusted sources should not do that, so the target here is the no-answer
sentence instead, and answers with the oracle end with a citation of its number ([n]).

Questions come from a JSON Lines file of question, answer and the source URI where the
answer can be read; that source must be in the index. A source that the index holds as
several passages also needs ``evidence``, a quote of the passage that holds the answer: the
example then shows that passage, never another one of the same source. Distractors are
the passages the index itself retrieves for the question that do not answer it, so they are
hard negatives: other sources, and with evidence, the other passages of the same source.
A distractor can still state the answer in other words; name the evidence of facts that
only one passage states, or accept that noise.

The index is searched in a retrieval process of its own (``answering_examples``), which
never imports PyTorch, and the examples are handed back to the training process (see
trustmodel/search.py).
"""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from trustmodel.errors import InputError
from trustmodel.prompt import Source, no_answer
from trustmodel.search import Vectors, in_retrieval_process, open_manifest, query_vectors

_FIELDS = ("question", "answer", "source_uri")


@dataclass(frozen=True, slots=True)
class QAPair:
    question: str
    answer: str
    source_uri: str
    evidence: str | None = None  # a quote of the passage that holds the answer


@dataclass(frozen=True, slots=True)
class RagExample:
    question: str
    sources: tuple[Source, ...]
    target: str
    oracle: int | None  # 1-based position of the oracle source; None when withheld


class Passage(Protocol):
    """A retrieved passage, such as the pipeline's ``Hit``."""

    @property
    def text(self) -> str: ...

    @property
    def source_uri(self) -> str: ...

    @property
    def tier(self) -> str: ...


class Searcher(Protocol):
    """A retrieval index, such as the pipeline's ``Retriever``."""

    def search(self, query: str, k: int) -> Sequence[Passage]: ...

    def passages_of(self, source_uri: str) -> Sequence[Passage]: ...


@dataclass(frozen=True, slots=True)
class Answering:
    examples: list[RagExample]  # one per pair, in the same order
    pairs: list[QAPair]
    index_id: str
    embedder: str  # the spec of the embedder the index was built with
    qa_sha256: str  # of the bytes the questions were read from


def parse_qa(text: str, name: str) -> list[QAPair]:
    """Read question, answer, source_uri and evidence from JSON Lines named ``name``."""
    pairs: list[QAPair] = []
    # Lines end at "\n" only: JSON keeps other line separators (U+2028) unescaped in strings.
    for number, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise InputError(f"{name} line {number}: {error.msg}") from None
        if not isinstance(row, dict):
            raise InputError(f"{name} line {number}: not a JSON object")
        missing = [f for f in _FIELDS if not isinstance(row.get(f), str) or not row[f].strip()]
        evidence = row.get("evidence")
        if evidence is not None and (not isinstance(evidence, str) or not evidence.strip()):
            missing.append("evidence")
        if missing:
            raise InputError(f"{name} line {number}: missing {', '.join(missing)}")
        pairs.append(QAPair(row["question"], row["answer"], row["source_uri"], evidence))
    return pairs


def _source(passage: Passage) -> Source:
    return Source(passage.text, passage.source_uri, passage.tier)


def _squash(text: str) -> str:
    return " ".join(text.split())


def _answers(passage: Passage, pair: QAPair) -> bool:
    """Whether a passage may hold the answer: shown as the oracle, never as a distractor."""
    if pair.evidence is None:
        return passage.source_uri == pair.source_uri
    return _squash(pair.evidence) in _squash(passage.text)


def _oracle(pair: QAPair, hits: Sequence[Passage], retriever: Searcher) -> Passage:
    """The passage of the pair's source that holds the answer."""
    retrieved = [h for h in hits if h.source_uri == pair.source_uri and _answers(h, pair)]
    if retrieved and pair.evidence is not None:
        return retrieved[0]
    passages = retriever.passages_of(pair.source_uri)
    if not passages:
        raise InputError(f"no passage of {pair.source_uri} is in the index")
    if pair.evidence is None:
        if len(passages) > 1:
            raise InputError(
                f"{pair.source_uri} is {len(passages)} passages in the index; give the "
                f"question {pair.question!r} the evidence that names the one that answers it"
            )
        return passages[0]
    holding = [p for p in passages if _answers(p, pair)]
    if not holding:
        raise InputError(f"no passage of {pair.source_uri} holds the evidence {pair.evidence!r}")
    return holding[0]


def rag_examples(
    pairs: list[QAPair],
    retriever: Searcher,
    *,
    sources: int = 4,
    oracle_rate: float = 0.8,
    seed: int = 0,
) -> list[RagExample]:
    """One training example per question, with the oracle at a random position or withheld."""
    if sources < 1 or not 0.0 <= oracle_rate <= 1.0:
        raise InputError("sources must be positive and oracle_rate within [0, 1]")
    generator = np.random.default_rng(seed)
    examples: list[RagExample] = []
    for pair in pairs:
        hits = retriever.search(pair.question, sources + 8)
        oracle = _oracle(pair, hits, retriever)
        distractors = [_source(h) for h in hits if not _answers(h, pair)]
        if generator.random() < oracle_rate:
            chosen = distractors[: sources - 1]
            position = int(generator.integers(0, len(chosen) + 1))
            chosen.insert(position, _source(oracle))
            target = f"{pair.answer} [{position + 1}]"
            examples.append(RagExample(pair.question, tuple(chosen), target, position + 1))
        else:
            withheld = tuple(distractors[:sources])
            examples.append(RagExample(pair.question, withheld, no_answer(pair.question), None))
    return examples


def answering_examples(
    root: Path,
    snapshot: str,
    qa: Path,
    *,
    index: Path | None = None,
    sources: int = 4,
    oracle_rate: float = 0.8,
    seed: int = 0,
) -> Answering:
    """RAFT examples for the questions of a file, drawn from a retrieval index of a snapshot.

    ``index`` defaults to the snapshot's own index in the lake. The questions are read and
    embedded here; the index is searched in a spawned process (trustmodel/search.py), so
    the caller never loads faiss and can train with PyTorch afterwards.
    """
    raw = qa.read_bytes()
    pairs = parse_qa(raw.decode("utf-8"), qa.name)
    if not pairs:
        raise InputError(f"{qa.name} holds no questions")
    directory, manifest = open_manifest(root, snapshot, index)
    vectors = query_vectors(directory, manifest, [pair.question for pair in pairs])
    examples = in_retrieval_process(
        _draw, directory, snapshot, pairs, vectors, sources, oracle_rate, seed
    )
    return Answering(
        examples=examples,
        pairs=pairs,
        index_id=manifest["index_id"],
        embedder=manifest["embedder"],
        qa_sha256=hashlib.sha256(raw).hexdigest(),
    )


def _draw(
    directory: Path,
    snapshot: str,
    pairs: list[QAPair],
    vectors: Vectors,
    sources: int,
    oracle_rate: float,
    seed: int,
) -> list[RagExample]:
    """The search of ``answering_examples``, run in the retrieval process."""
    from trustmodel.index import open_index

    retriever = open_index(directory, snapshot, vectors)
    return rag_examples(pairs, retriever, sources=sources, oracle_rate=oracle_rate, seed=seed)
