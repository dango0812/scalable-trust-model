import hashlib
import json
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest
from conftest import Lake
from corpus import AGENCY, PRIMARY, QUESTION, english
from hypothesis import given
from hypothesis import strategies as st
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

from trustmodel.errors import InputError
from trustmodel.prompt import NO_ANSWER_EN, NO_ANSWER_KO, Source
from trustmodel.snapshot import SnapshotError
from trustmodel.train.raft import (
    QAPair,
    RagExample,
    answering_examples,
    parse_qa,
    rag_examples,
)

OTHER = "https://other.example.org/"
SEPARATOR = chr(0x2028)  # a line separator that JSON leaves unescaped in strings


@dataclass(frozen=True, slots=True)
class Passage:
    text: str
    source_uri: str
    tier: str


class Index:
    """A searcher with fixed results: the oracle's passage among four of other sources."""

    def __init__(self, *, retrieved: bool = True) -> None:
        self.oracle = Passage("the oracle passage", PRIMARY, "primary")
        self.primary = [self.oracle]  # every passage of PRIMARY, in document order
        others = [Passage(f"distractor {n}", f"{OTHER}{n}", "reviewed") for n in range(4)]
        self.hits = [*others[:1], self.oracle, *others[1:]] if retrieved else others
        self.searches: list[tuple[str, int]] = []

    def search(self, query: str, k: int) -> Sequence[Passage]:
        self.searches.append((query, k))
        return self.hits[:k]

    def passages_of(self, source_uri: str) -> Sequence[Passage]:
        return self.primary if source_uri == PRIMARY else []


def source(passage: Passage) -> Source:
    return Source(passage.text, passage.source_uri, passage.tier)


def test_question_files_are_read_strictly() -> None:
    row = {"question": "q", "answer": "a", "source_uri": PRIMARY}
    good = json.dumps(row)
    quoted = json.dumps({**row, "evidence": "line" + SEPARATOR + "separator"}, ensure_ascii=False)
    assert parse_qa(f"{good}\r\n\n{quoted}\n", "qa.jsonl") == [
        QAPair("q", "a", PRIMARY),
        QAPair("q", "a", PRIMARY, "line" + SEPARATOR + "separator"),
    ]
    for line, problem in [
        (
            json.dumps({"question": "q", "answer": " ", "source_uri": 3}),
            "missing answer, source_uri",
        ),
        (json.dumps({**row, "evidence": ""}), "missing evidence"),
        (json.dumps({**row, "evidence": 7}), "missing evidence"),
        ('{"question": "q",', "Expecting property name enclosed in double quotes"),
        ("[1, 2]", "not a JSON object"),
    ]:
        with pytest.raises(InputError, match=rf"qa\.jsonl line 2: {problem}"):
            parse_qa(f"{good}\n{line}\n", "qa.jsonl")


def test_the_oracle_is_placed_among_distractors_or_withheld() -> None:
    index = Index()
    pairs = [QAPair("what is it?", "the registry", PRIMARY)] * 40
    examples = rag_examples(pairs, index, sources=3, oracle_rate=0.5, seed=3)
    assert index.searches == [("what is it?", 11)] * 40  # sources + 8 candidates
    shown = [e for e in examples if e.oracle is not None]
    withheld = [e for e in examples if e.oracle is None]
    assert shown
    assert withheld
    assert {e.oracle for e in shown} == {1, 2, 3}
    for example in shown:
        assert example.oracle is not None
        assert len(example.sources) == 3
        assert example.sources[example.oracle - 1] == source(index.oracle)
        assert example.target == f"the registry [{example.oracle}]"
    for example in withheld:
        assert example.sources == tuple(source(h) for h in index.hits if h is not index.oracle)[:3]
        assert example.target == NO_ANSWER_EN
    assert examples == rag_examples(pairs, index, sources=3, oracle_rate=0.5, seed=3)
    assert examples != rag_examples(pairs, index, sources=3, oracle_rate=0.5, seed=4)


def test_the_no_answer_target_is_in_the_language_of_the_question() -> None:
    [example] = rag_examples([QAPair("신뢰 등급은?", "1등급", PRIMARY)], Index(), oracle_rate=0)
    assert example.target == NO_ANSWER_KO


def test_an_oracle_that_retrieval_misses_is_taken_from_its_source() -> None:
    index = Index(retrieved=False)
    [example] = rag_examples([QAPair("q", "a", PRIMARY)], index, sources=2, oracle_rate=1)
    assert example.oracle is not None
    assert example.sources[example.oracle - 1] == source(index.oracle)
    with pytest.raises(InputError, match=f"no passage of {AGENCY} is in the index"):
        rag_examples([QAPair("q", "a", AGENCY)], index)


def test_a_source_of_several_passages_needs_the_evidence_of_the_answer() -> None:
    index = Index()
    second = Passage("the second passage", PRIMARY, "primary")
    index.primary = [second, index.oracle]
    index.hits = [second, *index.hits]
    with pytest.raises(InputError, match=f"{PRIMARY} is 2 passages in the index; give"):
        rag_examples([QAPair("q", "a", PRIMARY)], index)
    pair = QAPair("q", "a", PRIMARY, evidence="  oracle\npassage ")  # whitespace is not compared
    [shown] = rag_examples([pair], index, sources=3, oracle_rate=1)
    assert shown.oracle is not None
    assert shown.sources[shown.oracle - 1] == source(index.oracle)
    assert source(second) in shown.sources  # the source's other passage is a hard negative
    [withheld] = rag_examples([pair], index, sources=3, oracle_rate=0)
    assert source(second) in withheld.sources
    assert source(index.oracle) not in withheld.sources


def test_evidence_is_looked_up_in_the_source_and_never_shown_as_a_distractor() -> None:
    index = Index(retrieved=False)
    quote = Passage("a page quoting the oracle passage", f"{OTHER}quote", "reviewed")
    index.hits = [quote, *index.hits]
    pair = QAPair("q", "a", PRIMARY, evidence="oracle passage")
    [withheld] = rag_examples([pair], index, sources=4, oracle_rate=0)
    assert source(quote) not in withheld.sources
    [shown] = rag_examples([pair], index, sources=4, oracle_rate=1)
    assert shown.oracle is not None
    assert shown.sources[shown.oracle - 1] == source(index.oracle)
    with pytest.raises(InputError, match=f"no passage of {PRIMARY} holds the evidence 'absent'"):
        rag_examples([QAPair("q", "a", PRIMARY, evidence="absent")], index)


def test_a_small_index_gives_fewer_sources() -> None:
    index = Index()
    index.hits = [index.oracle]
    [shown] = rag_examples([QAPair("q", "a", PRIMARY)], index, sources=4, oracle_rate=1)
    assert shown == RagExample("q", (source(index.oracle),), "a [1]", 1)
    [withheld] = rag_examples([QAPair("q", "a", PRIMARY)], index, sources=4, oracle_rate=0)
    assert withheld == RagExample("q", (), NO_ANSWER_EN, None)


@pytest.mark.parametrize(("sources", "oracle_rate"), [(0, 0.5), (2, -0.1), (2, 1.5)])
def test_settings_out_of_range_are_refused(sources: int, oracle_rate: float) -> None:
    with pytest.raises(InputError, match="sources must be positive"):
        rag_examples([], Index(), sources=sources, oracle_rate=oracle_rate)


@given(
    st.integers(min_value=1, max_value=6),
    st.floats(min_value=0, max_value=1),
    st.integers(min_value=0, max_value=2**32),
)
def test_every_example_shows_its_cited_source_or_answers_that_none_does(
    sources: int, oracle_rate: float, seed: int
) -> None:
    index = Index()
    pairs = [QAPair("q", "a", PRIMARY)] * 5
    for example in rag_examples(pairs, index, sources=sources, oracle_rate=oracle_rate, seed=seed):
        assert len(example.sources) <= sources
        if example.oracle is None:
            assert PRIMARY not in {s.source_uri for s in example.sources}
            assert example.target == NO_ANSWER_EN
        else:
            assert example.sources[example.oracle - 1].source_uri == PRIMARY
            assert example.target == f"a [{example.oracle}]"


def write_qa(path: Path, *pairs: QAPair) -> Path:
    rows = [
        {"question": p.question, "answer": p.answer, "source_uri": p.source_uri}
        | ({"evidence": p.evidence} if p.evidence else {})
        for p in pairs
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


ON_THE_PRIMARY_PAGE = QAPair(QUESTION, "the registry", PRIMARY, evidence=QUESTION)


def test_answering_examples_are_drawn_from_the_snapshots_index(
    built_lake: Lake, tmp_path: Path
) -> None:
    qa = write_qa(tmp_path / "qa.jsonl", *[ON_THE_PRIMARY_PAGE] * 3)
    answering = answering_examples(
        built_lake.root, built_lake.snapshot, qa, sources=2, oracle_rate=1.0, seed=5
    )
    manifest = json.loads((built_lake.index / "manifest.json").read_text(encoding="utf-8"))
    assert (answering.index_id, answering.embedder) == (manifest["index_id"], manifest["embedder"])
    assert answering.pairs == [ON_THE_PRIMARY_PAGE] * 3
    assert answering.qa_sha256 == hashlib.sha256(qa.read_bytes()).hexdigest()
    assert len(answering.examples) == 3
    for example in answering.examples:
        assert example.oracle is not None
        assert QUESTION in example.sources[example.oracle - 1].text
        assert len(example.sources) == 2
    named = answering_examples(
        built_lake.root,
        built_lake.snapshot,
        qa,
        index=built_lake.index,
        sources=2,
        oracle_rate=1.0,
        seed=5,
    )
    assert named == answering


def test_errors_of_either_process_reach_the_caller(built_lake: Lake, tmp_path: Path) -> None:
    qa = write_qa(tmp_path / "qa.jsonl", QAPair("q", "a", OTHER))
    with pytest.raises(InputError, match=f"no passage of {OTHER} is in the index"):
        answering_examples(built_lake.root, built_lake.snapshot, qa)
    write_qa(qa, QAPair(QUESTION, "the registry", PRIMARY))
    with pytest.raises(InputError, match=f"{PRIMARY} is [0-9]+ passages in the index"):
        answering_examples(built_lake.root, built_lake.snapshot, qa)
    with pytest.raises(SnapshotError, match="has no snapshot"):
        answering_examples(built_lake.root, "0" * 16, qa)
    qa.write_text("\n", encoding="utf-8")
    with pytest.raises(InputError, match=r"qa\.jsonl holds no questions"):
        answering_examples(built_lake.root, built_lake.snapshot, qa)


def tiny_encoder(directory: Path, hidden: int) -> Path:
    """A one-layer BERT whose vectors have ``hidden`` dimensions, saved locally."""
    import torch
    from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

    tokenizer = Tokenizer(models.WordLevel(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    special = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"]
    tokenizer.train_from_iterator(
        [english(21, 600)], trainers.WordLevelTrainer(special_tokens=special)
    )
    fast = PreTrainedTokenizerFast(  # type: ignore[no-untyped-call]
        tokenizer_object=tokenizer,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    )
    fast.save_pretrained(directory)
    torch.manual_seed(0)
    config = BertConfig(
        vocab_size=len(fast),
        hidden_size=hidden,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=64,
    )
    BertModel(config).save_pretrained(directory)
    return directory


def test_an_index_of_a_neural_embedder_is_searched_without_pytorch(
    built_lake: Lake, tmp_path: Path
) -> None:
    from trustpipe.index.embed import TransformerEmbedder

    # The vectors of a neural index, embedded by PyTorch, crash a process that holds faiss
    # on macOS: the queries are embedded here and the retrieval process gets the vectors.
    dimensions = json.loads((built_lake.index / "manifest.json").read_text(encoding="utf-8"))
    encoder = tiny_encoder(tmp_path / "encoder", dimensions["dimensions"])
    index = tmp_path / "index"
    shutil.copytree(built_lake.index, index)
    manifest = json.loads((index / "manifest.json").read_text(encoding="utf-8"))
    manifest["embedder"] = TransformerEmbedder(str(encoder)).spec
    (index / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    qa = write_qa(tmp_path / "qa.jsonl", ON_THE_PRIMARY_PAGE)
    answering = answering_examples(
        built_lake.root, built_lake.snapshot, qa, index=index, sources=2, oracle_rate=1.0
    )
    assert answering.embedder == manifest["embedder"]
    [example] = answering.examples
    assert example.oracle is not None
    assert QUESTION in example.sources[example.oracle - 1].text
    manifest["embedder"] = manifest["embedder"].replace('"revision":"local"', '"revision":"v2"')
    (index / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(SnapshotError, match="which here loads as"):
        answering_examples(built_lake.root, built_lake.snapshot, qa, index=index)
