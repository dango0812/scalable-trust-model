"""Shared fixtures: a tiny base model, and a lake the pipeline itself built from it.

Building the lake runs the real pipeline (land, refine, gold, retrieval index, token files
for the tiny model's tokenizer) once per session, so every test reads files in the exact
formats a training run reads. Tests that change the lake work on a copy.

This process runs PyTorch and must never load faiss (see trustmodel/index.py): work that
needs faiss goes to the ``retrieval`` process, and every test checks that it did.
"""

import json
import multiprocessing
import shutil
import sys
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Protocol

import pytest
from corpus import AT, PAGES, REGISTRY_TOML
from hypothesis import settings
from isolation import build_hashing_index
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from trustpipe.bronze.ingest import land
from trustpipe.gold.policy import GoldPolicy
from trustpipe.gold.stages import build_gold
from trustpipe.gold.tokens import tokenize_snapshot
from trustpipe.lake.schema import Acquisition, RawCapture
from trustpipe.silver.refine import refine_all
from trustpipe.trust.registry import load_registry

from trustmodel.prompt import NO_ANSWER_EN, NO_ANSWER_KO, SYSTEM, Source, user_message

# Property tests run the same examples on every machine and in CI, and leave no example
# database behind in the working tree.
settings.register_profile("repo", derandomize=True, database=None, deadline=None)
settings.load_profile("repo")

EOS = "</s>"


class Retrieval(Protocol):
    def __call__[T](self, function: Callable[..., T], *args: Any) -> T: ...


@pytest.fixture(autouse=True)
def _faiss_stays_out_of_the_training_process() -> Iterator[None]:
    yield
    assert "faiss" not in sys.modules, "faiss was loaded in a process that runs PyTorch"


@pytest.fixture(scope="session")
def retrieval() -> Iterator[Retrieval]:
    """Run a function in one spawned retrieval process, shared by the session."""
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=context) as pool:

        def run[T](function: Callable[..., T], *args: Any) -> T:
            return pool.submit(function, *args).result()

        yield run


@dataclass(frozen=True, slots=True)
class Lake:
    root: Path
    snapshot: str
    index: Path  # the directory of the snapshot's retrieval index


def make_tiny_model(directory: Path) -> Path:
    """A two-layer Llama with a word-level tokenizer over the test corpus, saved locally."""
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    tokenizer = Tokenizer(models.WordLevel(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    special = ["<unk>", "<pad>", "<s>", EOS]
    source = Source("passage", "https://a.example.org/", "primary")
    corpus = [text for _, text in PAGES] + [
        SYSTEM,
        user_message("q", [source]),
        NO_ANSWER_EN,
        NO_ANSWER_KO,
    ]
    tokenizer.train_from_iterator(corpus, trainers.WordLevelTrainer(special_tokens=special))
    fast = PreTrainedTokenizerFast(  # type: ignore[no-untyped-call]
        tokenizer_object=tokenizer,
        unk_token="<unk>",
        pad_token="<pad>",
        bos_token="<s>",
        eos_token=EOS,
    )
    fast.save_pretrained(directory)
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=len(fast),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=1024,
        pad_token_id=fast.pad_token_id,
        bos_token_id=fast.bos_token_id,
        eos_token_id=fast.eos_token_id,
    )
    LlamaForCausalLM(config).save_pretrained(directory)
    return directory


@pytest.fixture(scope="session")
def base_model(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return make_tiny_model(tmp_path_factory.mktemp("base"))


@dataclass(frozen=True, slots=True)
class Hub:
    """A Hugging Face cache on disk: the tiny model as ``name``, with two commits."""

    name: str
    first: str
    second: str
    cache: Path

    def snapshot(self, commit: str) -> Path:
        return self.cache / "models--org--tiny" / "snapshots" / commit

    def release(self, commit: str) -> None:
        """Make a commit the latest one of the model's repository."""
        ref = self.cache / "models--org--tiny" / "refs" / "main"
        ref.parent.mkdir(exist_ok=True)
        ref.write_text(commit, encoding="utf-8")


@pytest.fixture
def hub(tmp_path: Path, base_model: Path, monkeypatch: pytest.MonkeyPatch) -> Hub:
    """The tiny model as the Hub serves it, at the first of its two commits, read offline.

    The second commit only adds a README: what the repository of a real model gets all the
    time, with its weights untouched.
    """
    from huggingface_hub import constants

    made = Hub("org/tiny", "a" * 40, "b" * 40, tmp_path / "hub")
    for commit in (made.first, made.second):
        shutil.copytree(base_model, made.snapshot(commit))
    readme = made.snapshot(made.second) / "README.md"
    readme.write_text("A corrected model card.\n", encoding="utf-8")
    made.release(made.first)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(made.cache))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    return made


class Completions:
    """A stand-in for an OpenAI-compatible server: records requests, replies as told."""

    def __init__(self) -> None:
        self.url = ""
        self.requests: list[tuple[str, dict[str, str], dict[str, Any]]] = []  # path, headers, body
        self.replies: list[tuple[int, bytes]] = []  # status and body of the replies to come

    def reply(self, document: Any, status: int = 200) -> None:
        body = document if isinstance(document, bytes) else json.dumps(document).encode()
        self.replies.append((status, body))

    def answer(self, text: str | None) -> None:
        """Reply to a chat completion with this text."""
        self.reply({"choices": [{"message": {"role": "assistant", "content": text}}]})


@pytest.fixture
def completions() -> Iterator[Completions]:
    served = Completions()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            served.requests.append((self.path, dict(self.headers.items()), body))
            status, reply = served.replies.pop(0)
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    served.url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    yield served
    server.shutdown()
    server.server_close()


@pytest.fixture(scope="session")
def built_lake(
    tmp_path_factory: pytest.TempPathFactory, base_model: Path, retrieval: Retrieval
) -> Lake:
    """Do not change: shared by the session. Take ``lake`` for a copy to change."""
    work = tmp_path_factory.mktemp("built")
    registry_file = work / "sources.toml"
    registry_file.write_text(REGISTRY_TOML, encoding="utf-8")
    root = work / "lake"
    captures = [
        RawCapture.from_bytes(
            text.encode(),
            source_uri=uri,
            fetched_at=AT.replace(second=n),
            acquisition=Acquisition.HTTP_FETCH,
            content_type="text/plain; charset=utf-8",
        )
        for n, (uri, text) in enumerate(PAGES)
    ]
    land(captures, root)
    refine_all(root, load_registry(registry_file))
    snapshot = build_gold(root, GoldPolicy(version="test")).snapshot
    index = retrieval(build_hashing_index, root, snapshot)
    tokenize_snapshot(root, snapshot, base_model / "tokenizer.json", eos_token=EOS)
    return Lake(root, snapshot, index)


@pytest.fixture
def lake(built_lake: Lake, tmp_path: Path) -> Lake:
    """A copy of the built lake that a test may change."""
    root = tmp_path / "lake"
    shutil.copytree(built_lake.root, root)
    return Lake(root, built_lake.snapshot, root / built_lake.index.relative_to(built_lake.root))
