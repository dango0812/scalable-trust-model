"""Searching a snapshot's retrieval index from a process that runs PyTorch.

The queries are embedded here, with the embedder the index was built with, and searched
in a spawned retrieval process (index.py) that never imports PyTorch. What comes back are
plain values of this package, so this process never loads faiss, not even to unpickle.

``search`` opens the index for one batch of queries and closes it, which suits a command
that runs once. ``Retrieval`` keeps the index open in a retrieval process that stays, and
the embedder loaded in this one, for a process that answers one question after another.
"""

import multiprocessing
import os
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import numpy as np
import numpy.typing as npt
from trustpipe.index.embed import Embedder, embedder_from_spec
from trustpipe.lake.schema import TrustTier

from trustmodel.errors import InputError
from trustmodel.snapshot import SnapshotError, find_index, index_manifest

Vectors = dict[str, npt.NDArray[np.float32]]


@dataclass(frozen=True, slots=True)
class Found:
    """A retrieved passage with its provenance and scores (the pipeline's ``Hit``)."""

    text: str
    source_uri: str
    tier: str
    license: str
    chunk_id: str
    score: float  # fused reciprocal-rank score
    cosine: float | None  # None when only the keyword search found it
    bm25: float | None  # None when only the dense search found it


def open_manifest(root: Path, snapshot: str, index: Path | None) -> tuple[Path, dict[str, Any]]:
    """The index directory (the snapshot's own unless given) and its checked manifest."""
    directory = index or find_index(root, snapshot)
    return directory, index_manifest(directory, snapshot)


def _embedder(directory: Path, manifest: dict[str, Any]) -> Embedder:
    """The embedder an index was built with, refused when it loads as another one here."""
    embedder = embedder_from_spec(manifest["embedder"])
    if embedder.spec != manifest["embedder"]:
        raise SnapshotError(
            f"the index in {directory} was built with the embedder {manifest['embedder']}, "
            f"which here loads as {embedder.spec}"
        )
    return embedder


def _embed(embedder: Embedder, queries: Sequence[str]) -> Vectors:
    distinct = sorted(set(queries))
    return dict(zip(distinct, embedder.embed_queries(distinct), strict=True))


def query_vectors(directory: Path, manifest: dict[str, Any], queries: Sequence[str]) -> Vectors:
    """Every distinct query embedded as the index's passages were."""
    return _embed(_embedder(directory, manifest), queries)


def checked_tier(min_tier: str | None) -> str | None:
    """A trust tier as a search takes it; one that does not exist is refused by name."""
    tiers = [tier.value for tier in TrustTier]
    if min_tier is not None and min_tier not in tiers:
        raise InputError(f"min_tier must be one of {', '.join(tiers)}")
    return min_tier


def in_retrieval_process[T](function: Callable[..., T], *args: Any) -> T:
    """Run a function of this package in a spawned process, where it may load faiss."""
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=context) as pool:
        return pool.submit(function, *args).result()


def search(
    root: Path,
    snapshot: str,
    queries: Sequence[str],
    *,
    index: Path | None = None,
    k: int = 4,
    min_tier: str | None = None,
) -> tuple[dict[str, Any], list[list[Found]]]:
    """The index's manifest and the best ``k`` passages of every query, hybrid ranked."""
    directory, manifest = open_manifest(root, snapshot, index)
    vectors = query_vectors(directory, manifest, queries)
    found = in_retrieval_process(_search, directory, snapshot, vectors, list(queries), k, min_tier)
    return manifest, found


def _search(
    directory: Path,
    snapshot: str,
    vectors: Vectors,
    queries: list[str],
    k: int,
    min_tier: str | None,
) -> list[list[Found]]:
    """The search of ``search``, run in the retrieval process."""
    from trustmodel.index import open_index

    return _hits(open_index(directory, snapshot, vectors), queries, k, min_tier)


def _hits(retriever: Any, queries: list[str], k: int, min_tier: str | None) -> list[list[Found]]:
    tier = None if min_tier is None else TrustTier(min_tier)
    return [
        [
            Found(h.text, h.source_uri, h.tier, h.license, h.chunk_id, h.score, h.cosine, h.bm25)
            for h in retriever.search(query, k, min_tier=tier)
        ]
        for query in queries
    ]


# What a retrieval process that stays keeps between calls: its retriever, and the query
# vectors that retriever reads. Empty in every other process.
_OPENED: dict[str, Any] = {}


def _leave_with_parent() -> None:
    """End this process when the one that started it is gone.

    A retrieval process that stays waits for its next search. When the process it serves
    is killed, nothing tells it so: it would wait on, holding the index in memory.
    """
    parent = multiprocessing.parent_process()
    if parent is not None:
        parent.join()
        os._exit(1)


def _open(directory: Path, snapshot: str) -> int:
    """Open the index in this retrieval process, for the calls that follow; its passages."""
    from trustmodel.index import open_index

    threading.Thread(target=_leave_with_parent, daemon=True).start()
    vectors: Vectors = {}
    retriever = open_index(directory, snapshot, vectors)
    _OPENED.update(retriever=retriever, vectors=vectors)
    return len(retriever)


def _find(vectors: Vectors, queries: list[str], k: int, min_tier: str | None) -> list[list[Found]]:
    """One search of ``Retrieval``, run in its retrieval process."""
    shared: Vectors = _OPENED["vectors"]
    shared.clear()
    shared.update(vectors)
    return _hits(_OPENED["retriever"], queries, k, min_tier)


class Retrieval:
    """A retrieval index kept open, for a process that answers many questions.

    The index is opened once in a spawned retrieval process, and the embedder of its
    queries is loaded once in this one; a search then costs an embedding and a lookup, not
    the seconds it takes to load both. ``directory`` is all that is read: an index
    directory of a lake, or a copy of one on a server that has no lake.

    ``search`` may be called from several threads. Queries are embedded one caller at a
    time, as an embedding model is not safe to share between threads, and the retrieval
    process searches one call after another. When that process dies (killed, out of
    memory), the next search opens the index in a new one; when this process dies, the
    retrieval process ends too.
    """

    def __init__(self, directory: Path, snapshot: str | None = None) -> None:
        self.directory = directory
        self.manifest = index_manifest(directory, snapshot)
        self._embedder = _embedder(directory, self.manifest)
        self._lock = threading.Lock()
        self._pool = self._start()

    def _start(self) -> ProcessPoolExecutor:
        context = multiprocessing.get_context("spawn")
        pool = ProcessPoolExecutor(max_workers=1, mp_context=context)
        try:
            self.passages: int = pool.submit(
                _open, self.directory, self.manifest["snapshot"]
            ).result()
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise
        return pool

    def search(
        self, queries: Sequence[str], k: int = 4, min_tier: str | None = None
    ) -> list[list[Found]]:
        """The best ``k`` passages of every query, hybrid ranked."""
        if k < 1:
            raise InputError("the number of passages must be at least 1")
        checked_tier(min_tier)
        asked = list(queries)
        with self._lock:
            vectors = _embed(self._embedder, asked)
            pool = self._pool
        try:
            return pool.submit(_find, vectors, asked, k, min_tier).result()
        except BrokenProcessPool:
            with self._lock:
                if self._pool is pool:  # no other thread has replaced it yet
                    pool.shutdown(cancel_futures=True)
                    self._pool = self._start()
                pool = self._pool
            return pool.submit(_find, vectors, asked, k, min_tier).result()

    def close(self) -> None:
        self._pool.shutdown(cancel_futures=True)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
