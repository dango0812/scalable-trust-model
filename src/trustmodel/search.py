"""Searching a snapshot's retrieval index from a process that runs PyTorch.

The queries are embedded here, with the embedder the index was built with, and searched
in a spawned retrieval process (index.py) that never imports PyTorch. What comes back are
plain values of this package, so this process never loads faiss, not even to unpickle.
"""

import multiprocessing
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from trustpipe.index.embed import embedder_from_spec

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


def query_vectors(directory: Path, manifest: dict[str, Any], queries: Sequence[str]) -> Vectors:
    """Every distinct query embedded as the index's passages were."""
    embedder = embedder_from_spec(manifest["embedder"])
    if embedder.spec != manifest["embedder"]:
        raise SnapshotError(
            f"the index in {directory} was built with the embedder {manifest['embedder']}, "
            f"which here loads as {embedder.spec}"
        )
    distinct = sorted(set(queries))
    return dict(zip(distinct, embedder.embed_queries(distinct), strict=True))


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
    from trustpipe.lake.schema import TrustTier

    from trustmodel.index import open_index

    retriever = open_index(directory, snapshot, vectors)
    tier = None if min_tier is None else TrustTier(min_tier)
    return [
        [
            Found(h.text, h.source_uri, h.tier, h.license, h.chunk_id, h.score, h.cosine, h.bm25)
            for h in retriever.search(query, k, min_tier=tier)
        ]
        for query in queries
    ]
