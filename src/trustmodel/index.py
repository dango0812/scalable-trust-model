"""The retrieval index of a gold snapshot. Import this module only in a retrieval process.

Retrieval runs faiss; training runs PyTorch. On macOS their wheels each bundle their own
OpenMP runtime, and one process cannot use both: with faiss imported first, PyTorch's first
parallel operation crashes the interpreter, and a faiss search after PyTorch has run aborts
on the second runtime. Retrieval therefore runs in a spawned process that never imports
PyTorch (``trustmodel.train.raft.answering_examples``), and nothing a training process
imports loads faiss. This module imports the pipeline's index modules, and with them faiss,
at the top: importing it is what makes a process a retrieval process.

An index built with a neural embedder embeds queries with PyTorch, so the queries are
embedded before the retrieval process starts and handed to it as vectors (``QueryVectors``).
"""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import numpy.typing as npt
from trustpipe.index.search import Retriever

from trustmodel.snapshot import index_manifest

Vectors = npt.NDArray[np.float32]


class QueryVectors:
    """The index's embedder for queries embedded in advance; it embeds nothing itself."""

    def __init__(self, spec: str, dimensions: int, vectors: Mapping[str, Vectors]) -> None:
        self._spec = spec
        self._dimensions = dimensions
        self._vectors = vectors

    @property
    def spec(self) -> str:
        return self._spec

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed_queries(self, texts: list[str]) -> Vectors:
        return np.stack([self._vectors[text] for text in texts]).astype(np.float32)

    def embed_passages(self, texts: list[str]) -> Vectors:
        raise NotImplementedError("passages were embedded when the index was built")


def open_index(directory: Path, snapshot: str, queries: Mapping[str, Vectors]) -> Retriever:
    """A retriever over an index directory of the snapshot, for the given query vectors."""
    manifest = index_manifest(directory, snapshot)
    embedder = QueryVectors(manifest["embedder"], int(manifest["dimensions"]), queries)
    return Retriever(directory, embedder)
