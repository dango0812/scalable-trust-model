"""Work that loads faiss, for the spawned retrieval process (see trustmodel/index.py).

The test process runs PyTorch, so it never imports faiss: on macOS the two crash each other.
These functions import the index modules only when they run, in the process the
``retrieval`` fixture hands them to, and return plain values that can cross processes.
"""

from pathlib import Path
from typing import Any


def build_hashing_index(root: Path, snapshot: str, dimensions: int = 384) -> Path:
    from trustpipe.index.build import build_index
    from trustpipe.index.embed import HashingEmbedder

    return build_index(root, snapshot, HashingEmbedder(dimensions)).directory


def index_stage() -> str:
    from trustpipe.index.build import STAGE

    return STAGE


def open_index(directory: Path, snapshot: str) -> dict[str, Any]:
    """The manifest, passage count and embedder of an index as ``open_index`` opens it."""
    from trustmodel.index import open_index

    retriever = open_index(directory, snapshot, {})
    return {
        "manifest": retriever.manifest,
        "passages": len(retriever),
        "spec": retriever.embedder.spec,
        "dimensions": retriever.embedder.dimensions,
    }


def embed_passages_with_query_vectors() -> str:
    from trustmodel.index import QueryVectors

    try:
        QueryVectors("{}", 8, {}).embed_passages(["text"])
    except NotImplementedError as error:
        return str(error)
    raise AssertionError("query vectors embedded a passage")
