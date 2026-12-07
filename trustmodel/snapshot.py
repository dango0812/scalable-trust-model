"""Token files of a gold snapshot, opened from the pipeline's lake by snapshot id.

scalable-trust-pipeline writes everything a model is trained on under one lake root:

    _snapshots/<id>.json                               the snapshot manifest
    _snapshots/<id>/tokens-<tokenizer>.json            token files of one tokenizer
    gold/tokens/snapshot=<id>/tokenizer=<id>/...       those token files
    index/snapshot=<id>/embedder=<id>/                 a retrieval index of one embedder

A run names a lake, a snapshot and a base model; the rest is derived. Token files are found
by the SHA-256 of the base model's own ``tokenizer.json``, so a model is only ever trained
on ids of its own vocabulary: a snapshot that was not tokenized with it fails to open, with
the pipeline command that tokenizes it. The pipeline's own reader (``TokenWindows``) reads
the files, so a format change there needs no copy kept in step here.

Nothing here loads faiss: an index is found and its manifest checked from its JSON files,
and only the retrieval process opens it (index.py).
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from trustpipe.gold.tokens import TokenWindows, tokenizer_id, tokens_manifest_key
from trustpipe.lake.layout import index_key, snapshot_key
from trustpipe.lake.receipts import is_committed
from trustpipe.lake.storage import lake_path

from trustmodel.errors import InputError

# trustpipe.index.build.STAGE, whose module imports faiss; a test checks the two agree.
INDEX_STAGE = "index.build"


class SnapshotError(InputError):
    """The lake does not hold what a run needs from a snapshot."""


@dataclass(frozen=True, slots=True)
class Tokens:
    windows: TokenWindows
    manifest_key: str
    tokenizer_sha256: str
    eos_token: str
    tokens: int  # every token of the snapshot, before it is cut into windows


def read_json(path: Path) -> dict[str, Any]:
    document: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return document


def snapshot_manifest(root: Path, snapshot: str) -> dict[str, Any]:
    """The manifest of a gold snapshot; fails when the lake does not hold it."""
    path = lake_path(root, snapshot_key(snapshot))
    if not path.is_file():
        raise SnapshotError(f"the lake {root} has no snapshot {snapshot}")
    return read_json(path)


def open_tokens(root: Path, snapshot: str, tokenizer_file: Path, seq_len: int) -> Tokens:
    """Windows of ``seq_len`` tokens over the snapshot's token files for one tokenizer.

    Each token file is checked against the token count of its manifest, so a truncated or
    replaced file is refused before training reads past its end or trains on other ids.
    """
    if seq_len < 2:
        raise InputError("seq_len must be at least 2")
    snapshot_manifest(root, snapshot)
    identity = tokenizer_id(tokenizer_file)
    key = tokens_manifest_key(snapshot, identity)
    path = lake_path(root, key)
    if not path.is_file():
        raise SnapshotError(
            f"snapshot {snapshot} has no token files for tokenizer {identity[:12]}; "
            f"make them with: trustpipe --lake {root} tokens {snapshot} "
            f"--tokenizer {tokenizer_file} --eos <end-of-text token>"
        )
    manifest = read_json(path)
    # The key holds 12 hex digits of each id; the manifest holds them in full.
    if (manifest["snapshot"], manifest["tokenizer_sha256"]) != (snapshot, identity):
        raise SnapshotError(f"{key} belongs to another snapshot or tokenizer")
    width = np.dtype(manifest["dtype"]).itemsize
    for part in manifest["parts"]:
        file = lake_path(root, part["tokens"])
        size = file.stat().st_size if file.is_file() else None
        if size != part["count"] * width:
            raise SnapshotError(
                f"{part['tokens']} should hold {part['count']} tokens of {width} bytes, "
                f"found {'no file' if size is None else f'{size} bytes'}"
            )
    return Tokens(
        windows=TokenWindows(root, key, seq_len - 1),
        manifest_key=key,
        tokenizer_sha256=identity,
        eos_token=manifest["eos_token"],
        tokens=manifest["tokens"],
    )


def find_index(root: Path, snapshot: str) -> Path:
    """The directory of the snapshot's committed retrieval index, when it has exactly one."""
    snapshot_manifest(root, snapshot)
    # index/snapshot=<id>/ holds one directory per embedder.
    indexes = lake_path(root, index_key(snapshot, "0" * 12, "manifest.json")).parents[1]
    found: list[tuple[Path, str]] = []
    for path in sorted(indexes.glob("embedder=*/manifest.json")):
        manifest = read_json(path)
        # The directory names hold 12 hex digits of the snapshot id; the manifest all 16.
        if manifest["snapshot"] == snapshot and is_committed(
            root, INDEX_STAGE, manifest["index_id"]
        ):
            found.append((path.parent, manifest["embedder"]))
    if not found:
        raise SnapshotError(
            f"snapshot {snapshot} has no retrieval index; build one with: "
            f"trustpipe --lake {root} index {snapshot}"
        )
    if len(found) > 1:
        listing = "; ".join(f"{directory} ({spec})" for directory, spec in found)
        raise SnapshotError(
            f"snapshot {snapshot} has {len(found)} retrieval indexes, choose one: {listing}"
        )
    return found[0][0]


def index_manifest(directory: Path, snapshot: str | None) -> dict[str, Any]:
    """The manifest of an index directory, refused unless it was built from the snapshot.

    Without a snapshot the index is taken as it is: a server that is handed an index
    directory serves the snapshot that directory was built from.
    """
    path = directory / "manifest.json"
    if not path.is_file():
        raise SnapshotError(f"{directory} is not a retrieval index (no manifest.json)")
    manifest = read_json(path)
    if snapshot is not None and manifest["snapshot"] != snapshot:
        raise SnapshotError(
            f"the index in {directory} was built from snapshot {manifest['snapshot']}, "
            f"not {snapshot}"
        )
    return manifest
