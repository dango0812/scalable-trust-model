"""Finding a snapshot's index needs no faiss; opening one runs in the retrieval process."""

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from conftest import Lake, Retrieval
from isolation import build_hashing_index, embed_passages_with_query_vectors, index_stage
from isolation import open_index as open_isolated

from trustmodel.snapshot import INDEX_STAGE, SnapshotError, find_index, index_manifest


def manifest(directory: Path) -> dict[str, Any]:
    document: dict[str, Any] = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    return document


def rewrite(directory: Path, **fields: Any) -> None:
    document = {**manifest(directory), **fields}
    (directory / "manifest.json").write_text(json.dumps(document), encoding="utf-8")


def test_the_snapshots_index_is_found_and_opened(built_lake: Lake, retrieval: Retrieval) -> None:
    directory = find_index(built_lake.root, built_lake.snapshot)
    assert directory == built_lake.index
    assert index_manifest(directory, built_lake.snapshot) == manifest(directory)
    opened = retrieval(open_isolated, directory, built_lake.snapshot)
    assert opened["manifest"] == manifest(directory)
    assert opened["passages"] == manifest(directory)["chunks"] > 0
    assert opened["spec"] == manifest(directory)["embedder"]
    assert opened["dimensions"] == manifest(directory)["dimensions"]


def test_the_index_stage_is_the_pipelines(retrieval: Retrieval) -> None:
    assert retrieval(index_stage) == INDEX_STAGE


def test_query_vectors_embed_no_passages(retrieval: Retrieval) -> None:
    assert "embedded when the index was built" in retrieval(embed_passages_with_query_vectors)


def test_a_missing_snapshot_or_index_names_the_command(lake: Lake) -> None:
    with pytest.raises(SnapshotError, match="has no snapshot"):
        find_index(lake.root, "0" * 16)
    shutil.rmtree(lake.index)
    with pytest.raises(SnapshotError) as error:
        find_index(lake.root, lake.snapshot)
    assert f"trustpipe --lake {lake.root} index {lake.snapshot}" in str(error.value)


def test_an_index_without_its_receipt_is_not_found(lake: Lake) -> None:
    index_id = manifest(lake.index)["index_id"]
    (lake.root / "_receipts" / "index.build" / f"{index_id}.json").unlink()
    with pytest.raises(SnapshotError, match="has no retrieval index"):
        find_index(lake.root, lake.snapshot)


def test_an_index_of_a_snapshot_with_the_same_prefix_is_not_found(lake: Lake) -> None:
    rewrite(lake.index, snapshot=lake.snapshot[:12] + "ffff")
    with pytest.raises(SnapshotError, match="has no retrieval index"):
        find_index(lake.root, lake.snapshot)


def test_several_indexes_ask_for_a_choice(lake: Lake, retrieval: Retrieval) -> None:
    other = retrieval(build_hashing_index, lake.root, lake.snapshot, 64)
    with pytest.raises(SnapshotError) as error:
        find_index(lake.root, lake.snapshot)
    message = str(error.value)
    assert "has 2 retrieval indexes, choose one" in message
    assert str(lake.index) in message
    assert str(other) in message


def test_an_index_of_another_directory_or_snapshot_is_refused(lake: Lake, tmp_path: Path) -> None:
    with pytest.raises(SnapshotError, match="is not a retrieval index"):
        index_manifest(tmp_path, lake.snapshot)
    rewrite(lake.index, snapshot="f" * 16)
    with pytest.raises(SnapshotError, match=f"from snapshot {'f' * 16}, not {lake.snapshot}"):
        index_manifest(lake.index, lake.snapshot)
