import json
from pathlib import Path

import pytest
from conftest import EOS, Lake
from trustpipe.gold.tokens import tokenizer_id, tokens_manifest_key

from trustmodel.snapshot import SnapshotError, open_tokens, snapshot_manifest


def tokens_manifest(lake: Lake, tokenizer: Path) -> Path:
    return lake.root / tokens_manifest_key(lake.snapshot, tokenizer_id(tokenizer))


def test_token_windows_come_from_the_base_models_tokenizer(
    built_lake: Lake, base_model: Path
) -> None:
    tokenizer = base_model / "tokenizer.json"
    tokens = open_tokens(built_lake.root, built_lake.snapshot, tokenizer, 384)
    manifest = json.loads(tokens_manifest(built_lake, tokenizer).read_text(encoding="utf-8"))
    assert tokens.tokenizer_sha256 == tokenizer_id(tokenizer)
    assert tokens.manifest_key == tokens_manifest_key(built_lake.snapshot, tokenizer_id(tokenizer))
    assert (tokens.eos_token, tokens.tokens) == (EOS, manifest["tokens"])
    assert len(tokens.windows) == sum((p["count"] - 1) // 383 for p in manifest["parts"]) > 0
    assert all(len(tokens.windows[i]) == 384 for i in range(len(tokens.windows)))


def test_a_snapshot_must_be_in_the_lake(built_lake: Lake, base_model: Path) -> None:
    assert snapshot_manifest(built_lake.root, built_lake.snapshot)["parts"]
    tokenizer = base_model / "tokenizer.json"
    with pytest.raises(SnapshotError, match="has no snapshot 0000000000000000"):
        open_tokens(built_lake.root, "0" * 16, tokenizer, 384)
    with pytest.raises(ValueError, match="16 lower-case hex digits"):
        open_tokens(built_lake.root, "latest", tokenizer, 384)
    with pytest.raises(ValueError, match="seq_len must be at least 2"):
        open_tokens(built_lake.root, built_lake.snapshot, tokenizer, 1)


def test_a_tokenizer_the_snapshot_was_not_tokenized_with_names_the_command(
    built_lake: Lake, base_model: Path, tmp_path: Path
) -> None:
    other = tmp_path / "tokenizer.json"
    other.write_bytes((base_model / "tokenizer.json").read_bytes() + b"\n")
    with pytest.raises(SnapshotError) as error:
        open_tokens(built_lake.root, built_lake.snapshot, other, 384)
    assert f"no token files for tokenizer {tokenizer_id(other)[:12]}" in str(error.value)
    assert (
        f"trustpipe --lake {built_lake.root} tokens {built_lake.snapshot} --tokenizer {other}"
    ) in str(error.value)


def test_a_token_manifest_of_another_tokenizer_is_refused(lake: Lake, base_model: Path) -> None:
    tokenizer = base_model / "tokenizer.json"
    path = tokens_manifest(lake, tokenizer)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    # Same first 12 hex digits, so the same key: the full id tells the two apart.
    manifest["tokenizer_sha256"] = manifest["tokenizer_sha256"][:12] + "0" * 52
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(SnapshotError, match="belongs to another snapshot or tokenizer"):
        open_tokens(lake.root, lake.snapshot, tokenizer, 384)


def test_token_files_must_hold_the_tokens_their_manifest_counts(
    lake: Lake, base_model: Path
) -> None:
    tokenizer = base_model / "tokenizer.json"
    manifest = json.loads(tokens_manifest(lake, tokenizer).read_text(encoding="utf-8"))
    part = manifest["parts"][0]
    file = lake.root / part["tokens"]
    width = file.stat().st_size // part["count"]
    file.write_bytes(file.read_bytes()[:-width])
    expected = f"should hold {part['count']} tokens of {width} bytes, found {file.stat().st_size}"
    with pytest.raises(SnapshotError, match=expected):
        open_tokens(lake.root, lake.snapshot, tokenizer, 384)
    file.unlink()
    with pytest.raises(SnapshotError, match="found no file"):
        open_tokens(lake.root, lake.snapshot, tokenizer, 384)
