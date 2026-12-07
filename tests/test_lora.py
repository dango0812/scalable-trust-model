import hashlib
import itertools
import json
import math
import shutil
from pathlib import Path
from typing import Any

import pytest
from conftest import Hub, Lake
from corpus import MIRROR, PAGES, PRIMARY, QUESTION
from hypothesis import given
from hypothesis import strategies as st
from safetensors.torch import load_file
from trustpipe.gold.tokens import TokenWindows

from trustmodel import lora
from trustmodel.errors import InputError
from trustmodel.lora import (
    IGNORE,
    TrainConfig,
    _Batches,
    at_revision,
    base_files,
    base_revision,
    base_tokenizer_file,
    dtype_for,
    encode_example,
    file_sha256,
    resumed_revision,
    train,
)
from trustmodel.prompt import NO_ANSWER_EN, Source
from trustmodel.raft import RagExample
from trustmodel.snapshot import open_tokens

SEQ = 384  # one retrieved passage and its question fit; two do not
PASSAGE = Source(PAGES[0][1][:1100], PRIMARY, "primary")
OTHER = Source(PAGES[2][1][:1100], MIRROR, "reviewed")
ONE = RagExample(QUESTION, (PASSAGE,), "the registry [1]", 1)
WITHHELD = RagExample(QUESTION, (OTHER,), NO_ANSWER_EN, None)
TWO = RagExample(QUESTION, (OTHER, PASSAGE), "the registry [2]", 2)
EXAMPLES = [ONE, WITHHELD]


@pytest.fixture(scope="module")
def windows(built_lake: Lake, base_model: Path) -> TokenWindows:
    tokenizer = base_model / "tokenizer.json"
    return open_tokens(built_lake.root, built_lake.snapshot, tokenizer, SEQ).windows


def config(base_model: Path | str, out: Path, **overrides: Any) -> TrainConfig:
    settings: dict[str, Any] = {
        "steps": 4,
        "batch_size": 2,
        "grad_accum": 2,
        "seq_len": SEQ,
        "learning_rate": 1e-2,
        "warmup_steps": 1,
        "checkpoint_every": 1,
        "log_every": 2,
        "lora_r": 4,
        "lora_alpha": 8,
        **overrides,
    }
    return TrainConfig(base_model=str(base_model), output_dir=out, **settings)


def adapter(out: Path) -> dict[str, Any]:
    return load_file(str(out / "adapter" / "adapter_model.safetensors"))


def log(out: Path) -> list[dict[str, Any]]:
    lines = (out / "train_log.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def strict_json(path: Path) -> Any:
    def refuse(constant: str) -> None:
        raise AssertionError(f"{path.name} holds {constant}, which is not JSON")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=refuse)


def test_training_writes_an_adapter_logs_and_a_manifest(
    tmp_path: Path, base_model: Path, windows: TokenWindows
) -> None:
    out = tmp_path / "run"
    result = train(
        config(base_model, out), windows=windows, examples=EXAMPLES, data={"snapshot": "s"}
    )
    assert (result.steps, result.resumed_from) == (4, 0)
    assert math.isfinite(result.final_loss)
    assert result.final_loss > 0
    assert result.tokens > 0
    assert result.seconds > 0
    assert (result.answering_examples, result.skipped_examples) == (2, 0)
    assert (out / "adapter" / "adapter_config.json").is_file()
    assert (out / "tokenizer" / "tokenizer.json").is_file()
    lines = log(out)
    assert [line["step"] for line in lines] == [2, 4]
    assert set(lines[0]) == {"step", "loss", "lr", "tokens", "seconds", "tokens_per_second"}
    assert lines[0]["tokens"] < lines[1]["tokens"] == result.tokens
    assert lines[1]["tokens_per_second"] > 0
    checkpoints = sorted(p.name for p in (out / "checkpoints").iterdir())
    assert checkpoints == ["step-0000003", "step-0000004"]  # only the latest ones are kept
    manifest = strict_json(out / "train_manifest.json")
    assert manifest["format"] == "trustmodel.training/1"
    assert manifest["base_revision"] == base_revision(str(base_model))
    assert manifest["base_files"] == base_files(str(base_model))
    assert manifest["config"]["output_dir"] == str(out)
    assert manifest["config"]["seq_len"] == SEQ
    assert manifest["data"] == {
        "snapshot": "s",
        "answering_examples": 2,
        "skipped_examples": 0,
        "token_windows": len(windows),
    }
    assert manifest["result"]["tokens"] == result.tokens
    assert set(manifest["versions"]) == {
        "scalable-trust-model",
        "scalable-trust-pipeline",
        "torch",
        "transformers",
        "peft",
    }
    run = strict_json(out / "run.json")
    assert run["base_revision"].startswith("sha256:")
    assert run["data"] == {"snapshot": "s"}
    assert run["token_windows"] == [len(windows), SEQ - 1]
    assert not {"output_dir", "device", "checkpoint_every", "log_every"} & set(run["config"])
    # Text files hold the same bytes wherever the run was trained.
    for name in ("run.json", "train_log.jsonl", "train_manifest.json"):
        assert b"\r" not in (out / name).read_bytes(), name


def test_a_resumed_run_ends_with_the_weights_and_log_of_an_uninterrupted_run(
    tmp_path: Path,
    base_model: Path,
    windows: TokenWindows,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def run(out: Path) -> TrainConfig:
        return config(base_model, out, log_every=1, checkpoint_every=2)

    whole = tmp_path / "whole"
    train(run(whole), windows=windows, examples=EXAMPLES)

    crashed = tmp_path / "crashed"
    step = lora._Batches.step

    def crash_at_the_fourth_step(self: _Batches, number: int) -> list[dict[str, Any]]:
        if number == 3:
            raise RuntimeError("the machine went down")
        return step(self, number)

    monkeypatch.setattr(lora._Batches, "step", crash_at_the_fourth_step)
    with pytest.raises(RuntimeError, match="went down"):
        train(run(crashed), windows=windows, examples=EXAMPLES)
    # Logged up to step 3, checkpointed at step 2; a line was cut off as the machine died.
    assert [line["step"] for line in log(crashed)] == [1, 2, 3]
    with (crashed / "train_log.jsonl").open("a", encoding="utf-8") as file:
        file.write('{"step": 4, "lo')
    monkeypatch.setattr(lora._Batches, "step", step)

    resumed = train(run(crashed), windows=windows, examples=EXAMPLES)
    assert resumed.resumed_from == 2
    first, second = adapter(whole), adapter(crashed)
    assert first.keys() == second.keys()
    assert all(bool((first[k] == second[k]).all()) for k in first)

    def comparable(lines: list[dict[str, Any]]) -> list[tuple[int, float, int]]:
        return [(line["step"], line["loss"], line["tokens"]) for line in lines]

    assert comparable(log(crashed)) == comparable(log(whole))
    assert b"\r" not in (crashed / "train_log.jsonl").read_bytes()  # trimmed, then appended


def test_rerunning_a_finished_run_changes_nothing(
    tmp_path: Path, base_model: Path, windows: TokenWindows, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "run"
    first = train(config(base_model, out), windows=windows, examples=EXAMPLES)
    weights, lines = adapter(out), log(out)
    import torch

    load = torch.load
    loaded: list[Any] = []

    def record(*args: Any, **kwargs: Any) -> Any:
        loaded.append(kwargs.get("map_location"))
        return load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", record)
    again = train(config(base_model, out), windows=windows, examples=EXAMPLES)
    assert loaded == ["cpu"]  # a checkpoint saved on a GPU loads on a machine without one
    assert again.resumed_from == again.steps == 4
    assert (again.final_loss, again.tokens) == (first.final_loss, first.tokens)
    assert again.seconds == pytest.approx(first.seconds)
    assert log(out) == lines
    assert all(bool((weights[k] == adapter(out)[k]).all()) for k in weights)
    assert strict_json(out / "train_manifest.json")["result"]["final_loss"] == first.final_loss


def test_an_output_directory_holds_one_training(
    tmp_path: Path, base_model: Path, windows: TokenWindows
) -> None:
    out = tmp_path / "run"
    train(config(base_model, out, steps=1), windows=windows, examples=EXAMPLES)
    refused = "holds a run with other settings or data"
    # Each refusal changes one thing: a setting, the examples, the data, the windows.
    with pytest.raises(InputError, match=refused):
        train(config(base_model, out, steps=1, seed=1), windows=windows, examples=EXAMPLES)
    with pytest.raises(InputError, match=refused):
        train(config(base_model, out, steps=1), windows=windows, examples=[ONE])
    with pytest.raises(InputError, match=refused):
        train(config(base_model, out, steps=1), windows=windows, examples=EXAMPLES, data={"a": 1})
    with pytest.raises(InputError, match=refused):
        train(config(base_model, out, steps=1), examples=EXAMPLES)
    # Where it runs and how often it reports are not part of a run's identity.
    moved = config(base_model, out, steps=1, log_every=1, checkpoint_every=5, device="cpu")
    assert train(moved, windows=windows, examples=EXAMPLES).resumed_from == 1
    # Checkpoints whose run.json is gone cannot be told apart from another run's.
    (out / "run.json").unlink()
    with pytest.raises(InputError, match=refused):
        train(config(base_model, out, steps=1), windows=windows, examples=EXAMPLES)


def test_a_run_that_stopped_before_its_first_checkpoint_starts_over(
    tmp_path: Path,
    base_model: Path,
    windows: TokenWindows,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = tmp_path / "run"
    step = lora._Batches.step

    def out_of_memory(self: _Batches, number: int) -> list[dict[str, Any]]:
        raise MemoryError("the batch did not fit")

    monkeypatch.setattr(lora._Batches, "step", out_of_memory)
    with pytest.raises(MemoryError):
        train(config(base_model, out, batch_size=8), windows=windows)
    (out / "train_manifest.json").write_text("{}", encoding="utf-8")  # left by an older run
    monkeypatch.setattr(lora._Batches, "step", step)
    smaller = train(config(base_model, out, steps=2, batch_size=1), windows=windows)
    assert smaller.resumed_from == 0
    assert strict_json(out / "run.json")["config"]["batch_size"] == 1
    assert strict_json(out / "train_manifest.json")["result"]["steps"] == 2


def test_training_on_one_kind_of_data(
    tmp_path: Path, base_model: Path, windows: TokenWindows
) -> None:
    only_windows = train(config(base_model, tmp_path / "w", steps=1), windows=windows)
    assert only_windows.tokens == 2 * 2 * (SEQ - 1)  # every token of a window but the first
    assert only_windows.answering_examples == 0
    only_answers = train(config(base_model, tmp_path / "a", steps=2), examples=EXAMPLES)
    assert only_answers.tokens > 0
    with pytest.raises(InputError, match="nothing to train on"):
        train(config(base_model, tmp_path / "n"))


def test_answering_examples_that_do_not_fit_are_left_out_not_cut(
    tmp_path: Path, base_model: Path, windows: TokenWindows
) -> None:
    out = tmp_path / "run"
    result = train(config(base_model, out, steps=1), windows=windows, examples=[ONE, TWO])
    assert (result.answering_examples, result.skipped_examples) == (1, 1)
    assert strict_json(out / "train_manifest.json")["data"]["skipped_examples"] == 1
    with pytest.raises(InputError, match="none of the 1 answering examples fits in seq_len"):
        train(config(base_model, tmp_path / "none", steps=1), examples=[TWO])
    with pytest.raises(InputError, match="token windows of 384 tokens exceed seq_len"):
        train(config(base_model, tmp_path / "long", seq_len=SEQ - 1), windows=windows)
    with pytest.raises(InputError, match="seq_len 2048 exceeds the 1024 positions of the model"):
        train(config(base_model, tmp_path / "wide", seq_len=2048), examples=[ONE])


def test_a_loss_that_is_not_finite_stops_the_run_before_its_update(
    tmp_path: Path,
    base_model: Path,
    windows: TokenWindows,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    step = lora._Batches.step

    def no_targets_at_the_third_step(self: _Batches, number: int) -> list[dict[str, Any]]:
        batches = step(self, number)
        if number == 2:
            for batch in batches:
                batch["labels"][:] = IGNORE  # a mean over no targets is NaN
        return batches

    out = tmp_path / "run"
    monkeypatch.setattr(lora._Batches, "step", no_targets_at_the_third_step)
    with pytest.raises(FloatingPointError, match="step 3: the loss is nan"):
        train(config(base_model, out), windows=windows, examples=EXAMPLES)
    assert sorted(p.name for p in (out / "checkpoints").iterdir()) == [
        "step-0000001",
        "step-0000002",
    ]
    monkeypatch.setattr(lora._Batches, "step", step)
    assert train(config(base_model, out), windows=windows, examples=EXAMPLES).resumed_from == 2


def test_examples_are_encoded_whole_with_the_loss_on_the_answer(base_model: Path) -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(base_model))
    row = encode_example(tokenizer, ONE, SEQ)
    assert row is not None
    ids, labels = row
    answer = tokenizer("the registry [1]", add_special_tokens=False)["input_ids"]
    assert len(ids) == len(labels) <= SEQ
    assert ids[0] == tokenizer.bos_token_id
    assert labels == [IGNORE] * (len(ids) - len(answer) - 1) + [*answer, tokenizer.eos_token_id]
    assert ids[-len(answer) - 1 :] == [*answer, tokenizer.eos_token_id]
    assert encode_example(tokenizer, ONE, len(ids)) == row
    assert encode_example(tokenizer, ONE, len(ids) - 1) is None
    assert encode_example(tokenizer, TWO, SEQ) is None
    tokenizer.chat_template = "{% for m in messages %}{{ m['content'] }} {% endfor %}"
    templated = encode_example(tokenizer, ONE, SEQ)
    assert templated is not None
    assert templated[0][0] != tokenizer.bos_token_id


def test_the_batches_of_a_step_are_fixed_by_seed_and_step(
    base_model: Path, tmp_path: Path, windows: TokenWindows
) -> None:
    import torch
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(base_model))
    answers = [row for row in (encode_example(tokenizer, e, SEQ) for e in EXAMPLES) if row]

    def batches(**overrides: Any) -> list[dict[str, Any]]:
        mixed = _Batches(config(base_model, tmp_path, **overrides), windows, answers, 0)
        return mixed.step(7)

    def same(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> bool:
        return all(torch.equal(x[k], y[k]) for x, y in zip(a, b, strict=True) for k in x)

    assert same(batches(), batches())
    assert not same(batches(), batches(seed=1))
    assert all(bool((b["labels"] != IGNORE).all()) for b in batches(rag_ratio=0.0))
    assert all(bool((b["labels"] == IGNORE).any()) for b in batches(rag_ratio=1.0))
    with pytest.raises(InputError, match="nothing to train on"):
        _Batches(config(base_model, tmp_path), None, [], 0)


def test_a_base_model_is_named_by_its_commit_or_its_files(base_model: Path, tmp_path: Path) -> None:
    local = tmp_path / "local"
    shutil.copytree(base_model, local)
    revision = base_revision(str(local))
    assert revision.startswith("sha256:")
    assert base_revision(str(local)) == revision
    (local / "config.json").write_text(
        (local / "config.json").read_text(encoding="utf-8") + " ", encoding="utf-8"
    )
    assert base_revision(str(local)) != revision  # changed files are another base model
    commit = "7ae557604adf67be50417f59c2c2f167def9a775"
    snapshot = tmp_path / "models--org--name" / "snapshots" / commit  # the Hub cache layout
    shutil.copytree(base_model, snapshot)
    assert base_revision(str(snapshot)) == commit


def test_the_files_of_a_base_model_are_named_by_their_sha256(
    base_model: Path, tmp_path: Path
) -> None:
    files = base_files(str(base_model))
    assert {"config.json", "model.safetensors", "tokenizer.json"} <= set(files)
    assert (
        files["config.json"]
        == hashlib.sha256((base_model / "config.json").read_bytes()).hexdigest()
    )
    assert file_sha256(base_model / "model.safetensors") == files["model.safetensors"]
    local = tmp_path / "local"
    shutil.copytree(base_model, local)
    (local / "onnx").mkdir()  # only the files a model is loaded from: those at the top
    (local / "onnx" / "model.onnx").write_bytes(b"another format")
    assert base_files(str(local)) == files


def test_a_changed_base_model_is_not_resumed(
    tmp_path: Path, base_model: Path, windows: TokenWindows
) -> None:
    local, out = tmp_path / "base", tmp_path / "run"
    shutil.copytree(base_model, local)
    train(config(local, out, steps=1), windows=windows)
    assert train(config(local, out, steps=1), windows=windows).resumed_from == 1
    (local / "README.md").write_text("Retrained weights.", encoding="utf-8")
    with pytest.raises(InputError, match="holds a run with other settings or data"):
        train(config(local, out, steps=1), windows=windows)


def test_a_run_stays_on_the_commit_of_the_base_model_it_started_on(
    tmp_path: Path, hub: Hub, base_model: Path, windows: TokenWindows
) -> None:
    out = tmp_path / "run"
    train(config(hub.name, out, steps=2), windows=windows, examples=EXAMPLES)
    assert strict_json(out / "run.json")["base_revision"] == hub.first
    manifest = strict_json(out / "train_manifest.json")
    assert manifest["base_revision"] == hub.first
    assert manifest["base_files"] == base_files(str(hub.snapshot(hub.first)))
    weights = adapter(out)

    hub.release(hub.second)  # the repository of the base model gets a commit
    assert base_revision(hub.name) == hub.second
    assert base_revision(hub.name, hub.first) == hub.first
    assert resumed_revision(config(hub.name, out, steps=2)) == hub.first
    again = train(config(hub.name, out, steps=2), windows=windows, examples=EXAMPLES)
    assert again.resumed_from == 2  # resumed, not refused as a run on another base
    assert strict_json(out / "train_manifest.json")["base_revision"] == hub.first
    assert all(bool((weights[k] == adapter(out)[k]).all()) for k in weights)

    # A new run starts on the latest commit; nothing else resumes on a recorded one.
    new = tmp_path / "new"
    train(config(hub.name, new, steps=1), windows=windows)
    manifest = strict_json(new / "train_manifest.json")
    assert manifest["base_revision"] == hub.second
    assert "README.md" in manifest["base_files"]
    assert resumed_revision(config(hub.name, tmp_path / "none")) is None
    unstarted = tmp_path / "unstarted"
    unstarted.mkdir()
    shutil.copy(out / "run.json", unstarted)  # a run that stopped before its first checkpoint
    assert resumed_revision(config(hub.name, unstarted)) is None
    assert resumed_revision(config(base_model, out)) is None  # the run of another base model
    with pytest.raises(InputError, match="holds a run with other settings or data"):
        train(config(base_model, out, steps=2), windows=windows, examples=EXAMPLES)


def test_a_recorded_revision_names_what_to_load(hub: Hub, base_model: Path) -> None:
    assert at_revision(hub.first) == {"revision": hub.first}
    assert at_revision(None) == at_revision(base_revision(str(base_model))) == {}
    hub.release(hub.second)
    assert base_tokenizer_file(hub.name) == hub.snapshot(hub.second) / "tokenizer.json"
    recorded = base_tokenizer_file(hub.name, hub.first)
    assert recorded == hub.snapshot(hub.first) / "tokenizer.json"
    missing = "c" * 40  # a commit that is not on this machine, which is offline
    with pytest.raises(InputError, match=f"cannot load org/tiny at {missing}: We couldn't connect"):
        base_revision(hub.name, missing)
    with pytest.raises(OSError, match="couldn't connect"):  # no commit to name: as it is
        base_revision("org/absent")


def test_gpus_with_bfloat16_train_in_it(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    assert dtype_for("cuda:1") is torch.bfloat16
    assert dtype_for("mps") is dtype_for("cpu") is torch.float32
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    assert dtype_for("cuda") is torch.float32


def test_the_base_models_tokenizer_file_is_found(base_model: Path, tmp_path: Path) -> None:
    assert base_tokenizer_file(str(base_model)) == base_model / "tokenizer.json"
    with pytest.raises(InputError, match=r"has no tokenizer\.json"):
        base_tokenizer_file(str(tmp_path))


@pytest.mark.parametrize(
    "setting",
    [
        {"steps": 0},
        {"batch_size": 0},
        {"grad_accum": 0},
        {"lora_r": 0},
        {"checkpoint_every": 0},
        {"log_every": 0},
        {"seq_len": 1},
        {"warmup_steps": -1},
        {"learning_rate": 0.0},
        {"min_lr_ratio": 1.5},
        {"rag_ratio": -0.1},
        {"lora_dropout": 1.0},
        {"lora_alpha": 0},
        {"seed": -1},
    ],
)
def test_settings_out_of_range_are_refused(setting: dict[str, Any]) -> None:
    with pytest.raises(InputError, match="must be"):
        TrainConfig("m", Path("o"), **setting)


def test_the_learning_rate_warms_up_then_decays() -> None:
    schedule = TrainConfig(
        "m", Path("o"), steps=110, warmup_steps=10, learning_rate=1.0, min_lr_ratio=0.1
    )
    assert schedule.learning_rate_at(0) == pytest.approx(0.1)
    assert schedule.learning_rate_at(9) == pytest.approx(1.0)
    assert schedule.learning_rate_at(60) == pytest.approx(0.55)
    assert schedule.learning_rate_at(110) == pytest.approx(0.1)


@given(
    st.integers(min_value=1, max_value=300),
    st.integers(min_value=0, max_value=60),
    st.floats(min_value=0, max_value=1),
)
def test_the_learning_rate_rises_then_falls_between_floor_and_peak(
    steps: int, warmup: int, floor: float
) -> None:
    schedule = TrainConfig(
        "m", Path("o"), steps=steps, warmup_steps=warmup, learning_rate=1.0, min_lr_ratio=floor
    )
    rates = [schedule.learning_rate_at(step) for step in range(steps)]
    rising, falling = rates[:warmup], rates[warmup:]
    assert all(0 < rate <= 1.0 for rate in rates)
    assert rising == sorted(rising)
    assert all(later <= earlier + 1e-12 for earlier, later in itertools.pairwise(falling))
    assert all(rate >= floor - 1e-12 for rate in falling)
