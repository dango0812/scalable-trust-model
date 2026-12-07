"""LoRA fine-tuning of an open model on gold tokens and retrieval-augmented examples.

Training from scratch is out of reach for one team (Llama 3 used about 16,000 GPUs), so a
public base model is adapted with LoRA (Hu et al., 2021): small low-rank matrices next to
every linear layer are trained while the base weights stay frozen. The result is an adapter
of a few megabytes that serving stacks (transformers, vLLM, TGI) load on top of the base.

Each optimizer step mixes two kinds of micro-batches:

- knowledge: windows of gold tokens (the pipeline's token files), the plain next-token
  objective over trusted text;
- answering: RAFT examples (raft.py), a prompt of numbered sources and a question, with the
  loss on the answer tokens only, so the model learns to answer from sources, cite them
  and say so when they do not hold the answer.

``rag_ratio`` sets the share of answering micro-batches. Each micro-batch weighs the same in
a step, however many target tokens it has, so the ratio is the mix the model is trained on.

No row is longer than ``seq_len`` tokens. An answering example that does not fit is left
out and counted, never cut: a cut prompt could lose the very source its answer cites, and
the model would learn to cite what it was not shown.

Fault tolerance: every ``checkpoint_every`` steps the adapter, the optimizer state and the
step are written to a new directory that is renamed into place when complete, so a crash
never leaves a half-written checkpoint. A restarted run resumes from the latest one. The
batch of step ``s`` is drawn from a generator seeded with ``(seed, s)`` and dropout is
seeded the same way, so a resumed run trains on exactly what an uninterrupted run would,
and ends with the same weights bit for bit where the kernels are deterministic (CPU). The
learning rate is a pure function of the step (linear warmup, cosine decay). ``run.json``
holds every setting, the base model's revision and the data a run's weights depend on; a run
is only resumed with the same, so an output directory never mixes two trainings. A step
whose loss is not finite stops the run before its update, leaving the last checkpoint sound.

A run stays on the revision of the base model it started on. The Hugging Face commit is
recorded when the run starts, and resuming, evaluating and serving load that commit again,
not the latest: any later commit to the model's repository, a corrected README included,
would otherwise turn a run's checkpoints and adapter into those of another base.

Every ``log_every`` steps one JSON line goes to ``train_log.jsonl`` (loss, learning rate,
target tokens, cumulative seconds, tokens per second since the last line); a resumed run
first drops the lines past its checkpoint. The finished adapter, the tokenizer and
``train_manifest.json`` (configuration, data, versions and the SHA-256 of the base model's
files) are written to ``output_dir``; the manifest is written last, so its presence marks a
complete run. The text files of a run are UTF-8 with LF line endings on every platform.
"""

import dataclasses
import hashlib
import json
import math
import shutil
import time
from collections.abc import Iterator
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any, cast

import numpy as np
from trustpipe.gold.tokens import TokenWindows

from trustmodel.errors import InputError
from trustmodel.prompt import prompt_ids
from trustmodel.raft import RagExample

IGNORE = -100
MANIFEST_FORMAT = "trustmodel.training/1"
KEEP_CHECKPOINTS = 2
# Settings that change how a run is observed or where it runs, not the weights it ends with.
_UNTRACKED = frozenset({"output_dir", "device", "checkpoint_every", "log_every"})


@dataclass(frozen=True, slots=True)
class TrainConfig:
    base_model: str
    output_dir: Path
    steps: int = 1000
    batch_size: int = 4
    grad_accum: int = 4
    # Four retrieved passages of about 300 tokens each, the question and the answer fit.
    seq_len: int = 2048
    learning_rate: float = 2e-4
    warmup_steps: int = 50
    min_lr_ratio: float = 0.1
    rag_ratio: float = 0.5
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    checkpoint_every: int = 200
    log_every: int = 10
    seed: int = 0
    device: str | None = None

    def __post_init__(self) -> None:
        positive = (
            "steps",
            "batch_size",
            "grad_accum",
            "lora_r",
            "lora_alpha",
            "checkpoint_every",
            "log_every",
        )
        if not all(getattr(self, name) >= 1 for name in positive):
            raise InputError(f"{', '.join(positive)} must be at least 1")
        if self.seq_len < 2 or min(self.warmup_steps, self.seed) < 0 or self.learning_rate <= 0:
            raise InputError(
                "seq_len must be at least 2, warmup_steps and seed at least 0, learning_rate > 0"
            )
        if not (0 <= self.min_lr_ratio <= 1 and 0 <= self.rag_ratio <= 1):
            raise InputError("min_lr_ratio and rag_ratio must be within [0, 1]")
        if not 0 <= self.lora_dropout < 1:
            raise InputError("lora_dropout must be at least 0 and below 1")

    def learning_rate_at(self, step: int) -> float:
        if step < self.warmup_steps:
            return self.learning_rate * (step + 1) / self.warmup_steps
        span = max(1, self.steps - self.warmup_steps)
        progress = min(1.0, (step - self.warmup_steps) / span)
        floor = self.learning_rate * self.min_lr_ratio
        return floor + (self.learning_rate - floor) * 0.5 * (1 + math.cos(math.pi * progress))


@dataclass(frozen=True, slots=True)
class TrainResult:
    output_dir: Path
    steps: int
    resumed_from: int
    final_loss: float
    tokens: int  # target tokens the loss was computed on, over the whole run
    seconds: float  # training time over the whole run, resumes included
    answering_examples: int
    skipped_examples: int  # answering examples longer than seq_len, left out


Row = tuple[list[int], list[int]]  # (input ids, labels)


def hub_commit(revision: str) -> str | None:
    """The Hugging Face commit a revision names; None for the hash of a local directory."""
    return None if revision.startswith("sha256:") else revision


def at_revision(revision: str | None) -> dict[str, str]:
    """The ``from_pretrained`` arguments that load a model at a recorded revision."""
    commit = hub_commit(revision) if revision is not None else None
    return {} if commit is None else {"revision": commit}


def base_tokenizer_file(base_model: str, revision: str | None = None) -> Path:
    """The tokenizer.json of a base model (a local directory or a Hugging Face model id)."""
    from transformers.utils.hub import cached_file

    path = cached_file(
        base_model,
        "tokenizer.json",
        _raise_exceptions_for_missing_entries=False,
        **at_revision(revision),
    )
    if path is None:
        raise InputError(f"{base_model} has no tokenizer.json (a fast tokenizer is required)")
    return Path(path)


def _config_file(base_model: str, revision: str | None) -> str:
    """The config.json of a base model at a revision, downloaded where it is not cached."""
    from transformers.utils.hub import cached_file

    pinned = at_revision(revision)
    try:
        path = cached_file(base_model, "config.json", **pinned)
    except OSError as error:
        if not pinned:
            raise
        # The library's message names neither the model nor the commit that is missing.
        reason = str(error).splitlines()[0]
        raise InputError(f"cannot load {base_model} at {pinned['revision']}: {reason}") from error
    return cast(str, path)


def base_revision(base_model: str, revision: str | None = None) -> str:
    """What names the base model's files exactly.

    The Hugging Face commit they are loaded from: the one a run recorded (``revision``), or
    the latest. For a directory of one's own, the SHA-256 of every file in it (path, size
    and bytes), so changed weights are a new base.
    """
    from transformers.utils.hub import extract_commit_hash

    commit = extract_commit_hash(_config_file(base_model, revision), None)
    if commit:
        return commit
    root = Path(base_model)
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(f"{path.relative_to(root).as_posix()}\0{path.stat().st_size}\0".encode())
        for block in _blocks(path):
            digest.update(block)
    return f"sha256:{digest.hexdigest()}"


def _blocks(path: Path) -> Iterator[bytes]:
    with path.open("rb") as file:
        yield from iter(lambda: file.read(1 << 20), b"")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    for block in _blocks(path):
        digest.update(block)
    return digest.hexdigest()


def base_files(base_model: str, revision: str | None = None) -> dict[str, str]:
    """The SHA-256 of every file at the top of the base model's directory, by name.

    Those are the files a model is loaded from: its configuration, weights and tokenizer.
    A run records them, so a copy of the base in any other directory (a server's model
    volume, an image without the Hub cache) can be checked to be the base it was trained on.
    For a Hugging Face model the directory is the cached snapshot of the commit, which
    holds what has been downloaded: call this after the model and tokenizer are loaded.
    """
    root = Path(_config_file(base_model, revision)).parent
    return {path.name: file_sha256(path) for path in sorted(root.iterdir()) if path.is_file()}


def encode_example(tokenizer: Any, example: RagExample, seq_len: int) -> Row | None:
    """Prompt and answer tokens, the loss on the answer and end-of-text; None if too long."""
    prompt = prompt_ids(tokenizer, example.question, example.sources)
    answer = tokenizer(example.target, add_special_tokens=False)
    answer_ids: list[int] = [*answer["input_ids"], tokenizer.eos_token_id]
    if len(prompt) + len(answer_ids) > seq_len:
        return None
    return prompt + answer_ids, [IGNORE] * len(prompt) + answer_ids


def _collate(rows: list[Row], pad: int) -> dict[str, Any]:
    import torch

    width = max(len(ids) for ids, _ in rows)
    ids = torch.full((len(rows), width), pad, dtype=torch.long)
    labels = torch.full((len(rows), width), IGNORE, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for i, (row_ids, row_labels) in enumerate(rows):
        ids[i, : len(row_ids)] = torch.tensor(row_ids)
        labels[i, : len(row_labels)] = torch.tensor(row_labels)
        mask[i, : len(row_ids)] = 1
    return {"input_ids": ids, "labels": labels, "attention_mask": mask}


class _Batches:
    """The micro-batches of a step, a pure function of (seed, step)."""

    def __init__(
        self, config: TrainConfig, windows: TokenWindows | None, answers: list[Row], pad: int
    ) -> None:
        if (windows is None or len(windows) == 0) and not answers:
            raise InputError("nothing to train on: no token windows and no answering examples")
        self.config = config
        self.windows = windows if windows is not None and len(windows) > 0 else None
        self.answers = answers
        self.pad = pad

    def step(self, step: int) -> list[dict[str, Any]]:
        generator = np.random.default_rng([self.config.seed, step])
        batches = []
        windows = self.windows
        for _ in range(self.config.grad_accum):
            if windows is None or (self.answers and generator.random() < self.config.rag_ratio):
                picks = generator.integers(0, len(self.answers), self.config.batch_size)
                rows = [self.answers[int(i)] for i in picks]
            else:
                picks = generator.integers(0, len(windows), self.config.batch_size)
                tokens = [[int(t) for t in windows[int(i)]] for i in picks]
                rows = [(window, window) for window in tokens]
            batches.append(_collate(rows, self.pad))
        return batches


def _checkpoints(directory: Path) -> list[tuple[int, Path]]:
    """Complete checkpoints (renamed into place) as (step, path), oldest first."""
    names = [p for p in directory.glob("step-*") if p.is_dir()]
    found = [(int(p.name[5:]), p) for p in names if p.name[5:].isdigit()]
    return sorted(found)


def _save_adapter(model: Any, directory: Path) -> None:
    """Write the LoRA weights and their configuration.

    No embedding layer is trained, so none is saved. Left to decide that by itself, PEFT
    looks the base model up on the Hub at every save, which a training run must not need.
    """
    model.save_pretrained(directory, save_embedding_layers=False)


def _save_checkpoint(
    model: Any, optimizer: Any, directory: Path, step: int, state: dict[str, Any]
) -> None:
    import torch

    final = directory / f"step-{step:07d}"
    partial = directory / f"{final.name}.partial"
    shutil.rmtree(partial, ignore_errors=True)
    _save_adapter(model, partial)
    torch.save(optimizer.state_dict(), partial / "optimizer.pt")
    (partial / "trainer.json").write_text(json.dumps({"step": step, **state}), encoding="utf-8")
    partial.rename(final)
    for _, old in _checkpoints(directory)[:-KEEP_CHECKPOINTS]:
        shutil.rmtree(old)


def default_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def dtype_for(device: str) -> Any:
    """bfloat16 on GPUs that support it, float32 elsewhere."""
    import torch

    if device.startswith("cuda") and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32


def _load_model(config: TrainConfig, device: str, revision: str | None = None) -> tuple[Any, Any]:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    pinned = at_revision(revision)
    tokenizer = AutoTokenizer.from_pretrained(config.base_model, **pinned)
    model: Any = AutoModelForCausalLM.from_pretrained(
        config.base_model, dtype=dtype_for(device), **pinned
    )
    model.to(device)
    torch.manual_seed(config.seed)
    lora = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    return tokenizer, get_peft_model(model, lora)


def _settings(config: TrainConfig) -> dict[str, Any]:
    return {k: str(v) if isinstance(v, Path) else v for k, v in dataclasses.asdict(config).items()}


def resumed_revision(config: TrainConfig) -> str | None:
    """The Hugging Face commit the run in ``output_dir`` started on, when it can be resumed.

    None for a directory without checkpoints, for a run on another base model and for a
    base that is a local directory, which is named by its files as they are now.
    """
    path = config.output_dir / "run.json"
    if not path.is_file() or not _checkpoints(config.output_dir / "checkpoints"):
        return None
    stored = json.loads(path.read_text(encoding="utf-8"))
    if stored["config"]["base_model"] != config.base_model:
        return None
    return hub_commit(stored["base_revision"])


def _claim_run(
    config: TrainConfig,
    revision: str,
    windows: TokenWindows | None,
    answers: list[Row],
    data: dict[str, Any],
) -> None:
    """Check that the checkpoints in ``output_dir`` are this run's, or start it afresh.

    With no checkpoint there is nothing to resume: a run that stopped before its first one
    (a setting out of range, too little memory) starts over with whatever settings it gets.
    """
    digest = hashlib.sha256()
    for row in answers:
        digest.update(json.dumps(row).encode() + b"\n")
    identity = json.loads(
        json.dumps(
            {
                "config": {k: v for k, v in _settings(config).items() if k not in _UNTRACKED},
                "base_revision": revision,
                "data": data,
                "token_windows": [len(windows), windows.length] if windows else None,
                "answering_sha256": digest.hexdigest(),
            },
            sort_keys=True,
        )
    )
    path = config.output_dir / "run.json"
    if _checkpoints(config.output_dir / "checkpoints"):
        stored = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        if stored != identity:
            raise InputError(
                f"{config.output_dir} holds a run with other settings or data; "
                "resume it with the same ones or train into a new directory"
            )
        return
    (config.output_dir / "train_manifest.json").unlink(missing_ok=True)
    path.write_text(
        json.dumps(identity, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )


def _trim_log(path: Path, step: int) -> None:
    """Drop log lines past ``step`` (the resumed checkpoint), and a line cut off by a crash."""
    if not path.is_file():
        return
    kept: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            if json.loads(line)["step"] <= step:
                kept.append(line + "\n")
        except json.JSONDecodeError:
            continue
    path.write_text("".join(kept), encoding="utf-8", newline="\n")


def train(
    config: TrainConfig,
    *,
    windows: TokenWindows | None = None,
    examples: list[RagExample] | None = None,
    data: dict[str, Any] | None = None,
) -> TrainResult:
    """Fine-tune, resuming from the latest checkpoint in ``output_dir`` if there is one.

    ``data`` describes where the windows and examples came from (snapshot, token files,
    index, question file); it is part of the run's identity and of its manifest.
    """
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    if windows is not None and windows.length >= config.seq_len:
        raise InputError(f"token windows of {windows.length + 1} tokens exceed seq_len")
    device = config.device or default_device()
    revision = base_revision(config.base_model, resumed_revision(config))
    tokenizer, model = _load_model(config, device, revision)
    positions = getattr(model.config, "max_position_embeddings", None)
    if positions is not None and config.seq_len > positions:
        raise InputError(f"seq_len {config.seq_len} exceeds the {positions} positions of the model")
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    encoded = [encode_example(tokenizer, e, config.seq_len) for e in examples or []]
    answers = [row for row in encoded if row is not None]
    if encoded and not answers:
        raise InputError(f"none of the {len(encoded)} answering examples fits in seq_len")
    batches = _Batches(config, windows, answers, pad)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    _claim_run(config, revision, windows, answers, data or {})
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=config.learning_rate, weight_decay=0.0)
    checkpoints = config.output_dir / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    start, tokens, loss_value, earlier = 0, 0, float("nan"), 0.0
    if found := _checkpoints(checkpoints):
        start, latest = found[-1]
        set_peft_model_state_dict(model, load_file(str(latest / "adapter_model.safetensors")))
        # Saved where it ran; load_state_dict moves it next to the parameters of this run.
        state_dict = torch.load(latest / "optimizer.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(state_dict)
        state = json.loads((latest / "trainer.json").read_text(encoding="utf-8"))
        tokens, loss_value, earlier = state["tokens"], state["loss"], state["seconds"]
    log_path = config.output_dir / "train_log.jsonl"
    _trim_log(log_path, start)
    model.train()
    began = time.perf_counter()  # the clock of this process's steps, without model loading
    last_time, last_tokens, seconds = began, tokens, earlier
    with log_path.open("a", encoding="utf-8", newline="\n") as log:
        for step in range(start, config.steps):
            torch.manual_seed(config.seed * 1_000_003 + step)
            rate = config.learning_rate_at(step)
            for group in optimizer.param_groups:
                group["lr"] = rate
            losses = []
            for batch in batches.step(step):
                batch = {k: v.to(device) for k, v in batch.items()}
                loss = model(**batch).loss
                (loss / config.grad_accum).backward()
                losses.append(float(loss.detach()))
                # The first token of a row is never a target: the model predicts from it.
                tokens += int((batch["labels"][:, 1:] != IGNORE).sum())
            loss_value = float(np.mean(losses))
            done = step + 1
            if not math.isfinite(loss_value):
                # Stop before the update: the latest checkpoint still holds sound weights.
                raise FloatingPointError(f"step {done}: the loss is {loss_value}")
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            now = time.perf_counter()
            seconds = earlier + now - began
            if done % config.log_every == 0 or done == config.steps:
                line = {
                    "step": done,
                    "loss": round(loss_value, 6),
                    "lr": rate,
                    "tokens": tokens,
                    "seconds": round(seconds, 3),
                    "tokens_per_second": round(
                        (tokens - last_tokens) / max(now - last_time, 1e-9), 1
                    ),
                }
                log.write(json.dumps(line) + "\n")
                log.flush()
                last_time, last_tokens = now, tokens
            if done % config.checkpoint_every == 0 or done == config.steps:
                state = {"tokens": tokens, "loss": loss_value, "seconds": seconds}
                _save_checkpoint(model, optimizer, checkpoints, done, state)
    _save_adapter(model, config.output_dir / "adapter")
    tokenizer.save_pretrained(config.output_dir / "tokenizer")
    result = TrainResult(
        output_dir=config.output_dir,
        steps=config.steps,
        resumed_from=start,
        final_loss=loss_value,
        tokens=tokens,
        seconds=seconds,
        answering_examples=len(answers),
        skipped_examples=len(encoded) - len(answers),
    )
    _write_manifest(config, revision, result, data or {}, len(windows) if windows else 0)
    return result


def _write_manifest(
    config: TrainConfig, revision: str, result: TrainResult, data: dict[str, Any], windows: int
) -> None:
    manifest = {
        "format": MANIFEST_FORMAT,
        "base_model": config.base_model,
        "base_revision": revision,
        "base_files": base_files(config.base_model, revision),
        "config": _settings(config),
        "data": {
            **data,
            "answering_examples": result.answering_examples,
            "skipped_examples": result.skipped_examples,
            "token_windows": windows,
        },
        "result": {
            "steps": result.steps,
            "resumed_from": result.resumed_from,
            "final_loss": result.final_loss,
            "tokens": result.tokens,
            "seconds": round(result.seconds, 3),
        },
        "versions": {
            name: version(name)
            for name in (
                "scalable-trust-model",
                "scalable-trust-pipeline",
                "torch",
                "transformers",
                "peft",
            )
        },
    }
    path = config.output_dir / "train_manifest.json"
    path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
