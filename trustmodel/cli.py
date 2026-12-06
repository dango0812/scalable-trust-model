"""Command line entry point: ``trustmodel <command> ...``.

Like the pipeline's ``trustpipe``, every command prints one JSON line describing the run,
so runs can be compared and collected as metrics. ``serve`` prints one when it starts to
listen and one when it stops. Errors a user can fix (a snapshot that
is not in the lake, token files that were not made, a setting out of range, a file that
cannot be read, a loss that diverged) are printed as one line naming the fix, with exit
status 2; any other error is a fault and keeps its traceback.

Both streams are written in UTF-8 on every platform, so a program that reads the JSON line
reads the same bytes everywhere. Reports and traces are files of UTF-8 with LF line endings
for the same reason: the file a Windows machine writes is the file a Linux machine writes.
"""

import argparse
import dataclasses
import io
import json
import os
import signal
import sys
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from trustpipe.lake.schema import TrustTier

from trustmodel import ask, evaluate
from trustmodel.errors import InputError
from trustmodel.lora import TrainConfig, base_tokenizer_file, resumed_revision, train
from trustmodel.raft import answering_examples
from trustmodel.search import open_manifest
from trustmodel.serve import Answerer, LocalModel, Model, served
from trustmodel.service import Service
from trustmodel.snapshot import open_tokens

_DEFAULTS = {field.name: field.default for field in dataclasses.fields(TrainConfig)}
# TrainConfig settings with a flag each: (name, type, help).
_SETTINGS: tuple[tuple[str, type[int] | type[float], str], ...] = (
    ("steps", int, "optimizer steps"),
    ("batch_size", int, "rows per micro-batch"),
    ("grad_accum", int, "micro-batches per step"),
    ("seq_len", int, "longest row in tokens"),
    ("learning_rate", float, "peak learning rate"),
    ("warmup_steps", int, "steps of linear warmup"),
    ("min_lr_ratio", float, "cosine floor as a share of the peak"),
    ("rag_ratio", float, "share of answering micro-batches (with --qa)"),
    ("lora_r", int, "LoRA rank"),
    ("lora_alpha", int, "LoRA scaling"),
    ("lora_dropout", float, "LoRA dropout"),
    ("checkpoint_every", int, "steps between checkpoints"),
    ("log_every", int, "steps between log lines"),
    ("seed", int, "seed of data order, dropout and LoRA init"),
)


DEFAULT_SOURCES = 4
_AS_TRAINED = f" (default: as many as --run was trained with, else {DEFAULT_SOURCES})"


def _model_arguments(command: argparse.ArgumentParser) -> None:
    """The model of eval and ask: a training run, a base model alone, or both."""
    command.add_argument("--run", type=Path, help="a finished `trustmodel train` run directory")
    command.add_argument(
        "--base-model",
        help="a base model to use alone (Hugging Face id or directory); with --run, where "
        "that run's base model is stored on this machine",
    )


def _require_model(args: argparse.Namespace) -> None:
    if args.run is None and args.base_model is None:
        raise InputError("name the model with --run, --base-model or both")


def _answering_arguments(command: argparse.ArgumentParser) -> None:
    """What ask and serve share: the model, where it generates, and how it is asked."""
    _model_arguments(command)
    command.add_argument(
        "--api-url",
        help="generate with an OpenAI-compatible server (vLLM, TGI, llama.cpp, Ollama) at "
        "this address, such as http://localhost:8000/v1, instead of loading the model here; "
        "its key is read from the environment variable TRUSTMODEL_API_KEY",
    )
    command.add_argument("--api-model", help="the name that server knows the model by")
    command.add_argument(
        "--index", type=Path, help="retrieval index directory (default: the snapshot's own)"
    )
    command.add_argument("--sources", type=int, help=f"passages given to the model{_AS_TRAINED}")
    command.add_argument(
        "--min-tier",
        choices=[tier.value for tier in TrustTier],
        help="answer only from sources trusted at least this much",
    )
    command.add_argument(
        "--min-cosine",
        type=float,
        help="drop passages less similar to the question than this; with none left, the "
        "answer is the no-answer sentence and the model is not asked",
    )
    command.add_argument("--max-new-tokens", type=int, default=96, help="longest answer")
    command.add_argument("--device", help="cuda, cpu, mps, ... (default: cuda when available)")


def _model(args: argparse.Namespace) -> Model:
    _require_model(args)
    if args.api_url is None:
        if args.api_model is not None:
            raise InputError("--api-model is only read with --api-url")
        return LocalModel(args.base_model, args.run, args.device)
    if args.api_model is None:
        raise InputError("--api-url needs --api-model, the name the server knows the model by")
    key = os.environ.get("TRUSTMODEL_API_KEY") or None
    return served(args.api_url, args.api_model, args.base_model, args.run, api_key=key)


def _sources(args: argparse.Namespace) -> int:
    """How many passages a question is asked with: as told, else as the run was trained.

    A run saw a fixed number of numbered sources in every training example. Asked with
    another number by an oversight it still answers, only not as it was trained to, so
    ``--sources`` left out means the number in the run's manifest. A base model alone, and
    a run trained on text without questions, have no number of their own and get four.
    """
    if args.sources is not None:
        return int(args.sources)
    manifest = None if args.run is None else args.run / "train_manifest.json"
    if manifest is not None and manifest.is_file():
        trained = json.loads(manifest.read_text(encoding="utf-8"))["data"]["qa"]
        if trained is not None:
            return int(trained["sources"])
    return DEFAULT_SOURCES


def _check_settings(args: argparse.Namespace) -> None:
    if (args.sources is not None and args.sources < 1) or args.max_new_tokens < 1:
        raise InputError("--sources and --max-new-tokens must be at least 1")
    args.sources = _sources(args)


def _answerer(args: argparse.Namespace) -> Answerer:
    # The lake is checked first: it is a moment's work, and loading a model is not.
    directory, _ = open_manifest(args.lake, args.snapshot, args.index)
    return Answerer(
        directory,
        _model(args),
        snapshot=args.snapshot,
        sources=args.sources,
        min_tier=args.min_tier,
        min_cosine=args.min_cosine,
        max_new_tokens=args.max_new_tokens,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="trustmodel")
    parser.add_argument("--lake", type=Path, default=Path("lake"), help="the pipeline's lake root")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser(
        "train",
        help="fine-tune a base model with LoRA on a gold snapshot",
        description="Fine-tune with LoRA on the snapshot's token files and, given --qa, on "
        "RAFT answering examples drawn from its retrieval index. Re-running the same "
        "command resumes from the latest checkpoint.",
    )
    run.add_argument("snapshot", help="gold snapshot id (printed by `trustpipe gold`)")
    run.add_argument(
        "--base-model", required=True, help="Hugging Face model id or local model directory"
    )
    run.add_argument("--output", type=Path, required=True, help="run directory")
    run.add_argument("--qa", type=Path, help="JSON Lines of question, answer and source_uri")
    run.add_argument(
        "--index", type=Path, help="retrieval index directory (default: the snapshot's own)"
    )
    run.add_argument(
        "--sources", type=int, default=DEFAULT_SOURCES, help="sources shown per question"
    )
    run.add_argument(
        "--oracle-rate", type=float, default=0.8, help="share of questions shown their source"
    )
    for name, kind, text in _SETTINGS:
        flag = "--" + name.replace("_", "-")
        default = _DEFAULTS[name]
        run.add_argument(flag, type=kind, default=default, help=f"{text} (default: {default})")
    run.add_argument("--device", help="cuda, cpu, mps, ... (default: cuda when available)")

    check = commands.add_parser(
        "eval",
        help="measure answers, citations and abstentions on held-out questions",
        description="Put every question to the model twice: with the passage that answers "
        "it among retrieved distractors, and with distractors only. Writes a report of every "
        "output and its scores; the base model alone is the baseline.",
    )
    check.add_argument("snapshot", help="gold snapshot id (printed by `trustpipe gold`)")
    _model_arguments(check)
    check.add_argument("--qa", type=Path, required=True, help="held-out questions (JSON Lines)")
    check.add_argument("--output", type=Path, required=True, help="report file (JSON)")
    check.add_argument(
        "--index", type=Path, help="retrieval index directory (default: the snapshot's own)"
    )
    check.add_argument("--sources", type=int, help=f"sources shown per question{_AS_TRAINED}")
    check.add_argument("--seed", type=int, default=0, help="seed of the oracle's position")
    check.add_argument("--max-new-tokens", type=int, default=64, help="longest answer")
    check.add_argument("--device", help="cuda, cpu, mps, ... (default: cuda when available)")

    query = commands.add_parser(
        "ask",
        help="answer questions through retrieval and a model, keeping every stage's data",
        description="Search the snapshot's index for every question with its embedding "
        "model, answer from the passages found with a language model, and write the trace: "
        "the passages with their source, trust tier and scores, the output, its citations.",
    )
    query.add_argument("snapshot", help="gold snapshot id (printed by `trustpipe gold`)")
    query.add_argument(
        "--questions",
        type=Path,
        required=True,
        help="JSON Lines with a question each (answer and source_uri optional)",
    )
    query.add_argument("--output", type=Path, required=True, help="trace file (JSON)")
    _answering_arguments(query)

    service = commands.add_parser(
        "serve",
        help="answer questions over HTTP, with the index and the model kept open",
        description="Listen for questions and answer each as `ask` does: GET /health, "
        "POST /answer and POST /retrieve, all JSON (see trustmodel/service.py). With "
        "--index the lake is not read: an index directory is all a server needs of it. "
        "Requests need the bearer token in the environment variable TRUSTMODEL_TOKEN, "
        "when it is set.",
    )
    service.add_argument("snapshot", help="gold snapshot id (printed by `trustpipe gold`)")
    service.add_argument(
        "--host", default="127.0.0.1", help="address to listen on (default: this machine only)"
    )
    service.add_argument("--port", type=int, default=8000, help="port to listen on (0: any free)")
    _answering_arguments(service)
    return parser


def _train(args: argparse.Namespace) -> dict[str, Any]:
    config = TrainConfig(
        base_model=args.base_model,
        output_dir=args.output,
        device=args.device,
        **{name: getattr(args, name) for name, _, _ in _SETTINGS},
    )
    if args.qa is not None and config.rag_ratio == 0:
        raise InputError("--qa is never trained on with --rag-ratio 0")
    if args.qa is None and args.index is not None:
        raise InputError("--index is only read with --qa")
    data: dict[str, Any] = {"snapshot": args.snapshot, "tokens": None, "index": None, "qa": None}
    windows = None
    if args.qa is None or config.rag_ratio < 1:
        # A resumed run reads the tokenizer of the commit it started on, like its weights.
        tokenizer = base_tokenizer_file(config.base_model, resumed_revision(config))
        tokens = open_tokens(args.lake, args.snapshot, tokenizer, config.seq_len)
        windows = tokens.windows
        data["tokens"] = {
            "manifest": tokens.manifest_key,
            "tokenizer_sha256": tokens.tokenizer_sha256,
            "eos_token": tokens.eos_token,
            "tokens": tokens.tokens,
        }
    examples = None
    if args.qa is not None:
        answering = answering_examples(
            args.lake,
            args.snapshot,
            args.qa,
            index=args.index,
            sources=args.sources,
            oracle_rate=args.oracle_rate,
            seed=config.seed,
        )
        examples = answering.examples
        data["index"] = {"index_id": answering.index_id, "embedder": answering.embedder}
        data["qa"] = {
            "file": args.qa.name,
            "sha256": answering.qa_sha256,
            "questions": len(answering.pairs),
            "sources": args.sources,
            "oracle_rate": args.oracle_rate,
        }
    result = train(config, windows=windows, examples=examples, data=data)
    return {
        "command": "train",
        "snapshot": args.snapshot,
        "output_dir": str(result.output_dir),
        "steps": result.steps,
        "resumed_from": result.resumed_from,
        "final_loss": result.final_loss,
        "tokens": result.tokens,
        "token_windows": len(windows) if windows is not None else 0,
        "answering_examples": result.answering_examples,
        "skipped_examples": result.skipped_examples,
        "manifest": str(result.output_dir / "train_manifest.json"),
    }


def _evaluate(args: argparse.Namespace) -> dict[str, Any]:
    _require_model(args)
    if args.max_new_tokens < 1 or args.seed < 0:
        raise InputError("--max-new-tokens must be at least 1 and --seed at least 0")
    args.sources = _sources(args)
    draws = [
        answering_examples(
            args.lake,
            args.snapshot,
            args.qa,
            index=args.index,
            sources=args.sources,
            oracle_rate=rate,
            seed=args.seed,
        )
        for rate in (1.0, 0.0)
    ]
    shown, withheld = draws
    drawn = evaluate.cases(shown.pairs, shown.examples, withheld.examples)
    model, tokenizer, context = evaluate.load(args.base_model, args.run, args.device)
    outputs = evaluate.generate(model, tokenizer, drawn, max_new_tokens=args.max_new_tokens)
    outcomes = [evaluate.score(case, output) for case, output in zip(drawn, outputs, strict=True)]
    document = evaluate.report(
        outcomes,
        snapshot=args.snapshot,
        **context,
        index={"index_id": shown.index_id, "embedder": shown.embedder},
        qa={"file": args.qa.name, "sha256": shown.qa_sha256, "questions": len(shown.pairs)},
        settings={
            "sources": args.sources,
            "seed": args.seed,
            "max_new_tokens": args.max_new_tokens,
        },
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(document, ensure_ascii=False, indent=2) + "\n"
    args.output.write_text(text, encoding="utf-8", newline="\n")
    return {
        "command": "eval",
        "snapshot": args.snapshot,
        **context,
        "metrics": document["metrics"],
        "report": str(args.output),
    }


def _ask(args: argparse.Namespace) -> dict[str, Any]:
    _check_settings(args)
    text = args.questions.read_text(encoding="utf-8")
    questions = ask.parse_questions(text, args.questions.name)
    if not questions:
        raise InputError(f"{args.questions.name} holds no questions")
    with _answerer(args) as answerer:
        # Every question is embedded in one batch, then answered in turn.
        found = answerer.retrieve([q.question for q in questions])
        records = [
            answerer.complete(q, passages) for q, passages in zip(questions, found, strict=True)
        ]
        head = answerer.describe()
    counts = ask.summary(records)
    document = {**head, "summary": counts, "questions": records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(document, ensure_ascii=False, indent=2) + "\n"
    args.output.write_text(text, encoding="utf-8", newline="\n")
    return {
        "command": "ask",
        "snapshot": args.snapshot,
        **head["model"],
        **counts,
        "trace": str(args.output),
    }


def _serve(args: argparse.Namespace) -> dict[str, Any]:
    _check_settings(args)
    token = os.environ.get("TRUSTMODEL_TOKEN") or None
    with _answerer(args) as answerer:
        service = Service(answerer, args.host, args.port, token=token, log=sys.stderr)
        try:
            # The line a supervisor waits for: the service is listening.
            started = {"command": "serve", "url": service.url, **answerer.describe()}
            print(json.dumps(started, ensure_ascii=False), flush=True)
            _until_stopped(service)
        finally:
            service.close()
    return {"command": "serve", "snapshot": args.snapshot, "requests": service.requests}


def _until_stopped(service: Service) -> None:
    """Serve until the process is interrupted (Ctrl+C) or asked to end (SIGTERM)."""

    def stop(number: int, frame: Any) -> None:
        raise KeyboardInterrupt

    # Only the main thread of a process receives signals, and only it may ask for them.
    main_thread = threading.current_thread() is threading.main_thread()
    before = signal.signal(signal.SIGTERM, stop) if main_thread else None
    try:
        service.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if main_thread:
            signal.signal(signal.SIGTERM, before)


COMMANDS: dict[str, Callable[[argparse.Namespace], dict[str, Any]]] = {
    "train": _train,
    "eval": _evaluate,
    "ask": _ask,
    "serve": _serve,
}


def _write_utf8() -> None:
    """Make stdout and stderr UTF-8, whatever the platform would choose.

    Windows gives a pipe or a file the ANSI code page of the machine. A question, an answer
    or a path with a character outside it then fails the command at its last line, after
    all the work is done, and a program that reads the JSON line as UTF-8 misreads the rest.
    """
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    _write_utf8()
    parser = _parser()
    args = parser.parse_args(argv)
    started = time.perf_counter()
    try:
        report = COMMANDS[args.command](args)
    except (InputError, FloatingPointError, OSError) as error:
        parser.error(str(error))
    report["duration_ms"] = round((time.perf_counter() - started) * 1000, 3)
    print(json.dumps(report, ensure_ascii=False))
    return 0
