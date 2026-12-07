"""Command line entry point: ``trustmodel <command> ...``.

Like the pipeline's ``trustpipe``, every command prints one JSON line describing the run,
so runs can be compared and collected as metrics. Errors a user can fix (a snapshot that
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
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from trustpipe.lake.schema import TrustTier

from trustmodel import ask, evaluate
from trustmodel.errors import InputError
from trustmodel.lora import TrainConfig, base_tokenizer_file, resumed_revision, train
from trustmodel.prompt import prompt_ids
from trustmodel.raft import answering_examples
from trustmodel.search import search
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
    run.add_argument("--sources", type=int, default=4, help="sources shown per question")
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
    check.add_argument("--sources", type=int, default=4, help="sources shown per question")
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
    _model_arguments(query)
    query.add_argument(
        "--questions",
        type=Path,
        required=True,
        help="JSON Lines with a question each (answer and source_uri optional)",
    )
    query.add_argument("--output", type=Path, required=True, help="trace file (JSON)")
    query.add_argument(
        "--index", type=Path, help="retrieval index directory (default: the snapshot's own)"
    )
    query.add_argument("--sources", type=int, default=4, help="passages given to the model")
    query.add_argument(
        "--min-tier",
        choices=[tier.value for tier in TrustTier],
        help="answer only from sources trusted at least this much",
    )
    query.add_argument("--max-new-tokens", type=int, default=96, help="longest answer")
    query.add_argument("--device", help="cuda, cpu, mps, ... (default: cuda when available)")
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
    _require_model(args)
    if args.sources < 1 or args.max_new_tokens < 1:
        raise InputError("--sources and --max-new-tokens must be at least 1")
    text = args.questions.read_text(encoding="utf-8")
    questions = ask.parse_questions(text, args.questions.name)
    if not questions:
        raise InputError(f"{args.questions.name} holds no questions")
    manifest, found = search(
        args.lake,
        args.snapshot,
        [q.question for q in questions],
        index=args.index,
        k=args.sources,
        min_tier=args.min_tier,
    )
    model, tokenizer, context = evaluate.load(args.base_model, args.run, args.device)
    drawn = [
        evaluate.Case(q.question, ask.sources(passages), None, "")
        for q, passages in zip(questions, found, strict=True)
    ]
    outputs = evaluate.generate(model, tokenizer, drawn, max_new_tokens=args.max_new_tokens)
    records = [
        ask.trace(q, passages, len(prompt_ids(tokenizer, case.question, case.sources)), output)
        for q, passages, case, output in zip(questions, found, drawn, outputs, strict=True)
    ]
    counts = ask.summary(records)
    document = {
        "format": ask.TRACE_FORMAT,
        "snapshot": args.snapshot,
        "index": {"index_id": manifest["index_id"], "embedder": manifest["embedder"]},
        "model": context,
        "settings": {
            "sources": args.sources,
            "min_tier": args.min_tier,
            "max_new_tokens": args.max_new_tokens,
        },
        "summary": counts,
        "questions": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(document, ensure_ascii=False, indent=2) + "\n"
    args.output.write_text(text, encoding="utf-8", newline="\n")
    return {
        "command": "ask",
        "snapshot": args.snapshot,
        **context,
        **counts,
        "trace": str(args.output),
    }


COMMANDS: dict[str, Callable[[argparse.Namespace], dict[str, Any]]] = {
    "train": _train,
    "eval": _evaluate,
    "ask": _ask,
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
