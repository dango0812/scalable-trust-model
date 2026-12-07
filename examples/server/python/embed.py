"""Answer questions inside a Python application of your own, with no HTTP in between.

    uv run python examples/server/python/embed.py lake/index/snapshot=<id>/embedder=<id> \
        --run runs/constitution "대통령의 임기는 몇 년인가요?"

An application opens one ``Answerer`` when it starts (``open_answerer``) and calls it from
its request handlers (``reply``), from as many threads as it serves with. The README next
to this file wires the two into FastAPI.

The index is searched in a process of its own, which Python starts by importing the main
module again: open the answerer from a function that runs when the application starts,
never at the top of a module.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from trustmodel.errors import InputError
from trustmodel.serve import Answerer, LocalModel, Model, UpstreamError, served


def open_answerer(
    index: Path,
    *,
    run: Path | None = None,
    base_model: str | None = None,
    api_url: str | None = None,
    api_model: str | None = None,
    device: str | None = None,
    **settings: Any,
) -> Answerer:
    """Open the index and the model once; ``settings`` are those of ``Answerer``.

    With ``api_url`` the model stays on an OpenAI-compatible server (vLLM, TGI) and only
    its tokenizer is read here; without, it is loaded in this process.
    """
    model: Model
    if api_url is None:
        model = LocalModel(base_model, run, device)
    else:
        key = os.environ.get("TRUSTMODEL_API_KEY") or None
        model = served(api_url, api_model or "default", base_model, run, api_key=key)
    return Answerer(index, model, **settings)


def reply(answerer: Answerer, question: str, **settings: Any) -> tuple[int, dict[str, Any]]:
    """The HTTP status and body an application answers a question with.

    The body is what a page needs to show an answer with its sources. The full record,
    with every passage and its scores, is ``answerer.answer(question).record``.
    """
    try:
        answered = answerer.answer(question, **settings)
    except InputError as error:  # the request can be corrected: an empty question, a bad tier
        return 400, {"error": str(error)}
    except UpstreamError as error:  # the server that generates did not answer
        return 502, {"error": str(error)}
    record = answered.record
    passages = {passage["n"]: passage for passage in record["retrieval"]["passages"]}
    return 200, {
        "answer": record["generation"]["output"],
        "abstained": record["answer"]["abstained"],
        "citations": [
            {**citation, "text": passages[citation["n"]]["text"]}
            for citation in record["answer"]["citations"]
        ],
        "seconds": round(answered.retrieval_seconds + answered.generation_seconds, 3),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("index", type=Path, help="retrieval index directory")
    parser.add_argument("question", nargs="+", help="questions to answer")
    parser.add_argument("--run", type=Path, help="a finished `trustmodel train` run directory")
    parser.add_argument("--base-model", help="a base model alone, or where a run's base is stored")
    parser.add_argument("--api-url", help="generate with an OpenAI-compatible server instead")
    parser.add_argument("--api-model", help="the name that server knows the model by")
    parser.add_argument("--device", help="cuda, cpu, mps, ... (default: cuda when available)")
    parser.add_argument("--max-new-tokens", type=int, default=96, help="longest answer")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # the answers are UTF-8 on every platform
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    with open_answerer(
        args.index,
        run=args.run,
        base_model=args.base_model,
        api_url=args.api_url,
        api_model=args.api_model,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
    ) as answerer:
        for question in args.question:
            status, body = reply(answerer, question)
            print(json.dumps({"status": status, "question": question, **body}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
