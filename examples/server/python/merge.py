"""Fold a run's adapter into its base model: one model directory any server can load.

    uv run python examples/server/python/merge.py runs/constitution merged/constitution
    uv run trustmodel --lake lake serve <snapshot> --base-model merged/constitution

A server that loads LoRA adapters (vLLM, TGI) needs no merge: it takes the run's
``adapter/`` on top of the base model. A merged directory is for the ones that do not, and
for tools that convert a model to another format (GGUF for llama.cpp and Ollama, ONNX).

The base model is the one the run was trained on, at the commit its manifest records, as
``trustmodel eval`` and ``ask`` load it; ``--base-model`` names the directory it is stored
in on this machine. The weights are merged and written as 32-bit floats: twice the size of
a base stored in 16-bit floats. A server loads them in the type it is told to.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from trustmodel.evaluate import load


def merge(run: Path, output: Path, *, base_model: str | None = None) -> dict[str, Any]:
    """Write the merged model and its tokenizer to ``output``; return what it was made from.

    The same record is written to ``merged_from.json`` in the directory, so a model found
    on a server can be traced to its run: the base model and its commit, and the run's
    whole manifest.
    """
    model, tokenizer, context = load(base_model, run, "cpu")
    merged = model.merge_and_unload()
    merged.save_pretrained(output)
    tokenizer.save_pretrained(output)
    manifest = json.loads((run / "train_manifest.json").read_text(encoding="utf-8"))
    made_from = {
        "base_model": manifest["base_model"],
        "base_revision": context["base_revision"],
        "run": manifest,
    }
    text = json.dumps(made_from, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    (output / "merged_from.json").write_text(text, encoding="utf-8", newline="\n")
    return made_from


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run", type=Path, help="a finished `trustmodel train` run directory")
    parser.add_argument("output", type=Path, help="the directory to write the merged model to")
    parser.add_argument("--base-model", help="the directory the run's base model is stored in")
    args = parser.parse_args(argv)
    made_from = merge(args.run, args.output, base_model=args.base_model)
    report = {
        "merged": str(args.output),
        "base_model": made_from["base_model"],
        "base_revision": made_from["base_revision"],
    }
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
