"""Evaluation: does a model answer from the sources, cite them, and abstain without them?

Each question of a file is put to the model twice, with sources retrieved from the
snapshot's index the way training examples are drawn (raft.py):

- shown: the passage that holds the answer, among retrieved distractors. The answer is
  right when the output contains the expected answer (letters and digits compared, case,
  spacing and punctuation ignored) and does not abstain; the citation is right when every
  [n] in the output is the number of that passage, and there is at least one.
- withheld: distractors only. The right output is the no-answer sentence.

Decoding is greedy, so a report is reproducible for a model, an adapter and its cases. The
base model without an adapter is the baseline a fine-tune is judged against; both read the
same cases, as the prompts are built with the same tokenizer and seed.
"""

import json
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from trustmodel.errors import InputError
from trustmodel.lora import at_revision, base_revision, default_device, dtype_for, file_sha256
from trustmodel.prompt import Source, end_of_turn, no_answer, prompt_ids
from trustmodel.raft import QAPair, RagExample

REPORT_FORMAT = "trustmodel.evaluation/1"
_CITATION = re.compile(r"\[(\d{1,3})\]")
# Korean statutes separate list items with U+318D, a Hangul letter by its Unicode category.
_INTERPUNCT = str.maketrans("", "", "ㆍ")


@dataclass(frozen=True, slots=True)
class Case:
    """One prompt put to the model and what a right output holds."""

    question: str
    sources: tuple[Source, ...]
    oracle: int | None  # the number of the passage that answers; None when it is withheld
    answer: str


@dataclass(frozen=True, slots=True)
class Outcome:
    question: str
    oracle: int | None
    sources: list[str]  # the source URI of each numbered passage
    answer: str
    output: str
    answered: bool  # shown: the output holds the answer and does not abstain
    cited: bool  # shown: every citation, at least one, is the passage that answers
    abstained: bool  # the output holds the no-answer sentence


def cases(
    pairs: Sequence[QAPair], shown: Sequence[RagExample], withheld: Sequence[RagExample]
) -> list[Case]:
    """Both cases of every question, from examples drawn with oracle rates 1 and 0."""
    if not len(pairs) == len(shown) == len(withheld):
        raise ValueError("one shown and one withheld example per question")
    drawn: list[Case] = []
    for pair, with_answer, without in zip(pairs, shown, withheld, strict=True):
        drawn.append(Case(pair.question, with_answer.sources, with_answer.oracle, pair.answer))
        drawn.append(Case(pair.question, without.sources, None, pair.answer))
    return drawn


def letters(text: str) -> str:
    """The letters and digits of a text, case folded: what answers are compared by."""
    # The interpunct goes first: NFKC turns it into a vowel jamo that is a letter.
    folded = unicodedata.normalize("NFKC", text.translate(_INTERPUNCT)).casefold()
    return "".join(char for char in folded if char.isalnum())


def score(case: Case, output: str) -> Outcome:
    abstained = letters(no_answer(case.question)) in letters(output)
    numbers = [int(number) for number in _CITATION.findall(output)]
    shown = case.oracle is not None
    return Outcome(
        question=case.question,
        oracle=case.oracle,
        sources=[source.source_uri for source in case.sources],
        answer=case.answer,
        output=output,
        answered=shown and not abstained and letters(case.answer) in letters(output),
        cited=shown and bool(numbers) and all(number == case.oracle for number in numbers),
        abstained=abstained,
    )


def _share(flags: list[bool]) -> float:
    return round(sum(flags) / len(flags), 4) if flags else 0.0


def metrics(outcomes: Sequence[Outcome]) -> dict[str, Any]:
    shown = [o for o in outcomes if o.oracle is not None]
    withheld = [o for o in outcomes if o.oracle is None]
    return {
        "shown": {
            "cases": len(shown),
            "answer": _share([o.answered for o in shown]),
            "citation": _share([o.cited for o in shown]),
            "answer_and_citation": _share([o.answered and o.cited for o in shown]),
            "abstained": _share([o.abstained for o in shown]),
        },
        "withheld": {
            "cases": len(withheld),
            "abstained": _share([o.abstained for o in withheld]),
        },
    }


def _check_files(directory: Path, files: dict[str, str], trained_on: str) -> None:
    """Refuse a directory that does not hold the base model's recorded files."""
    for name, digest in files.items():
        path = directory / name
        if not path.is_file():
            raise InputError(f"{directory} is not {trained_on}: it has no {name}")
        if file_sha256(path) != digest:
            raise InputError(f"{directory} is not {trained_on}: its {name} differs")


def load(
    base_model: str | None, run: Path | None, device: str | None = None
) -> tuple[Any, Any, dict[str, Any]]:
    """The model to evaluate, its tokenizer and what names it: a base model, or a run.

    A training run is loaded on the base it was trained on, at the revision its manifest
    records: the same Hugging Face commit, whatever the model's repository holds by now, or
    a directory with the same files.

    ``base_model`` given together with a run says where that base is stored on this machine,
    as a server keeps models elsewhere than the machine that trained: a mounted volume, an
    image without the Hub cache. A directory is accepted when it holds the files the run
    recorded, compared by their SHA-256, whatever else it holds and wherever it is.
    """
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if base_model is None and run is None:
        raise InputError("name a base model, a training run, or a run and where its base is")
    trained: dict[str, Any] | None = None
    if run is not None:
        path = run / "train_manifest.json"
        if not path.is_file():
            raise InputError(f"{run} holds no finished training run (no train_manifest.json)")
        trained = json.loads(path.read_text(encoding="utf-8"))
    name = str(base_model if base_model is not None or trained is None else trained["base_model"])
    recorded = None if trained is None else str(trained["base_revision"])
    files = None if trained is None else trained.get("base_files")
    if trained is not None and files and base_model is not None and Path(name).is_dir():
        _check_files(Path(name), files, f"{trained['base_model']} at {recorded}")
        revision = str(recorded)
    else:
        revision = base_revision(name, recorded)
        if trained is not None and revision != recorded:
            raise InputError(
                f"{run} was trained on {trained['base_model']} at {recorded}; {name} is {revision}"
            )
    device = device or default_device()
    # A directory holds one revision, the one just checked; a Hub model is asked for it.
    pinned = {} if Path(name).is_dir() else at_revision(revision)
    tokenizer = AutoTokenizer.from_pretrained(name, **pinned)
    model: Any = AutoModelForCausalLM.from_pretrained(name, dtype=dtype_for(device), **pinned)
    if run is not None:
        model = PeftModel.from_pretrained(model, str(run / "adapter"))
    model.to(device)
    context = {
        "base_model": name,
        "base_revision": revision,
        "run": None if run is None else str(run),
    }
    return model, tokenizer, context


def stop_ids(configured: int | Sequence[int] | None, tokenizer: Any) -> list[int]:
    """Every token that ends an answer: the model's own, the tokenizer's, the template's.

    The three are one token for most models. Where they differ, an answer that ends with
    any of them has ended.
    """
    own = [configured] if isinstance(configured, int) else list(configured or [])
    known = [*own, tokenizer.eos_token_id, end_of_turn(tokenizer)]
    return sorted({token for token in known if token is not None})


def generate(
    model: Any, tokenizer: Any, drawn: Sequence[Case], *, max_new_tokens: int
) -> list[str]:
    """The greedy output of the model for every case."""
    import torch
    from transformers import GenerationConfig

    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    settings = GenerationConfig(  # type: ignore[no-untyped-call]
        do_sample=False,
        max_new_tokens=max_new_tokens,
        eos_token_id=stop_ids(model.generation_config.eos_token_id, tokenizer) or None,
        pad_token_id=pad,
    )
    # Replaced, not passed: passed, it is merged with the model's sampling defaults.
    model.generation_config = settings
    device = next(model.parameters()).device
    outputs: list[str] = []
    model.eval()
    for case in drawn:
        ids = torch.tensor([prompt_ids(tokenizer, case.question, case.sources)], device=device)
        with torch.inference_mode():
            generated = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids))
        new = generated[0, ids.shape[1] :]
        outputs.append(str(tokenizer.decode(new, skip_special_tokens=True)).strip())
    return outputs


def report(outcomes: Sequence[Outcome], **context: Any) -> dict[str, Any]:
    return {
        "format": REPORT_FORMAT,
        **context,
        "metrics": metrics(outcomes),
        "outcomes": [asdict(outcome) for outcome in outcomes],
    }
