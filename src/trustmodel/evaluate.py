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
from trustmodel.prompt import Source, no_answer, prompt_ids
from trustmodel.train.lora import base_revision, default_device, dtype_for
from trustmodel.train.raft import QAPair, RagExample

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


def load(
    base_model: str | None, run: Path | None, device: str | None = None
) -> tuple[Any, Any, dict[str, Any]]:
    """The model to evaluate, its tokenizer and what names it: a base model, or a run.

    A training run is evaluated on top of the base it was trained on, and refused when that
    base has changed since (another Hugging Face commit, other files in the directory).
    """
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if (base_model is None) == (run is None):
        raise InputError("evaluate either a base model or a training run")
    trained: dict[str, Any] | None = None
    if run is not None:
        path = run / "train_manifest.json"
        if not path.is_file():
            raise InputError(f"{run} holds no finished training run (no train_manifest.json)")
        trained = json.loads(path.read_text(encoding="utf-8"))
        base_model = str(trained["base_model"])
    name = str(base_model)
    revision = base_revision(name)
    if trained is not None and trained["base_revision"] != revision:
        raise InputError(
            f"{run} was trained on {name} at {trained['base_revision']}, which is {revision} now"
        )
    device = device or default_device()
    tokenizer = AutoTokenizer.from_pretrained(name)
    model: Any = AutoModelForCausalLM.from_pretrained(name, dtype=dtype_for(device))
    if run is not None:
        model = PeftModel.from_pretrained(model, str(run / "adapter"))
    model.to(device)
    context = {
        "base_model": name,
        "base_revision": revision,
        "run": None if run is None else str(run),
    }
    return model, tokenizer, context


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
        eos_token_id=model.generation_config.eos_token_id or tokenizer.eos_token_id,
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
