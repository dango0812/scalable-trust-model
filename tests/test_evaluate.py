import json
import re
import shutil
from pathlib import Path
from typing import Any

import pytest
from conftest import EOS, Hub, Lake
from corpus import PRIMARY, QUESTION

from trustmodel.cli import main
from trustmodel.errors import InputError
from trustmodel.evaluate import Case, cases, generate, load, metrics, score, stop_ids
from trustmodel.lora import TrainConfig, _load_model, _save_adapter, base_files, base_revision
from trustmodel.prompt import NO_ANSWER_EN, NO_ANSWER_KO, Source
from trustmodel.raft import QAPair, RagExample

ONE = Source("대통령의 임기는 5년으로 하며, 중임할 수 없다.", "https://a.example.org/70", "primary")
TWO = Source("국회의원의 임기는 4년으로 한다.", "https://a.example.org/42", "primary")
TERM = Case("대통령의 임기는 몇 년인가요?", (TWO, ONE), 2, "5년")
TERM_WITHHELD = Case("대통령의 임기는 몇 년인가요?", (TWO,), None, "5년")


@pytest.mark.parametrize(
    ("output", "answered", "cited", "abstained"),
    [
        ("대통령의 임기는 5년입니다 [2]", True, True, False),
        ("5 년 [2] [2]", True, True, False),  # spacing is not compared; one passage, twice
        ("5년 [1]", True, False, False),  # the wrong passage
        ("5년 [2][1]", True, False, False),  # the right one and a wrong one
        ("5년", True, False, False),  # no citation
        ("4년 [2]", False, True, False),
        (f"{NO_ANSWER_KO} 5년", False, False, True),
    ],
)
def test_shown_cases_score_the_answer_its_citation_and_abstention(
    output: str, answered: bool, cited: bool, abstained: bool
) -> None:
    outcome = score(TERM, output)
    assert (outcome.answered, outcome.cited, outcome.abstained) == (answered, cited, abstained)
    assert outcome.sources == [TWO.source_uri, ONE.source_uri]
    assert (outcome.question, outcome.oracle, outcome.answer, outcome.output) == (
        TERM.question,
        2,
        "5년",
        output,
    )


def test_withheld_cases_score_abstention_only() -> None:
    right = score(TERM_WITHHELD, f"{NO_ANSWER_KO}")
    assert (right.answered, right.cited, right.abstained) == (False, False, True)
    wrong = score(TERM_WITHHELD, "5년 [1]")
    assert (wrong.answered, wrong.cited, wrong.abstained) == (False, False, False)


def test_answers_are_compared_by_their_letters_and_digits() -> None:
    freedom = Case("q", (ONE,), 1, "거주ㆍ이전의 자유")
    assert score(freedom, "거주·이전의 자유를 가집니다 [1]").answered
    full_width = "".join(chr(0xFEE0 + ord(c)) for c in "cpu")
    assert score(Case("What runs it?", (ONE,), 1, "CPU"), f"the {full_width} [1]").answered
    assert score(Case("What?", (ONE,), None, "x"), NO_ANSWER_EN.upper()).abstained


def test_metrics_are_shares_of_each_kind_of_case() -> None:
    outcomes = [
        score(TERM, "5년 [2]"),
        score(TERM, "5년"),
        score(TERM_WITHHELD, NO_ANSWER_KO),
        score(TERM_WITHHELD, "5년"),
        score(TERM_WITHHELD, NO_ANSWER_KO),
    ]
    assert metrics(outcomes) == {
        "shown": {
            "cases": 2,
            "answer": 1.0,
            "citation": 0.5,
            "answer_and_citation": 0.5,
            "abstained": 0.0,
        },
        "withheld": {"cases": 3, "abstained": 0.6667},
    }
    assert metrics([])["shown"]["answer"] == 0.0


def test_every_question_is_asked_with_and_without_its_passage() -> None:
    pair = QAPair(TERM.question, "5년", PRIMARY)
    shown = RagExample(TERM.question, (TWO, ONE), "5년 [2]", 2)
    withheld = RagExample(TERM.question, (TWO,), NO_ANSWER_KO, None)
    assert cases([pair], [shown], [withheld]) == [TERM, TERM_WITHHELD]
    with pytest.raises(ValueError, match="one shown and one withheld example per question"):
        cases([pair, pair], [shown], [withheld])


def finished_run(base: Path | str, out: Path, **manifest: Any) -> Path:
    """A run directory holding an untrained adapter and the manifest of a run on ``base``."""
    name = str(base)
    _, model = _load_model(TrainConfig(name, out, lora_r=4), "cpu")
    _save_adapter(model, out / "adapter")
    recorded = {
        "base_model": name,
        "base_revision": base_revision(name),
        "base_files": base_files(name),
        **manifest,
    }
    (out / "train_manifest.json").write_text(json.dumps(recorded), encoding="utf-8")
    return out


def test_a_model_is_loaded_as_a_base_or_as_a_run_on_its_base(
    base_model: Path, tmp_path: Path
) -> None:
    with pytest.raises(InputError, match="name a base model, a training run, or a run and where"):
        load(None, None)
    for base in (None, str(base_model)):
        with pytest.raises(InputError, match="holds no finished training run"):
            load(base, tmp_path)
    revision = base_revision(str(base_model))
    run = finished_run(base_model, tmp_path / "run")
    model, tokenizer, context = load(None, run, "cpu")
    assert context == {"base_model": str(base_model), "base_revision": revision, "run": str(run)}
    assert hasattr(model, "peft_config")
    assert tokenizer.eos_token == EOS
    _, _, alone = load(str(base_model), None)
    assert (alone["run"], alone["base_revision"]) == (None, revision)
    changed = finished_run(base_model, tmp_path / "changed", base_revision="sha256:0")
    refused = f"was trained on {base_model} at sha256:0; {base_model} is {revision}"
    with pytest.raises(InputError, match=re.escape(refused)):
        load(None, changed)


def test_a_run_is_loaded_on_its_base_wherever_that_is_stored(
    base_model: Path, tmp_path: Path
) -> None:
    run = finished_run(base_model, tmp_path / "run")
    revision = base_revision(str(base_model))
    # The server's copy: another path, and a file the training machine never had.
    volume = tmp_path / "models" / "tiny"
    shutil.copytree(base_model, volume)
    (volume / "NOTICE").write_text("Copied by the operator.", encoding="utf-8")
    model, _, context = load(str(volume), run, "cpu")
    assert context == {"base_model": str(volume), "base_revision": revision, "run": str(run)}
    assert hasattr(model, "peft_config")
    trained_on = re.escape(f"{volume} is not {base_model} at {revision}: ")
    (volume / "tokenizer.json").rename(volume / "tokenizer.old")
    with pytest.raises(InputError, match=trained_on + "it has no tokenizer.json"):
        load(str(volume), run)
    (volume / "tokenizer.old").rename(volume / "tokenizer.json")
    with (volume / "model.safetensors").open("ab") as weights:
        weights.write(b"\n")
    with pytest.raises(InputError, match=trained_on + "its model.safetensors differs"):
        load(str(volume), run)
    # A run from before the files were recorded is held to the revision of the directory.
    older = finished_run(base_model, tmp_path / "older", base_files=None)
    assert load(str(base_model), older, "cpu")[2]["base_revision"] == revision
    with pytest.raises(InputError, match=re.escape(f"at {revision}; {volume} is sha256:")):
        load(str(volume), older)


def test_a_run_is_loaded_on_the_commit_it_was_trained_on(hub: Hub, tmp_path: Path) -> None:
    run = finished_run(hub.name, tmp_path / "run")
    hub.release(hub.second)  # the repository of the base model gets a commit
    _, _, context = load(None, run, "cpu")
    assert context == {"base_model": hub.name, "base_revision": hub.first, "run": str(run)}
    assert load(hub.name, None, "cpu")[2]["base_revision"] == hub.second  # alone: the latest
    assert load(hub.name, run, "cpu")[2]["base_revision"] == hub.first
    # Where the base is stored: a directory of the Hub cache, or a copy of one anywhere.
    volume = tmp_path / "volume"
    shutil.copytree(hub.snapshot(hub.first), volume)
    for directory in (hub.snapshot(hub.first), volume):
        _, _, stored = load(str(directory), run, "cpu")
        assert stored == {**context, "base_model": str(directory)}
    # A run from before the files were recorded: the directory is known by its commit only.
    older = finished_run(hub.name, tmp_path / "older", base_revision=hub.first, base_files=None)
    assert load(str(hub.snapshot(hub.first)), older, "cpu")[2]["base_revision"] == hub.first
    latest = hub.snapshot(hub.second)
    refused = f"was trained on org/tiny at {hub.first}; {latest} is {hub.second}"
    with pytest.raises(InputError, match=re.escape(refused)):
        load(str(latest), older)
    # The commit is gone from this machine: the error names it.
    shutil.rmtree(hub.snapshot(hub.first))
    with pytest.raises(InputError, match=f"cannot load org/tiny at {hub.first}"):
        load(None, run)


def test_outputs_are_generated_greedily_for_every_case(base_model: Path) -> None:
    model, tokenizer, _ = load(str(base_model), None, "cpu")
    drawn = [TERM, TERM_WITHHELD]
    outputs = generate(model, tokenizer, drawn, max_new_tokens=4)
    assert len(outputs) == 2
    assert all(isinstance(output, str) for output in outputs)
    assert generate(model, tokenizer, drawn, max_new_tokens=4) == outputs


class Ends:
    """A tokenizer that ends text with token 9 and has no chat template."""

    chat_template = None
    eos_token_id: int | None = 9


def test_an_answer_ends_with_any_end_token_the_model_has() -> None:
    assert stop_ids(None, Ends()) == [9]
    assert stop_ids(9, Ends()) == [9]
    assert stop_ids([9, 4], Ends()) == [4, 9]
    silent = Ends()
    silent.eos_token_id = None
    assert stop_ids(None, silent) == []


def run_cli(capsys: pytest.CaptureFixture[str], *argv: str) -> dict[str, Any]:
    assert main(list(argv)) == 0
    report: dict[str, Any] = json.loads(capsys.readouterr().out)
    return report


def test_eval_reports_the_base_model_and_a_trained_run(
    built_lake: Lake, base_model: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    qa = tmp_path / "eval.jsonl"
    row = {"question": QUESTION, "answer": "registry", "source_uri": PRIMARY, "evidence": QUESTION}
    qa.write_text(json.dumps(row) + "\n", encoding="utf-8")
    lake = ["--lake", str(built_lake.root)]
    common = ["--qa", str(qa), "--sources", "1", "--max-new-tokens", "4", "--device", "cpu"]
    baseline = run_cli(
        capsys,
        *lake,
        "eval",
        built_lake.snapshot,
        "--base-model",
        str(base_model),
        "--output",
        str(tmp_path / "base.json"),
        *common,
    )
    assert baseline["command"] == "eval"
    assert baseline["run"] is None
    assert baseline["metrics"]["shown"]["cases"] == baseline["metrics"]["withheld"]["cases"] == 1
    document = json.loads((tmp_path / "base.json").read_text(encoding="utf-8"))
    assert b"\r" not in (tmp_path / "base.json").read_bytes()
    assert document["format"] == "trustmodel.evaluation/1"
    assert document["qa"]["questions"] == 1
    assert document["settings"] == {"sources": 1, "seed": 0, "max_new_tokens": 4}
    assert [o["oracle"] for o in document["outcomes"]] == [1, None]
    assert document["outcomes"][0]["sources"] == [PRIMARY]
    run = tmp_path / "run"
    train = ["train", built_lake.snapshot, "--base-model", str(base_model), "--output", str(run)]
    run_cli(capsys, *lake, *train, "--steps", "1", "--seq-len", "384", "--lora-r", "4")
    trained = run_cli(
        capsys,
        *lake,
        "eval",
        built_lake.snapshot,
        "--run",
        str(run),
        "--output",
        str(tmp_path / "reports" / "run.json"),
        *common,
    )
    assert (trained["run"], trained["base_model"]) == (str(run), str(base_model))
    assert (tmp_path / "reports" / "run.json").is_file()
    with pytest.raises(SystemExit):
        main([*lake, "eval", built_lake.snapshot, "--run", str(run), "--output", "o"])
    assert "--qa" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main([*lake, "eval", built_lake.snapshot, "--qa", str(qa), "--output", "o"])
    assert "name the model with --run, --base-model or both" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main([*lake, "eval", "s", "--run", "r", "--qa", "q", "--output", "o", "--seed", "-1"])
    assert "--max-new-tokens must be at least 1 and --seed at least 0" in capsys.readouterr().err
