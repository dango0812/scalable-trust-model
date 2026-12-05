from typing import Any

from hypothesis import given
from hypothesis import strategies as st

from trustmodel.prompt import (
    NO_ANSWER_EN,
    NO_ANSWER_KO,
    SYSTEM,
    Source,
    citations,
    no_answer,
    render,
    user_message,
)

SOURCES = (
    Source("passage one", "https://a.example.org/", "primary"),
    Source("two", "https://b.example.org/", "reviewed"),
)


class Plain:
    chat_template: str | None = None

    def apply_chat_template(self, conversation: Any, **kwargs: Any) -> Any:
        raise AssertionError("a tokenizer without a template is never asked to apply one")


class Chat(Plain):
    chat_template: str | None = "template"

    def apply_chat_template(self, conversation: Any, **kwargs: Any) -> Any:
        assert kwargs == {"tokenize": False, "add_generation_prompt": True}
        return "|".join(f"<{m['role']}>{m['content']}" for m in conversation) + "<assistant>"


def test_the_prompt_numbers_sources_and_names_the_no_answer_sentence() -> None:
    message = user_message("신뢰 등급은?", SOURCES)
    assert message.startswith("Sources:\n\n[1] https://a.example.org/ (tier: primary)\npassage one")
    assert "[2] https://b.example.org/ (tier: reviewed)" in message
    assert message.endswith(f"No-answer sentence: {NO_ANSWER_KO}")
    assert "(no sources)" in user_message("What?", ())
    assert (no_answer("What is it?"), no_answer("무엇인가?")) == (NO_ANSWER_EN, NO_ANSWER_KO)


def test_prompts_use_the_chat_template_when_the_model_has_one() -> None:
    plain = render(Plain(), "What?", SOURCES)
    assert plain.startswith(f"### System\n{SYSTEM}")
    assert plain.endswith("### Assistant\n")
    chat = render(Chat(), "What?", SOURCES)
    assert chat.startswith(f"<system>{SYSTEM}|<user>Sources:")
    assert chat.endswith("<assistant>")


def test_citations_resolve_valid_numbers_once_in_order() -> None:
    assert citations("see [2] and [1], again [2], not [3] or [0]", SOURCES) == [
        SOURCES[1],
        SOURCES[0],
    ]
    assert citations("no citation", SOURCES) == []


@given(
    st.lists(st.integers(min_value=0, max_value=4), max_size=8),
    st.text(st.characters(exclude_characters="[]0123456789"), max_size=5),
)
def test_citations_are_the_cited_sources_in_order_of_first_citation(
    numbers: list[int], filler: str
) -> None:
    answer = filler + filler.join(f"[{n}]" for n in numbers)
    expected: list[Source] = []
    for n in numbers:
        if 1 <= n <= len(SOURCES) and SOURCES[n - 1] not in expected:
            expected.append(SOURCES[n - 1])
    assert citations(answer, SOURCES) == expected
