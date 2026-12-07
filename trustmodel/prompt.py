"""The retrieval-augmented prompt, shared by training, evaluation and serving.

A model learns the exact format it is trained on, so every consumer must build prompts the
same way. This module is the single definition: numbered sources (passage text with its
URI and trust tier), the question, an instruction to answer only from the sources and cite
them as [n], and a fixed sentence for "the sources do not answer this".

The prompt goes through the tokenizer's chat template when the base model has one
(instruction-tuned models), so the model sees its native turn markers; base models without
a template get a plain "### System / ### User / ### Assistant" layout. ``messages`` is the
conversation the template is applied to: a server that generates through a chat-completions
API sends exactly these messages, and the model reads the prompt it was trained on.
"""

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import quote

SYSTEM = (
    "Answer the question using only the numbered sources. Cite every source you use as [n]. "
    "If the sources do not contain the answer, reply exactly with the no-answer sentence."
)
NO_ANSWER_EN = "The sources do not contain the answer."
NO_ANSWER_KO = "제공된 출처에서 답을 찾을 수 없습니다."
_HANGUL = re.compile("[가-힣]")
_CITATION = re.compile(r"\[(\d{1,3})\]")
_ESCAPES = re.compile(r"(?:%[0-9A-Fa-f]{2})+")

Message = dict[str, str]  # {"role": ..., "content": ...}


@dataclass(frozen=True, slots=True)
class Source:
    text: str
    source_uri: str
    tier: str


class ChatTokenizer(Protocol):
    chat_template: str | None

    def apply_chat_template(self, conversation: Any, **kwargs: Any) -> Any: ...


def no_answer(question: str) -> str:
    """The no-answer sentence in the language of the question (Korean or English)."""
    return NO_ANSWER_KO if _HANGUL.search(question) else NO_ANSWER_EN


def readable(uri: str) -> str:
    """A source URI as the prompt shows it: escaped letters and digits decoded.

    The pipeline stores URIs in ASCII, so https://www.law.go.kr/법령 is kept as
    https://www.law.go.kr/%EB%B2%95%EB%A0%B9. Shown like that, an address costs a model
    three to four times the tokens and tells it nothing. Runs of escapes that are UTF-8 are
    decoded where they spell letters, marks and digits outside ASCII. Everything else stays
    escaped (a space, a line break, a bracket, a control character), so a URI can never add
    a line or a source number to the prompt.
    """

    def decode(match: re.Match[str]) -> str:
        try:
            decoded = bytes.fromhex(match[0].replace("%", "")).decode("utf-8")
        except UnicodeDecodeError:
            return match[0]
        return "".join(
            char
            if not char.isascii() and unicodedata.category(char)[0] in "LMN"
            else quote(char, safe="")
            for char in decoded
        )

    return _ESCAPES.sub(decode, uri)


def user_message(question: str, sources: Sequence[Source]) -> str:
    blocks = [
        f"[{n}] {readable(source.source_uri)} (tier: {source.tier})\n{source.text}"
        for n, source in enumerate(sources, start=1)
    ]
    listing = "\n\n".join(blocks) if blocks else "(no sources)"
    return (
        f"Sources:\n\n{listing}\n\nQuestion: {question}\nNo-answer sentence: {no_answer(question)}"
    )


def _conversation(
    tokenizer: ChatTokenizer, question: str, sources: Sequence[Source]
) -> tuple[list[Message], str]:
    """The messages of the prompt and their text under the tokenizer's chat template."""
    from jinja2 import TemplateError

    system = {"role": "system", "content": SYSTEM}
    user = {"role": "user", "content": user_message(question, sources)}

    def apply(conversation: list[Message]) -> str:
        rendered = tokenizer.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=True
        )
        return str(rendered)

    try:
        return [system, user], apply([system, user])
    except TemplateError:
        # The template takes no system message (Gemma 2, Mistral v0.2): the instruction
        # opens the user's message instead.
        merged = [{"role": "user", "content": f"{SYSTEM}\n\n{user['content']}"}]
        return merged, apply(merged)


def messages(
    tokenizer: ChatTokenizer, question: str, sources: Sequence[Source]
) -> list[Message] | None:
    """The conversation of the prompt, as the model's chat template takes it.

    A chat-completions server applies the same template to these messages and ends up with
    the text of ``render``. A template that refuses a system message gets the instruction
    at the top of the user's message. None for a model without a chat template: it has no
    conversation, and a server is sent the text of ``render`` as a plain completion.
    """
    if not tokenizer.chat_template:
        return None
    return _conversation(tokenizer, question, sources)[0]


def end_of_turn(tokenizer: Any) -> int | None:
    """The token a chat template closes the assistant's turn with, if it has one.

    A model ends its answer with that token, and it is not always the tokenizer's
    end-of-text token: HyperCLOVA X closes a turn with ``<|im_end|>`` and names
    ``<|endofturn|>`` as its end of text. Generation that waits for the other one runs on
    past the answer. None when the template closes a turn with plain text or with nothing.
    """
    from jinja2 import TemplateError

    if not tokenizer.chat_template:
        return None
    answer = "TRUSTMODEL-ANSWER"
    turns = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": answer}]
    try:
        text = str(tokenizer.apply_chat_template(turns, tokenize=False))
    except TemplateError:
        return None
    _, found, closing = text.rpartition(answer)
    ids = tokenizer(closing.strip(), add_special_tokens=False)["input_ids"] if found else []
    return int(ids[0]) if ids and ids[0] in tokenizer.get_added_vocab().values() else None


def render(tokenizer: ChatTokenizer, question: str, sources: Sequence[Source]) -> str:
    """The full prompt text, ending where the model's answer begins."""
    if tokenizer.chat_template:
        return _conversation(tokenizer, question, sources)[1]
    user = user_message(question, sources)
    return f"### System\n{SYSTEM}\n\n### User\n{user}\n\n### Assistant\n"


def prompt_ids(tokenizer: Any, question: str, sources: Sequence[Source]) -> list[int]:
    """The token ids of the prompt, as training and evaluation feed them to the model.

    A chat template adds the model's own start tokens; without one, the beginning-of-text
    token (if the model has one) starts the prompt.
    """
    ids: list[int] = list(
        tokenizer(render(tokenizer, question, sources), add_special_tokens=False)["input_ids"]
    )
    if not tokenizer.chat_template and tokenizer.bos_token_id is not None:
        ids.insert(0, tokenizer.bos_token_id)
    return ids


def citations(answer: str, sources: Sequence[Source]) -> list[Source]:
    """The sources an answer cites, in order of first citation, ignoring invalid numbers."""
    cited: list[Source] = []
    for match in _CITATION.finditer(answer):
        number = int(match[1])
        if 1 <= number <= len(sources) and sources[number - 1] not in cited:
            cited.append(sources[number - 1])
    return cited
