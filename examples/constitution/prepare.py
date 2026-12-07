"""Build the constitution sample's lake: one document per article, through the pipeline.

1. Read the law.go.kr response that fetch.py recorded in constitution.warc.gz.
2. Cut it into the preamble and articles 1 to 130, each named by the address at which
   law.go.kr shows it (https://www.law.go.kr/법령/대한민국헌법/제10조), so a model cites
   the article it read rather than the whole statute.
3. Land them as submissions: the operator hands in text cut from the fetched page, and
   sources.toml accepts exactly that for this statute. Then refine and build the gold
   snapshot with gold.toml.

The retrieval index depends on the embedding model and the token files on the language
model, so both are made afterwards with ``trustpipe index`` and ``trustpipe tokens``.

Usage: python examples/constitution/prepare.py LAKE [--warc WARC] [--articles ARTICLES.jsonl]
Prints one JSON line: the snapshot id and its document counts.
"""

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote

from trustpipe.archive.warc import capture_from_record, iter_records, open_archive
from trustpipe.bronze.ingest import land
from trustpipe.gold.policy import load_gold_policy
from trustpipe.gold.stages import build_gold
from trustpipe.lake.schema import Acquisition, RawCapture
from trustpipe.silver.refine import refine_all
from trustpipe.trust.registry import load_registry

HERE = Path(__file__).resolve().parent
STATUTE = "https://www.law.go.kr/" + quote("법령/대한민국헌법")
_ARTICLE = re.compile(r"J(\d+):0")
_SPACE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class Document:
    name: str  # "전문" or "제10조"
    source_uri: str
    text: str


def read_response(warc: Path) -> tuple[datetime, str]:
    """The fetch time and the HTML of the one response fetch.py recorded.

    The record is read as ``trustpipe import-warc`` reads one: its block digest, status and
    truncation are checked, so a damaged or altered file is refused.
    """
    with open_archive(warc) as stream:
        [record] = list(iter_records(stream))
    capture = capture_from_record(record, Acquisition.HTTP_FETCH)
    return capture.fetched_at, capture.raw.decode("utf-8")


class _Paragraphs(HTMLParser):
    """The text of every <p>, grouped by the named anchor that precedes it."""

    def __init__(self) -> None:
        super().__init__()
        self.groups: dict[str, list[str]] = {"": []}  # "": before the first anchor
        self._anchor = ""
        self._depth = 0
        self._text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        name = dict(attrs).get("name")
        if tag == "a" and name:
            self._anchor = name
            self.groups.setdefault(name, [])
        elif tag == "p":
            self._depth += 1
            self._text = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "p" and self._depth:
            self._depth -= 1
            line = _SPACE.sub(" ", "".join(self._text)).strip()
            if line:
                self.groups[self._anchor].append(line)

    def handle_data(self, data: str) -> None:
        if self._depth:
            self._text.append(data)


def documents(html: str) -> list[Document]:
    """The preamble and articles 1 to 130, in order; one line per paragraph."""
    parser = _Paragraphs()
    parser.feed(html)
    # The preamble's anchor holds its heading, its text and the date of the revision.
    heading, *preamble = parser.groups.get("JP0:0", [""])
    found = [Document("전문", STATUTE, "\n".join(preamble))]
    for anchor, lines in parser.groups.items():
        if match := _ARTICLE.fullmatch(anchor):
            name = f"제{match[1]}조"
            found.append(Document(name, f"{STATUTE}/{quote(name)}", "\n".join(lines)))
    numbers = [int(d.name[1:-1]) for d in found[1:]]
    if numbers != list(range(1, 131)) or heading != "전문" or not preamble:
        raise ValueError("the page does not hold the preamble and articles 1 to 130 in order")
    return found


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="prepare.py", description=__doc__.split("\n")[0])
    parser.add_argument("lake", type=Path)
    parser.add_argument("--warc", type=Path, default=HERE / "constitution.warc.gz")
    parser.add_argument("--articles", type=Path, help="also write the documents as JSON Lines")
    args = parser.parse_args(argv)
    fetched_at, html = read_response(args.warc)
    found = documents(html)
    if args.articles:
        lines = [json.dumps(asdict(d), ensure_ascii=False) + "\n" for d in found]
        args.articles.write_text("".join(lines), encoding="utf-8")
    captures = [
        RawCapture.from_bytes(
            d.text.encode(),
            source_uri=d.source_uri,
            fetched_at=fetched_at,
            acquisition=Acquisition.SUBMISSION,
            content_type="text/plain; charset=utf-8",
        )
        for d in found
    ]
    land(captures, args.lake)
    refine_all(args.lake, load_registry(HERE / "sources.toml"))
    gold = build_gold(args.lake, load_gold_policy(HERE / "gold.toml"))
    report = {
        "snapshot": gold.snapshot,
        "documents": gold.documents,
        "rejects": gold.rejects,
        "chunks": gold.chunks,
    }
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
