"""Fetch the Constitution of the Republic of Korea from law.go.kr into a WARC file.

The Ministry of Government Legislation publishes statutes at law.go.kr, whose viewer loads
the body of a statute from ``lsInfoR.do``. This fetches that body once, as an operator's
crawler would, and records the response with the pipeline's WARC writer, so every passage
the demo trains on can be traced to the bytes the server sent. Statutes are not protected
by copyright in Korea (Copyright Act, article 7).

Usage: python examples/constitution/fetch.py [--output WARC] [--url URL]
"""

import argparse
import sys
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from trustpipe.archive.warc import response_record

# The constitution in force since 1988-02-25 (lsiSeq 61603), Korean text.
URL = (
    "https://www.law.go.kr/LSW/lsInfoR.do"
    "?lsiSeq=61603&chrClsCd=010202&urlMode=lsInfoP&efYd=19880225&ancYnChk=0"
)
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "constitution.warc.gz"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="fetch.py", description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--url", default=URL, help="another copy of the page (for tests)")
    args = parser.parse_args(argv)
    request = urllib.request.Request(  # noqa: S310 - the statute's https URL by default
        args.url, headers={"User-Agent": "scalable-trust-model sample fetcher"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
        body = response.read()
        status = response.status
        content_type = response.headers["Content-Type"]
    record = response_record(
        args.url, datetime.now(UTC), body, status=status, content_type=content_type
    )
    args.output.write_bytes(record)
    print(f"{args.output}: {status} {content_type}, {len(body)} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
