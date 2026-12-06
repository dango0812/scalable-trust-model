# Sample: the Constitution of the Republic of Korea

English | [한국어](./README-ko_kr.md)

A small, real run of the whole system: the official text of the Korean constitution goes
through the data pipeline, and 30 questions go through two linked models. An embedding model
retrieves passages, and a language model answers from them with citations. `trace.json` is
what every stage produced.

| File                   | What                                                                     |
| ---------------------- | ------------------------------------------------------------------------ |
| `constitution.warc.gz` | the statute as law.go.kr served it, recorded by `fetch.py` (2026-12-02)  |
| `prepare.py`           | cuts the page into the preamble and articles 1–130, one document each, named by the URL at which law.go.kr shows it, and builds the gold snapshot |
| `sources.toml`         | the source registry: this statute, tier `primary`                        |
| `gold.toml`            | the gold policy, with the reasons it differs from the pipeline's defaults |
| `questions.jsonl`      | 30 questions, each with its answer, the article's URL and the sentence that holds the answer (`evidence`); tests check that every answer is in its evidence and every evidence in its article |
| `trace.json`           | the output of `trustmodel ask` below                                     |

Statutes are not protected by copyright in Korea (Copyright Act, article 7).

## Run it

```sh
uv run python samples/constitution/prepare.py lake        # prints the snapshot id: 6bbf519adcf979c9
uv run trustpipe --lake lake index 6bbf519adcf979c9 --embedder intfloat/multilingual-e5-small
uv run trustmodel --lake lake ask 6bbf519adcf979c9 \
  --base-model Qwen/Qwen2.5-0.5B-Instruct \
  --questions samples/constitution/questions.jsonl --output trace.json
```

On macOS, `trustpipe index` with a neural embedder crashes. PyTorch and faiss each bundle
an OpenMP runtime, and the pipeline loads both into one process. Until the pipeline is
fixed, load PyTorch first and let the second runtime start:

```sh
KMP_DUPLICATE_LIB_OK=TRUE uv run python -c "import torch, sys; from trustpipe.cli import main; \
sys.exit(main(['--lake', 'lake', 'index', '6bbf519adcf979c9', '--embedder', 'intfloat/multilingual-e5-small']))"
```

`trustmodel` itself keeps the two apart: queries are embedded in its own process and the
index is searched in a separate one.

## What the trace shows

`trace.json` was made with `Qwen/Qwen2.5-0.5B-Instruct` and no fine-tuning, on a laptop CPU.
That takes a few minutes; a GPU or a MacBook (MPS) takes well under one. Every question has
three stages:

```text
대통령의 임기는 몇 년인가요?
├─ retrieval: multilingual-e5-small + BM25, fused by rank
│   [1] …/대한민국헌법/제70조   primary  cosine 0.887  bm25 14.4   대통령의 임기는 5년으로 하며, 중임할 수 없다.
│   [2] …/대한민국헌법/제68조   primary  cosine 0.860  bm25  9.3
│   [3] …/대한민국헌법/제98조   primary  cosine 0.834  bm25 10.0   (감사원장의 임기는 4년)
│   [4] …/대한민국헌법/제105조  primary  cosine 0.841  bm25  8.5   (대법원장의 임기는 6년)
├─ generation: Qwen2.5-0.5B-Instruct, the four passages and the question
│   output: "5년"
└─ answer: no citation; expected "5년" from 제70조: retrieved ✓, cited ✗, answered ✓
```

Over all 30 questions:

| Stage      | Result                                                                  |
| ---------- | ----------------------------------------------------------------------- |
| retrieval  | the article that holds the answer ranked first for 30 of 30             |
| generation | the expected answer in the output for 15 of 30, often by copying a passage  |
| citation   | 0 of 30 outputs cite a passage as `[n]`; 0 say the sources do not hold the answer |

So retrieval already does its part. The base model reads the right passage but does not
answer in the trained format. Half of its outputs miss the answer, with article numbers
("제12조") or wrong numbers ("1세" for "40세"), and none cites a source. That is what `trustmodel train` is for: RAFT examples teach it
to answer from the numbered sources, cite them and abstain without them. `trustmodel eval`
measures that against this baseline. To compare, train on the questions and ask again with
`--run`:

```sh
uv run trustpipe --lake lake tokens 6bbf519adcf979c9 --eos '<|endoftext|>' \
  --tokenizer "$(uv run hf download Qwen/Qwen2.5-0.5B-Instruct tokenizer.json --quiet)"
uv run trustmodel --lake lake train 6bbf519adcf979c9 --base-model Qwen/Qwen2.5-0.5B-Instruct \
  --output runs/constitution --qa samples/constitution/questions.jsonl
uv run trustmodel --lake lake ask 6bbf519adcf979c9 --run runs/constitution \
  --questions samples/constitution/questions.jsonl --output trace-tuned.json
```

Thirty questions are enough to show the format, not to train a model that generalizes; use
a GPU and a larger question set for that. Source URIs in `trace.json` are percent-encoded,
as the pipeline stores them. The prompt the model reads shows them decoded, like the tree
above: the address of article 70 is 22 tokens instead of 78.
