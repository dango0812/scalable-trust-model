![scalable-trust-model](./docs/banner.webp)

# scalable-trust-model

English | [한국어](./README-ko_kr.md)

Fine-tuning and evaluation of models on data from [scalable-trust-pipeline](https://github.com/dango0812/scalable-trust-pipeline).

![trustpipe makes a gold snapshot and its index, trustmodel train writes a run directory, eval and ask check it, and the run directory is served in one process, with a model server, or inside an application](./docs/flow.svg)

| Command            | What it does                                                               |
| ------------------ | -------------------------------------------------------------------------- |
| `trustmodel train` | fine-tune a base model with LoRA on a gold snapshot                        |
| `trustmodel eval`  | score answers, citations and abstentions on held-out questions             |
| `trustmodel ask`   | answer questions through retrieval and a model, keeping every stage's data |
| `trustmodel serve` | answer questions over HTTP, with the index and the model kept open         |

## Sample fine-tunes

Five small base models, each trained for 100 steps on a laptop CPU on the
[constitution sample](./examples/constitution) and scored on 30 questions it holds out.
[examples](./examples) has what each run recorded, drawings of the model and of how to serve
it, and server code in Python and Node. No weights are in git.

![For each model, the share of right answers, of cited sources and of no-answer replies, for the base model and after 100 steps of training](./examples/results.svg)

## Quick start

```sh
uv sync --extra cpu                                     # --extra gpu on a CUDA server
uv run python examples/constitution/prepare.py lake      # the sample's lake: snapshot 6bbf519adcf979c9
uv run trustpipe --lake lake index 6bbf519adcf979c9 --embedder intfloat/multilingual-e5-small

# Train runs/qwen, score the base model and the run, and trace; the records go to runs/qwen-records.
OUT=runs/qwen-records SOURCES=2 sh examples/finetune.sh qwen Qwen/Qwen2.5-0.5B-Instruct \
  --steps 100 --batch-size 1 --rag-ratio 1 --device cpu

uv run trustmodel --lake lake serve 6bbf519adcf979c9 --run runs/qwen --port 8000
curl -s localhost:8000/answer -d '{"question": "국회의원의 임기는 몇 년인가요?"}'
```

## Training

![Qwen2.5-0.5B as an example: a prompt of numbered passages and a question goes through the frozen base model, a trained low-rank pair is added to every linear layer, and the model answers with a citation or the no-answer sentence](./examples/qwen2.5-0.5b/architecture.svg)

A public base model is adapted with LoRA on one gold snapshot of the pipeline's lake. A step
is either next-token prediction over the snapshot's trusted text or, with `--qa`, a question
shown with numbered sources from the snapshot's index: the model learns to answer only from
them, to cite them as `[n]`, and to reply with a fixed no-answer sentence when the source that
holds the answer is withheld. `uv run trustmodel train --help` lists every setting.

<details>
<summary>Token files, the question file, the run directory and resuming</summary>

```sh
# In the pipeline: tokenize the snapshot with the base model's own tokenizer.json, and index it.
trustpipe --lake lake tokens <snapshot> --eos '<|endoftext|>' \
  --tokenizer "$(uv run hf download Qwen/Qwen2.5-0.5B-Instruct tokenizer.json --quiet)"
trustpipe --lake lake index <snapshot> --embedder intfloat/multilingual-e5-small

uv run trustmodel --lake lake train <snapshot> \
  --base-model Qwen/Qwen2.5-0.5B-Instruct --output runs/qwen --qa questions.jsonl
```

Token files are looked up by the SHA-256 of the base model's `tokenizer.json`, so a model is
only trained on ids of its own vocabulary; when they are missing, the error prints the
`trustpipe tokens` command to run. With `--qa` and `--rag-ratio 1` every step is a question,
and no token files are needed. `questions.jsonl` holds one
`{"question": ..., "answer": ..., "source_uri": ..., "evidence": ...}` per line: `source_uri` is
a source in the snapshot, and `evidence` quotes the passage that holds the answer. It may be
left out when the index holds the source as one passage. An example is shown only with the
passage that answers it, never with another passage of the same source.

| Path in a run directory | What                                                                  |
| ----------------------- | --------------------------------------------------------------------- |
| `adapter/`              | the LoRA adapter, loadable with peft, vLLM or TGI on top of the base  |
| `tokenizer/`            | the base model's tokenizer                                            |
| `train_manifest.json`   | settings, data (snapshot, token files, index, question file SHA-256), the base model's commit and the SHA-256 of its files, result and versions; written last, so it marks a finished run |
| `train_log.jsonl`       | loss, learning rate, tokens and throughput every `--log-every` steps  |
| `checkpoints/`          | the two latest checkpoints                                            |
| `run.json`              | what the weights depend on                                            |

Running the same command again resumes from the latest checkpoint with the batches, dropout
and learning rates an uninterrupted run would have used (on CPU, the weights match bit for bit).
A directory is only resumed with the same settings, data and base model. A run stays on the
commit of the base model it started on: resuming, `eval` and `ask` load the recorded commit,
not the latest, so a run is never mistaken for one on another base.

</details>

## Evaluation and tracing

```sh
uv run trustmodel --lake lake eval <snapshot> --run runs/qwen --qa held-out.jsonl --output eval.json
uv run trustmodel --lake lake eval <snapshot> --base-model Qwen/Qwen2.5-0.5B-Instruct \
  --qa held-out.jsonl --output baseline.json
uv run trustmodel --lake lake ask <snapshot> --run runs/qwen --questions questions.jsonl --output trace.json
```

`eval` asks every question twice: once with the passage that answers it among retrieved
distractors, scored on the answer and on citing exactly that passage, and once without it,
scored on abstaining. `ask` runs the system as it would serve and keeps each passage's
source, trust tier and scores, the output and what it cites. Decoding is greedy, so reports
are reproducible.

<details>
<summary>The base model of a run, the number of sources, macOS</summary>

`--run` loads the base model the run was trained on, at the commit it recorded. A machine
that keeps the base elsewhere (a server's model volume, an image without the Hugging Face
cache) names that directory too. It is accepted when it holds the files the run recorded,
compared by SHA-256, so an adapter is never applied to other weights.

```sh
uv run trustmodel --lake lake ask <snapshot> --run runs/qwen --base-model /models/qwen-0.5b \
  --questions questions.jsonl --output trace.json
```

A run is asked with as many sources as it was trained with (`--sources` of `train`), by
`eval`, `ask` and `serve` alike; a base model alone is asked with four. `--sources` sets
another number.

Retrieval loads faiss and training PyTorch. On macOS the two cannot share a process, so the
index is searched in a separate process, and queries are embedded beforehand in this one.

</details>

## Serving

![A client asks an application, which asks trustmodel serve; the service embeds the question, searches the index, builds the prompt, generates and returns the answer with its citations](./examples/server/architecture.svg)

```sh
uv run trustmodel --lake lake serve <snapshot> --run runs/qwen --port 8000
curl -s localhost:8000/answer -d '{"question": "대통령의 임기는 몇 년인가요?"}'
```

The server keeps the index and the model open and answers each question with the record `ask`
writes for it. [examples/server](./examples/server) calls it from Python and Node, and lists
what to settle before it faces users.

<details>
<summary>Requests and deployment flags</summary>

| Request          | Reply                                                                       |
| ---------------- | --------------------------------------------------------------------------- |
| `GET /health`    | the snapshot, its index, the model and the settings                         |
| `POST /answer`   | the passages with source, tier and scores, the output, its citations, whether it abstained, and the seconds each stage took |
| `POST /retrieve` | the passages and the prompt (chat messages and text), for a client that generates itself, to stream the answer |

| Need                                         | How                                                        |
| -------------------------------------------- | ---------------------------------------------------------- |
| a server without the lake                    | `--index <directory>`: a copy of the index directory is all it reads |
| the base model in a directory of the server  | `--run <run> --base-model <directory>`, checked by SHA-256  |
| generation on vLLM, TGI, llama.cpp or Ollama | `--api-url http://vllm:8000/v1 --api-model <name>`: the prompt is built here and sent as chat messages, and this machine needs no weights, only the run's `tokenizer/` |
| answers from trusted sources only            | `--min-tier institutional`, or `"min_tier"` in a request    |
| no answer when nothing relevant is found     | `--min-cosine 0.8`: weaker passages are dropped, and with none left the reply is the no-answer sentence without asking the model |
| a shared secret                              | `TRUSTMODEL_TOKEN` in the environment: requests need it as a bearer token |

The service is the standard library's HTTP server: no TLS, one generation at a time with a
local model. Put it behind your own application or gateway. A Python application can skip
HTTP and call the same code, `trustmodel.serve.Answerer`.

</details>
