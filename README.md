![scalable-trust-model](./docs/banner.webp)

# scalable-trust-model

English | [한국어](./README-ko_kr.md)

Fine-tuning and evaluation of models on data from [scalable-trust-pipeline](https://github.com/dango0812/scalable-trust-pipeline).

| Command           | What it does                                                                  |
| ----------------- | ----------------------------------------------------------------------------- |
| `trustmodel train` | fine-tune a base model with LoRA on a gold snapshot                          |
| `trustmodel eval`  | score answers, citations and abstentions on held-out questions               |
| `trustmodel ask`   | answer questions through retrieval and a model, keeping every stage's data   |

[samples/constitution](./samples/constitution) runs all of it on the Korean constitution, with
the trace of a real run.

## Training

A public base model is adapted with LoRA on one gold snapshot of the pipeline's lake. Each step
mixes two kinds of data:

- **knowledge**: windows of the snapshot's token files, next-token prediction over trusted text;
- **answering** (with `--qa`): RAFT examples, a question shown with numbered sources retrieved
  from the snapshot's index. The model learns to answer only from the sources and cite them as
  `[n]`, and to reply with a fixed no-answer sentence when the source that holds the answer is
  withheld.

```sh
uv sync --extra cpu   # or --extra gpu on a CUDA server

# In the pipeline: tokenize the snapshot with the base model's own tokenizer.json, and index it.
trustpipe --lake lake tokens <snapshot> --eos '<|endoftext|>' \
  --tokenizer "$(uv run hf download Qwen/Qwen2.5-0.5B-Instruct tokenizer.json --quiet)"
trustpipe --lake lake index <snapshot> --embedder intfloat/multilingual-e5-small

uv run trustmodel --lake lake train <snapshot> \
  --base-model Qwen/Qwen2.5-0.5B-Instruct --output runs/qwen-0.5b --qa questions.jsonl
```

Token files are looked up by the SHA-256 of the base model's `tokenizer.json`, so a model is
only trained on ids of its own vocabulary; when they are missing, the error prints the
`trustpipe tokens` command to run. `questions.jsonl` holds one
`{"question": ..., "answer": ..., "source_uri": ..., "evidence": ...}` per line: `source_uri` is
a source in the snapshot, and `evidence` quotes the passage that holds the answer. It may be
left out when the index holds the source as one passage. An example is shown only with the
passage that answers it, never with another passage of the same source.
`uv run trustmodel train --help` lists every setting.

A run directory holds:

| Path                  | What                                                                  |
| --------------------- | --------------------------------------------------------------------- |
| `adapter/`            | the LoRA adapter, loadable with peft, vLLM or TGI on top of the base  |
| `tokenizer/`          | the base model's tokenizer                                            |
| `train_manifest.json` | settings, data (snapshot, token files, index, question file SHA-256), the base model's commit and the SHA-256 of its files, result and versions; written last, so it marks a finished run |
| `train_log.jsonl`     | loss, learning rate, tokens and throughput every `--log-every` steps  |
| `checkpoints/`        | the two latest checkpoints                                            |
| `run.json`            | what the weights depend on                                            |

Running the same command again resumes from the latest checkpoint with the batches, dropout
and learning rates an uninterrupted run would have used (on CPU, the weights match bit for bit).
A directory is only resumed with the same settings, data and base model.

A run stays on the commit of the base model it started on. The repository of a public model
keeps getting commits, a corrected README among them; resuming, `eval` and `ask` load the
recorded commit, not the latest, so a run is never mistaken for one on another base.

## Evaluation and tracing

```sh
uv run trustmodel --lake lake eval <snapshot> --run runs/qwen-0.5b --qa held-out.jsonl --output eval.json
uv run trustmodel --lake lake eval <snapshot> --base-model Qwen/Qwen2.5-0.5B-Instruct \
  --qa held-out.jsonl --output baseline.json
uv run trustmodel --lake lake ask <snapshot> --run runs/qwen-0.5b --questions questions.jsonl --output trace.json
```

`eval` asks every question twice: once with the passage that answers it among retrieved
distractors, scored on the answer and on citing exactly that passage, and once without it,
scored on abstaining. `ask` runs the system as it would serve. The embedding model of the
index retrieves passages, and the language model answers from them. The trace keeps each
passage's source, trust tier and scores, the output, and what it cites. Decoding is greedy,
so reports are reproducible.

`--run` loads the base model the run was trained on, at the commit it recorded. A machine
that keeps the base elsewhere (a server's model volume, an image without the Hugging Face
cache) names that directory too:

```sh
uv run trustmodel --lake lake ask <snapshot> --run runs/qwen-0.5b --base-model /models/qwen-0.5b \
  --questions questions.jsonl --output trace.json
```

The directory is accepted when it holds the files the run recorded, compared by SHA-256, so
an adapter is never applied to other weights.

Retrieval loads faiss and training PyTorch. On macOS the two cannot share a process, so the
index is searched in a separate process, and queries are embedded beforehand in this one.
