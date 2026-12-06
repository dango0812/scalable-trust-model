# Server examples

English | [한국어](./README-ko_kr.md)

How to put a trained run behind a server: as an HTTP service any language can call, inside
a Python application, and behind a Node gateway.

![A client asks an application, which asks trustmodel serve; the service embeds the question, searches the index, builds the prompt, generates and returns the answer with its citations](./architecture.svg)

| File                               | What                                                          |
| ---------------------------------- | ------------------------------------------------------------- |
| [`python/client.py`](./python/client.py) | asks a running `trustmodel serve` over HTTP; standard library only |
| [`python/embed.py`](./python/embed.py)   | answers inside your own Python application, with no HTTP in between |
| [`python/merge.py`](./python/merge.py)   | folds a run's adapter into its base model, for servers that load no adapters |
| [`node/gateway.mjs`](./node/gateway.mjs) | a Node gateway in front of the service; no dependencies, Node 18 or later |
| [`node/server.mjs`](./node/server.mjs)   | starts that gateway                                           |

The tests run all of them: the Python examples against the tiny test model, and the Node
gateway against a real `trustmodel serve` ([tests/test_examples.py](../../tests/test_examples.py)).

## 1. The service, from any language

```sh
uv run trustmodel --lake lake serve 6bbf519adcf979c9 --run runs/constitution --port 8000
# or the base model alone: --base-model Qwen/Qwen2.5-0.5B-Instruct
```

It prints one JSON line when it listens (`{"command": "serve", "url": ...}`), which a
supervisor can wait for. Then, from anything that speaks HTTP:

```sh
curl -s localhost:8000/answer -d '{"question": "국회의원의 임기는 몇 년인가요?"}'
```

```json
{
  "question": "국회의원의 임기는 몇 년인가요?",
  "retrieval": {
    "passages": [
      {"n": 1, "source_uri": "https://www.law.go.kr/…/%EC%A0%9C42%EC%A1%B0", "tier": "primary",
       "license": "…", "chunk_id": "…", "score": 0.0328, "cosine": 0.891, "bm25": 17.5,
       "text": "제42조 국회의원의 임기는 4년으로 한다."}
    ]
  },
  "generation": {"prompt_tokens": 506, "output": "4년"},
  "answer": {"citations": [], "unshown_citations": [], "abstained": false},
  "seconds": {"retrieval": 0.05, "generation": 7.43}
}
```

That reply is from the base model on a laptop CPU, shortened to the first of its four
passages. The base model answers but does not cite; an output that cites `[1]` lists that
passage in `citations`, with its source and trust tier.

The record is the one `trustmodel ask` writes for a question, so what you inspect offline is
what the server returns. A request may add `"sources"` (1 to 16), `"min_tier"` and
`"max_new_tokens"` (up to the service's own). Errors are `{"error": ...}` with 400 for a
request the client can correct, 401 for a missing token, 502 when the model server did not
answer and 500 for a fault. [trustmodel/service.py](../../trustmodel/service.py) lists the rest.

`python/client.py` is that call in Python:

```sh
python examples/server/python/client.py http://127.0.0.1:8000 "국회의원의 임기는 몇 년인가요?"
```

## 2. Inside a Python application

`trustmodel.serve.Answerer` is the code the service runs. An application opens one when it
starts and calls it from its handlers; `python/embed.py` has both halves (`open_answerer`,
`reply`) and runs on its own:

```sh
uv run python examples/server/python/embed.py lake/index/snapshot=6bbf519adcf9/embedder=ae2575f4afcd \
  --run runs/constitution "국회의원의 임기는 몇 년인가요?"
```

Wired into FastAPI (a sketch: FastAPI is not a dependency of this repository, so this
block is not run by its tests):

```python
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from embed import open_answerer, reply  # examples/server/python/embed.py


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Opened when the application starts, never at import: the index is searched in a
    # process of its own, which Python starts by importing the main module again.
    with open_answerer(Path("index"), run=Path("runs/constitution")) as answerer:
        app.state.answerer = answerer
        yield


app = FastAPI(lifespan=lifespan)


class Ask(BaseModel):
    question: str


@app.post("/ask")
def ask(body: Ask) -> JSONResponse:  # a plain def: it runs in a worker thread
    status, document = reply(app.state.answerer, body.question)
    return JSONResponse(document, status_code=status)
```

One `Answerer` serves every thread of a process. Each worker process of a server
(`uvicorn --workers 4`) opens its own, and with it its own copy of the model.

## 3. Behind a Node gateway

Node cannot load the model, so it calls the service. `node/gateway.mjs` is the application
server in between: it validates the request, adds the service's token, maps its failures to
statuses of its own, and returns what a page shows.

```sh
TRUSTMODEL_URL=http://127.0.0.1:8000 PORT=3000 node examples/server/node/server.mjs
curl -s localhost:3000/ask -d '{"question": "국회의원의 임기는 몇 년인가요?"}'
```

```json
{"answer": "4년", "abstained": false, "citations": [], "seconds": {"retrieval": 0.05, "generation": 7.43}}
```

Each citation of an answer comes with the passage it cites:
`{"n": 1, "sourceUri": "https://…", "tier": "primary", "text": "제42조 국회의원의 임기는 4년으로 한다."}`.

To use it in an existing Express or Fastify application, copy `ask` and `shape` into a
route; `createGateway` returns a plain `http.Server`.

## Where the model runs

| Layout | Start it with | The machine of the service needs |
| ------ | ------------- | -------------------------------- |
| everything in one process | `trustmodel serve <snapshot> --run <run>` | the index directory, the run directory and the base model |
| the base model in a directory | add `--base-model /models/qwen-0.5b` | the same; the directory is checked against the SHA-256 the run recorded |
| generation on a model server | add `--api-url http://vllm:8000/v1 --api-model constitution` | the index directory and the run's `tokenizer/` and `train_manifest.json`; no weights |
| no lake on the server | add `--index /srv/index` | a copy of `lake/index/snapshot=<id>/embedder=<id>/` |
| a merged model, without an adapter | `--base-model /srv/merged/constitution` in place of `--run` | the merged directory of `python/merge.py` |

With a model server, the adapter is loaded there. For vLLM:

```sh
vllm serve Qwen/Qwen2.5-0.5B-Instruct --enable-lora \
  --lora-modules constitution=/srv/runs/constitution/adapter
uv run trustmodel serve 6bbf519adcf979c9 --index /srv/index --run /srv/runs/constitution \
  --api-url http://localhost:8000/v1 --api-model constitution --port 8100
```

The service builds the prompt of training and sends it as chat messages; the model server
applies the model's own chat template, which gives the text the model was trained on.
`trustmodel ask --api-url ...` writes a trace through the same path, to compare with one
made locally. vLLM itself was not run for this repository (it needs a GPU): the requests
are tested against a stand-in for its API. Check the model's name with
`curl <api-url>/models`.

A server that loads no adapters, or a tool that converts a model to another format (GGUF
for llama.cpp and Ollama, ONNX), takes the adapter folded into the weights:

```sh
uv run python examples/server/python/merge.py runs/constitution /srv/merged/constitution
uv run trustmodel serve 6bbf519adcf979c9 --index /srv/index --base-model /srv/merged/constitution
```

The directory is a model of its own, with its tokenizer and a `merged_from.json` that
names the run, the base model and its commit. Its weights are 32-bit floats, twice the
size of a base stored in 16-bit floats. The tests check that it gives the outputs of the
run; converting it to another format was not tried here. With `--run`, questions are asked
with as many sources as the run was trained with. A merged directory does not carry that
number: pass `--sources` when it is not four.

A client that streams tokens itself asks `POST /retrieve`: it returns the passages and the
prompt as `messages`. Send those to the model server with `"stream": true`, and match each
`[n]` of the answer to the passage with that `n`.

## Before it faces users

- **Address and token.** The service listens on 127.0.0.1. On another address
  (`--host 0.0.0.0`), set `TRUSTMODEL_TOKEN`: requests then need it as a bearer token.
  There is no TLS: terminate it in your gateway or proxy.
- **Load.** A local model generates one answer at a time; requests wait their turn. Scale
  with more processes, or with a model server, which batches concurrent requests.
- **No evidence, no answer.** `--min-cosine` drops passages too unlike the question; with
  none left the reply is the no-answer sentence and the model is not asked. Pick the value
  from the `cosine` of passages in a trace of your own questions.
- **Trusted sources only.** `--min-tier institutional` for the service, or `"min_tier"` in
  a request.
- **Shutdown.** SIGTERM and Ctrl+C stop the service cleanly. If it is killed, its retrieval
  process ends by itself.
- **Logs.** One JSON line a request on stderr: method, path, status, milliseconds. The
  question is not logged.
