# 서버 예제

[English](./README.md) | 한국어

학습한 run을 서버에 올리는 방법입니다. 어떤 언어에서든 호출할 수 있는 HTTP 서비스로, Python
애플리케이션 안에서, 그리고 Node 게이트웨이 뒤에서 쓰는 세 가지를 다룹니다.

![클라이언트가 애플리케이션에 묻고, 애플리케이션이 trustmodel serve에 묻습니다. 서비스는 질문을 임베딩하고, 인덱스를 검색하고, 프롬프트를 만들고, 생성한 뒤 답과 인용을 돌려줍니다](./architecture.svg)

| 파일                               | 내용                                                          |
| ---------------------------------- | ------------------------------------------------------------- |
| [`python/client.py`](./python/client.py) | 실행 중인 `trustmodel serve`에 HTTP로 묻습니다. 표준 라이브러리만 씁니다 |
| [`python/embed.py`](./python/embed.py)   | HTTP 없이 자신의 Python 애플리케이션 안에서 답합니다          |
| [`python/merge.py`](./python/merge.py)   | 어댑터를 불러오지 못하는 서버를 위해 run의 어댑터를 베이스 모델에 병합합니다 |
| [`node/gateway.mjs`](./node/gateway.mjs) | 서비스 앞에 두는 Node 게이트웨이. 의존성이 없고 Node 18 이상이면 됩니다 |
| [`node/server.mjs`](./node/server.mjs)   | 그 게이트웨이를 시작합니다                                    |

테스트가 이 예제를 모두 실행합니다. Python 예제는 테스트용 초소형 모델로, Node 게이트웨이는 실제
`trustmodel serve`를 상대로 실행합니다([tests/test_examples.py](../../tests/test_examples.py)).

## 1. 서비스: 어떤 언어에서든

```sh
uv run trustmodel --lake lake serve 6bbf519adcf979c9 --run runs/constitution --port 8000
# 베이스 모델만 쓰려면: --base-model Qwen/Qwen2.5-0.5B-Instruct
```

요청을 받기 시작하면 JSON 한 줄(`{"command": "serve", "url": ...}`)을 출력하므로, 프로세스
관리자가 그 줄을 기다릴 수 있습니다. 그다음에는 HTTP를 쓸 수 있는 어디에서든 호출합니다.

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

이 응답은 노트북 CPU에서 베이스 모델로 받은 것이며, 패시지 네 개 중 첫 번째만 남기고 줄였습니다.
베이스 모델은 답은 하지만 인용은 하지 않습니다. 출력이 `[1]`을 인용하면 그 패시지가 출처, 신뢰
등급과 함께 `citations`에 들어갑니다.

이 레코드는 `trustmodel ask`가 질문마다 기록하는 것과 같으므로, 오프라인에서 살펴본 것이 곧 서버가
돌려주는 것입니다. 요청에는 `"sources"`(1~16), `"min_tier"`, `"max_new_tokens"`(서비스 설정값까지)를
추가할 수 있습니다. 오류는 `{"error": ...}` 형식이며, 클라이언트가 고칠 수 있는 요청은 400, 토큰이
없으면 401, 모델 서버가 답하지 않으면 502, 서비스의 결함은 500입니다. 나머지는
[trustmodel/service.py](../../trustmodel/service.py)에 있습니다.

`python/client.py`는 같은 호출을 Python으로 한 것입니다.

```sh
python examples/server/python/client.py http://127.0.0.1:8000 "국회의원의 임기는 몇 년인가요?"
```

## 2. Python 애플리케이션 안에서

서비스가 실행하는 코드가 `trustmodel.serve.Answerer`입니다. 애플리케이션은 시작할 때 하나를 열고
핸들러에서 호출합니다. `python/embed.py`에 두 부분(`open_answerer`, `reply`)이 모두 있고, 단독으로도
실행됩니다.

```sh
uv run python examples/server/python/embed.py lake/index/snapshot=6bbf519adcf9/embedder=ae2575f4afcd \
  --run runs/constitution "국회의원의 임기는 몇 년인가요?"
```

FastAPI에 연결하면 다음과 같습니다(스케치입니다. FastAPI는 이 저장소의 의존성이 아니어서, 이 블록은
테스트가 실행하지 않습니다).

```python
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from embed import open_answerer, reply  # examples/server/python/embed.py


@asynccontextmanager
async def lifespan(app: FastAPI):
    # import할 때가 아니라 애플리케이션이 시작할 때 엽니다. 인덱스는 별도 프로세스에서 검색하는데,
    # Python은 그 프로세스를 시작하면서 main 모듈을 다시 import하기 때문입니다.
    with open_answerer(Path("index"), run=Path("runs/constitution")) as answerer:
        app.state.answerer = answerer
        yield


app = FastAPI(lifespan=lifespan)


class Ask(BaseModel):
    question: str


@app.post("/ask")
def ask(body: Ask) -> JSONResponse:  # 일반 def이므로 워커 스레드에서 실행됩니다
    status, document = reply(app.state.answerer, body.question)
    return JSONResponse(document, status_code=status)
```

`Answerer` 하나가 한 프로세스의 모든 스레드를 처리합니다. 서버의 워커 프로세스(`uvicorn --workers 4`)는
저마다 하나씩 열고, 모델도 저마다 한 벌씩 올립니다.

## 3. Node 게이트웨이 뒤에서

Node는 모델을 불러올 수 없으므로 서비스를 호출합니다. `node/gateway.mjs`가 그 사이에 놓이는
애플리케이션 서버입니다. 요청을 검증하고, 서비스의 토큰을 붙이고, 서비스의 실패를 자신의 상태 코드로
바꾸고, 화면에 보여줄 내용만 돌려줍니다.

```sh
TRUSTMODEL_URL=http://127.0.0.1:8000 PORT=3000 node examples/server/node/server.mjs
curl -s localhost:3000/ask -d '{"question": "국회의원의 임기는 몇 년인가요?"}'
```

```json
{"answer": "4년", "abstained": false, "citations": [], "seconds": {"retrieval": 0.05, "generation": 7.43}}
```

답의 인용마다 인용한 패시지가 함께 옵니다.
`{"n": 1, "sourceUri": "https://…", "tier": "primary", "text": "제42조 국회의원의 임기는 4년으로 한다."}`

기존 Express나 Fastify 애플리케이션에서 쓰려면 `ask`와 `shape`를 라우트로 옮기면 됩니다.
`createGateway`는 평범한 `http.Server`를 돌려줍니다.

## 모델을 어디서 실행할지

| 구성 | 시작 방법 | 서비스가 실행되는 머신에 필요한 것 |
| ---- | --------- | ---------------------------------- |
| 한 프로세스에서 전부 | `trustmodel serve <snapshot> --run <run>` | 인덱스 디렉터리, run 디렉터리, 베이스 모델 |
| 베이스 모델이 디렉터리에 있음 | `--base-model /models/qwen-0.5b` 추가 | 위와 같음. 디렉터리는 run이 기록한 SHA-256과 대조합니다 |
| 생성은 모델 서버에서 | `--api-url http://vllm:8000/v1 --api-model constitution` 추가 | 인덱스 디렉터리, run의 `tokenizer/`와 `train_manifest.json`. 가중치는 필요 없습니다 |
| 서버에 lake가 없음 | `--index /srv/index` 추가 | `lake/index/snapshot=<id>/embedder=<id>/`의 사본 |
| 어댑터 없이 병합된 모델 | `--run` 대신 `--base-model /srv/merged/constitution` | `python/merge.py`가 만든 병합 디렉터리 |

모델 서버를 쓰면 어댑터는 그쪽에서 불러옵니다. vLLM이라면 다음과 같습니다.

```sh
vllm serve Qwen/Qwen2.5-0.5B-Instruct --enable-lora \
  --lora-modules constitution=/srv/runs/constitution/adapter
uv run trustmodel serve 6bbf519adcf979c9 --index /srv/index --run /srv/runs/constitution \
  --api-url http://localhost:8000/v1 --api-model constitution --port 8100
```

서비스는 학습 때와 같은 프롬프트를 만들어 채팅 메시지로 보내고, 모델 서버가 모델 자신의 채팅
템플릿을 적용합니다. 그 결과가 모델이 학습한 텍스트와 같습니다. `trustmodel ask --api-url ...`도 같은
경로로 trace를 기록하므로, 로컬에서 만든 trace와 비교할 수 있습니다. 이 저장소에서 vLLM 자체를
실행해 보지는 않았습니다(GPU가 필요합니다). 요청은 그 API를 흉내 낸 테스트 서버로 검증했습니다.
모델 이름은 `curl <api-url>/models`로 확인하세요.

어댑터를 불러오지 못하는 서버나, 모델을 다른 형식(llama.cpp와 Ollama의 GGUF, ONNX)으로 변환하는
도구에는 어댑터를 가중치에 병합한 모델을 줍니다.

```sh
uv run python examples/server/python/merge.py runs/constitution /srv/merged/constitution
uv run trustmodel serve 6bbf519adcf979c9 --index /srv/index --base-model /srv/merged/constitution
```

이 디렉터리는 토크나이저까지 갖춘 독립된 모델이며, run과 베이스 모델, 그 커밋을 적은
`merged_from.json`이 함께 들어갑니다. 가중치는 32비트 부동소수로 저장되므로, 16비트로 저장된
베이스의 두 배 크기입니다. 병합 모델이 run과 같은 출력을 내는지는 테스트가 확인합니다. 다른
형식으로 변환하는 것까지는 여기서 해 보지 않았습니다. `--run`으로 서빙하면 run이 학습할 때 본
것과 같은 수의 출처로 묻습니다. 병합 디렉터리에는 그 수가 들어 있지 않으므로, 4개가 아니라면
`--sources`를 지정하세요.

토큰을 직접 스트리밍하는 클라이언트는 `POST /retrieve`를 호출합니다. 패시지와 프롬프트(`messages`)를
돌려주므로, 그것을 `"stream": true`와 함께 모델 서버에 보내고, 답의 `[n]`을 같은 `n`의 패시지와
연결하면 됩니다.

## 사용자에게 공개하기 전에

- **주소와 토큰.** 서비스는 127.0.0.1에서만 요청을 받습니다. 다른 주소(`--host 0.0.0.0`)로 열 때는
  `TRUSTMODEL_TOKEN`을 설정하세요. 그러면 요청에 bearer 토큰이 필요합니다. TLS는 없으므로
  게이트웨이나 프록시에서 처리하세요.
- **부하.** 로컬 모델은 한 번에 답 하나를 생성하고, 나머지 요청은 차례를 기다립니다. 프로세스를
  늘리거나, 동시 요청을 배치로 처리하는 모델 서버를 쓰세요.
- **근거가 없으면 답하지 않기.** `--min-cosine`은 질문과 너무 다른 패시지를 버립니다. 남은 것이
  없으면 모델에 묻지 않고 "답 없음" 문장으로 답합니다. 값은 자신의 질문으로 만든 trace에서
  패시지의 `cosine`을 보고 정하세요.
- **신뢰할 수 있는 출처만.** 서비스에는 `--min-tier institutional`, 요청에는 `"min_tier"`를 씁니다.
- **종료.** SIGTERM과 Ctrl+C는 서비스를 정상 종료합니다. 강제 종료되더라도 검색 프로세스는 스스로
  끝납니다.
- **로그.** 요청마다 stderr에 JSON 한 줄(메서드, 경로, 상태, 밀리초)을 남깁니다. 질문은 기록하지
  않습니다.
