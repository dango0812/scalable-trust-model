![scalable-trust-model](./docs/banner.webp)

# scalable-trust-model

[English](./README.md) | 한국어

[scalable-trust-pipeline](https://github.com/dango0812/scalable-trust-pipeline)이 만든 데이터로 모델을 파인튜닝하고 평가합니다.

![trustpipe가 gold 스냅샷과 인덱스를 만들고, trustmodel train이 run 디렉터리를 쓰고, eval과 ask로 확인한 뒤, run 디렉터리를 한 프로세스에서, 모델 서버와 함께, 또는 애플리케이션 안에서 서빙합니다](./docs/flow.svg)

| 명령               | 하는 일                                                          |
| ------------------ | ---------------------------------------------------------------- |
| `trustmodel train` | gold 스냅샷으로 베이스 모델을 LoRA 파인튜닝                       |
| `trustmodel eval`  | 학습에 쓰지 않은 질문으로 답, 인용, "답 없음" 응답을 채점          |
| `trustmodel ask`   | 검색과 모델을 거쳐 질문에 답하고, 단계마다 데이터를 기록          |
| `trustmodel serve` | 인덱스와 모델을 열어 둔 채 HTTP로 질문에 답함                     |

## 샘플 파인튜닝

작은 베이스 모델 다섯 개를 [헌법 샘플](./examples/constitution)로 노트북 CPU에서 100스텝씩 학습하고,
학습에 쓰지 않은 질문 30개로 채점했습니다. [examples](./examples/README-ko_kr.md)에 실행마다 남긴
기록, 모델과 서빙 방법의 그림, Python과 Node 서버 코드가 있습니다. 가중치는 git에 없습니다.

![모델마다 베이스 모델과 100스텝 학습 후의 정답 비율, 출처 인용 비율, 답 없음 응답 비율](./examples/results.svg)

## 빠르게 시작하기

```sh
uv sync --extra cpu                                     # CUDA 서버에서는 --extra gpu
uv run python examples/constitution/prepare.py lake      # 샘플의 lake: 스냅샷 6bbf519adcf979c9
uv run trustpipe --lake lake index 6bbf519adcf979c9 --embedder intfloat/multilingual-e5-small

# runs/qwen에 학습하고, 베이스 모델과 실행을 채점하고, trace를 남깁니다. 기록은 runs/qwen-records에 남습니다.
OUT=runs/qwen-records SOURCES=2 sh examples/finetune.sh qwen Qwen/Qwen2.5-0.5B-Instruct \
  --steps 100 --batch-size 1 --rag-ratio 1 --device cpu

uv run trustmodel --lake lake serve 6bbf519adcf979c9 --run runs/qwen --port 8000
curl -s localhost:8000/answer -d '{"question": "국회의원의 임기는 몇 년인가요?"}'
```

## 학습

![Qwen2.5-0.5B 예시: 번호 붙은 패시지와 질문으로 된 프롬프트가 고정된 베이스 모델을 지나갑니다. 모든 선형 계층에 학습된 저랭크 행렬 쌍이 더해지고, 모델은 인용과 함께 답하거나 "답 없음" 문장으로 답합니다](./examples/qwen2.5-0.5b/architecture.svg)

공개 베이스 모델을 파이프라인 lake의 gold 스냅샷 하나로 LoRA 파인튜닝합니다. 각 스텝은 스냅샷의
신뢰할 수 있는 텍스트로 다음 토큰을 예측하거나, `--qa`를 줄 때는 스냅샷 인덱스에서 검색한 번호 붙은
출처와 함께 질문을 보여줍니다. 모델은 출처만으로 답하고 `[n]`으로 인용하며, 답이 담긴 출처를 보여주지
않은 경우에는 정해진 "답 없음" 문장으로 답하도록 배웁니다. 모든 설정은
`uv run trustmodel train --help`로 볼 수 있습니다.

<details>
<summary>토큰 파일, 질문 파일, 실행 디렉터리, 이어서 학습하기</summary>

```sh
# 파이프라인에서: 베이스 모델 자신의 tokenizer.json으로 스냅샷을 토큰화하고 인덱스를 만듭니다.
trustpipe --lake lake tokens <snapshot> --eos '<|endoftext|>' \
  --tokenizer "$(uv run hf download Qwen/Qwen2.5-0.5B-Instruct tokenizer.json --quiet)"
trustpipe --lake lake index <snapshot> --embedder intfloat/multilingual-e5-small

uv run trustmodel --lake lake train <snapshot> \
  --base-model Qwen/Qwen2.5-0.5B-Instruct --output runs/qwen --qa questions.jsonl
```

토큰 파일은 베이스 모델 `tokenizer.json`의 SHA-256으로 찾기 때문에, 모델은 언제나 자기 어휘의 id로만
학습합니다. 토큰 파일이 없으면 실행할 `trustpipe tokens` 명령을 오류 메시지로 알려줍니다.
`--qa`와 `--rag-ratio 1`을 함께 주면 모든 스텝이 질문이라 토큰 파일이 필요 없습니다.
`questions.jsonl`은 한 줄에 `{"question": ..., "answer": ..., "source_uri": ..., "evidence": ...}`
하나입니다. `source_uri`는 스냅샷에 있는 출처이고, `evidence`는 답이 들어 있는 패시지의 문장을
인용합니다. 인덱스가 그 출처를 패시지 하나로 갖고 있으면 `evidence`는 생략해도 됩니다. 예제에는
답이 든 패시지만 정답으로 보여주고, 같은 출처의 다른 패시지를 정답으로 보여주지 않습니다.

| 실행 디렉터리의 경로  | 내용                                                                  |
| --------------------- | --------------------------------------------------------------------- |
| `adapter/`            | LoRA 어댑터. 베이스 모델 위에 peft, vLLM, TGI로 불러옵니다            |
| `tokenizer/`          | 베이스 모델의 토크나이저                                              |
| `train_manifest.json` | 설정, 데이터(스냅샷, 토큰 파일, 인덱스, 질문 파일 SHA-256), 베이스 모델의 커밋과 파일별 SHA-256, 결과, 버전. 마지막에 쓰므로 있으면 끝난 실행입니다 |
| `train_log.jsonl`     | `--log-every` 스텝마다 loss, 학습률, 토큰 수, 처리량                   |
| `checkpoints/`        | 최근 체크포인트 두 개                                                 |
| `run.json`            | 가중치를 결정하는 설정과 데이터                                       |

같은 명령을 다시 실행하면 최근 체크포인트에서 이어서 학습하며, 끊기지 않은 실행과 같은 배치,
dropout, 학습률을 씁니다(CPU에서는 가중치까지 비트 단위로 같습니다). 설정, 데이터, 베이스 모델이 모두
같을 때만 이어서 학습합니다. 실행은 처음 시작한 베이스 모델 커밋에 고정되어, 이어서 학습할 때도
`eval`과 `ask`도 최신 커밋이 아니라 기록된 커밋을 불러옵니다. 그래서 기존 실행이 다른 베이스의 실행으로
잘못 취급되지 않습니다.

</details>

## 평가와 추적

```sh
uv run trustmodel --lake lake eval <snapshot> --run runs/qwen --qa held-out.jsonl --output eval.json
uv run trustmodel --lake lake eval <snapshot> --base-model Qwen/Qwen2.5-0.5B-Instruct \
  --qa held-out.jsonl --output baseline.json
uv run trustmodel --lake lake ask <snapshot> --run runs/qwen --questions questions.jsonl --output trace.json
```

`eval`은 질문마다 두 번 묻습니다. 한 번은 검색된 방해 패시지들 사이에 답이 든 패시지를 넣고, 답이
맞는지와 정확히 그 패시지를 인용했는지로 채점합니다. 다른 한 번은 그 패시지를 빼고, "답 없음"이라고
답했는지로 채점합니다. `ask`는 서비스할 때처럼 시스템을 실행하고, 패시지마다 출처, 신뢰 등급, 점수와
모델의 출력, 인용한 출처를 남깁니다. 디코딩은 greedy 방식이라 결과를 그대로 재현할 수 있습니다.

<details>
<summary>실행의 베이스 모델, 출처 수, macOS</summary>

`--run`은 그 실행이 학습한 베이스 모델을 기록된 커밋으로 불러옵니다. 베이스 모델을 다른 곳에 두는
머신(서버의 모델 볼륨, Hugging Face 캐시가 없는 이미지)에서는 그 디렉터리도 함께 지정합니다.
디렉터리에 실행이 기록해 둔 파일이 SHA-256까지 같게 들어 있을 때만 받아들이므로, 어댑터가 다른
가중치 위에 얹히는 일은 없습니다.

```sh
uv run trustmodel --lake lake ask <snapshot> --run runs/qwen --base-model /models/qwen-0.5b \
  --questions questions.jsonl --output trace.json
```

`eval`, `ask`, `serve`는 모두 실행이 학습할 때 본 것과 같은 수의 출처(`train`의 `--sources`)로
묻습니다. 베이스 모델만 쓸 때는 4개입니다. 다른 수로 물으려면 `--sources`를 지정합니다.

검색은 faiss를, 학습은 PyTorch를 씁니다. macOS에서는 둘이 한 프로세스에 있을 수 없어서, 인덱스
검색은 별도 프로세스에서 하고 질의 임베딩은 그 전에 이 프로세스에서 미리 합니다.

</details>

## 서빙

![클라이언트가 애플리케이션에 묻고, 애플리케이션이 trustmodel serve에 묻습니다. 서비스는 질문을 임베딩하고, 인덱스를 검색하고, 프롬프트를 만들고, 생성한 뒤 답과 인용을 돌려줍니다](./examples/server/architecture.svg)

```sh
uv run trustmodel --lake lake serve <snapshot> --run runs/qwen --port 8000
curl -s localhost:8000/answer -d '{"question": "대통령의 임기는 몇 년인가요?"}'
```

서버는 인덱스와 모델을 열어 둔 채 질문에 하나씩 답하며, 답은 `ask`가 질문마다 기록하는 것과 같은
형식입니다. [examples/server](./examples/server/README-ko_kr.md)에 Python과 Node에서 호출하는 코드와
사용자에게 공개하기 전에 정할 것들이 있습니다.

<details>
<summary>요청과 배포 옵션</summary>

| 요청             | 응답                                                                         |
| ---------------- | ---------------------------------------------------------------------------- |
| `GET /health`    | 스냅샷, 인덱스, 모델, 설정                                                    |
| `POST /answer`   | 패시지(출처, 신뢰 등급, 점수), 모델 출력, 인용, "답 없음" 여부, 단계별 소요 시간 |
| `POST /retrieve` | 패시지와 프롬프트(채팅 메시지와 텍스트). 생성을 직접 하는 클라이언트용(스트리밍 등) |

| 필요한 것                                    | 방법                                                        |
| -------------------------------------------- | ----------------------------------------------------------- |
| lake가 없는 서버                             | `--index <디렉터리>`: 인덱스 디렉터리 사본만 있으면 됩니다     |
| 베이스 모델이 서버의 다른 디렉터리에 있음     | `--run <run> --base-model <디렉터리>`: SHA-256으로 확인합니다 |
| vLLM, TGI, llama.cpp, Ollama에서 생성        | `--api-url http://vllm:8000/v1 --api-model <이름>`: 프롬프트는 여기서 만들어 채팅 메시지로 보내고, 이 머신에는 가중치 없이 run의 `tokenizer/`만 있으면 됩니다 |
| 신뢰할 수 있는 출처로만 답하기               | `--min-tier institutional`, 또는 요청의 `"min_tier"`          |
| 관련 근거가 없으면 답하지 않기               | `--min-cosine 0.8`: 유사도가 낮은 패시지를 버리고, 남은 것이 없으면 모델에 묻지 않고 "답 없음" 문장으로 답합니다 |
| 공유 비밀 토큰                               | 환경 변수 `TRUSTMODEL_TOKEN`: 요청에 bearer 토큰이 필요해집니다 |

이 서비스는 표준 라이브러리의 HTTP 서버입니다. TLS가 없고, 로컬 모델은 한 번에 하나씩 생성합니다.
자신의 애플리케이션이나 게이트웨이 뒤에 두세요. Python 애플리케이션이라면 HTTP 없이 같은 코드인
`trustmodel.serve.Answerer`를 직접 호출할 수 있습니다.

</details>
