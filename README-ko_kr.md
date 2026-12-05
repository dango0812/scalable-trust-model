# scalable-trust-model

[English](./README.md) | 한국어

[scalable-trust-pipeline](https://github.com/dango0812/scalable-trust-pipeline)이 만든 데이터로 모델을 파인튜닝하고 평가합니다.

| 명령               | 하는 일                                                          |
| ------------------ | ---------------------------------------------------------------- |
| `trustmodel train` | gold 스냅샷으로 베이스 모델을 LoRA 파인튜닝                       |
| `trustmodel eval`  | 학습에 쓰지 않은 질문으로 답, 인용, "답 없음" 응답을 채점          |
| `trustmodel ask`   | 검색과 모델을 거쳐 질문에 답하고, 단계마다 데이터를 기록          |

[samples/constitution](./samples/constitution)은 이 모든 과정을 대한민국 헌법으로 실행하며, 실제
실행 기록(trace)을 담고 있습니다.

## 학습

공개 베이스 모델을 파이프라인 lake의 gold 스냅샷 하나로 LoRA 파인튜닝합니다. 각 step은 두 종류의
데이터를 섞습니다.

- **지식**: 스냅샷 토큰 파일의 윈도우. 신뢰할 수 있는 텍스트로 다음 토큰을 예측합니다.
- **답변** (`--qa`를 줄 때): RAFT 예제. 질문과 함께 스냅샷 인덱스에서 검색한 번호 붙은 출처를
  보여줍니다. 모델은 출처만으로 답하고 `[n]`으로 인용하며, 답이 담긴 출처를 보여주지 않은 경우에는
  정해진 "답을 찾을 수 없음" 문장으로 답하도록 배웁니다.

```sh
uv sync --extra cpu   # CUDA 서버에서는 --extra gpu

# 파이프라인에서: 베이스 모델 자신의 tokenizer.json으로 스냅샷을 토큰화하고 인덱스를 만듭니다.
trustpipe --lake lake tokens <snapshot> --eos '<|endoftext|>' \
  --tokenizer "$(uv run hf download Qwen/Qwen2.5-0.5B-Instruct tokenizer.json --quiet)"
trustpipe --lake lake index <snapshot> --embedder intfloat/multilingual-e5-small

uv run trustmodel --lake lake train <snapshot> \
  --base-model Qwen/Qwen2.5-0.5B-Instruct --output runs/qwen-0.5b --qa questions.jsonl
```

토큰 파일은 베이스 모델 `tokenizer.json`의 SHA-256으로 찾기 때문에, 모델은 언제나 자기 어휘의 id로만
학습합니다. 토큰 파일이 없으면 실행할 `trustpipe tokens` 명령을 오류 메시지로 알려줍니다.
`questions.jsonl`은 한 줄에 `{"question": ..., "answer": ..., "source_uri": ..., "evidence": ...}`
하나입니다. `source_uri`는 스냅샷에 있는 출처이고, `evidence`는 답이 들어 있는 패시지의 문장을
인용합니다. 인덱스가 그 출처를 패시지 하나로 갖고 있으면 `evidence`는 생략해도 됩니다. 예제에는
답이 든 패시지만 정답으로 보여주고, 같은 출처의 다른 패시지를 정답으로 보여주지 않습니다. 모든 설정은
`uv run trustmodel train --help`로 볼 수 있습니다.

실행 디렉터리에는 다음이 남습니다.

| 경로                  | 내용                                                                  |
| --------------------- | --------------------------------------------------------------------- |
| `adapter/`            | LoRA 어댑터. 베이스 모델 위에 peft, vLLM, TGI로 불러옵니다            |
| `tokenizer/`          | 베이스 모델의 토크나이저                                              |
| `train_manifest.json` | 설정, 데이터(스냅샷, 토큰 파일, 인덱스, 질문 파일 SHA-256), 결과, 버전. 마지막에 쓰므로 있으면 끝난 실행입니다 |
| `train_log.jsonl`     | `--log-every` step마다 loss, 학습률, 토큰 수, 처리량                   |
| `checkpoints/`        | 최근 체크포인트 두 개                                                 |
| `run.json`            | 가중치를 결정하는 설정과 데이터                                       |

같은 명령을 다시 실행하면 최근 체크포인트에서 이어서 학습하며, 끊기지 않은 실행과 같은 배치,
dropout, 학습률을 씁니다(CPU에서는 가중치까지 비트 단위로 같습니다). 설정, 데이터, 베이스 모델이 모두
같을 때만 이어서 학습합니다.

## 평가와 추적

```sh
uv run trustmodel --lake lake eval <snapshot> --run runs/qwen-0.5b --qa held-out.jsonl --output eval.json
uv run trustmodel --lake lake eval <snapshot> --base-model Qwen/Qwen2.5-0.5B-Instruct \
  --qa held-out.jsonl --output baseline.json
uv run trustmodel --lake lake ask <snapshot> --run runs/qwen-0.5b --questions questions.jsonl --output trace.json
```

`eval`은 질문마다 두 번 묻습니다. 한 번은 검색된 방해 패시지들 사이에 답이 든 패시지를 넣고, 답이
맞는지와 정확히 그 패시지를 인용했는지로 채점합니다. 다른 한 번은 그 패시지를 빼고, "답 없음"이라고
답했는지로 채점합니다. `ask`는 서비스할 때처럼 시스템을 실행합니다. 인덱스의 임베딩 모델이 패시지를
찾고, 언어 모델이 그 패시지로 답합니다. 기록(trace)에는 패시지마다 출처, 신뢰 등급, 점수와, 모델의
출력, 인용한 출처가 남습니다. 디코딩은 greedy 방식이라 결과를 그대로 재현할 수 있습니다.

검색은 faiss를, 학습은 PyTorch를 씁니다. macOS에서는 둘이 한 프로세스에 있을 수 없어서, 인덱스
검색은 별도 프로세스에서 하고 질의 임베딩은 그 전에 이 프로세스에서 미리 합니다.
