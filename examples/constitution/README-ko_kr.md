# 샘플: 대한민국 헌법

[English](./README.md) | 한국어

시스템 전체를 작은 규모로 실제로 돌려본 예시입니다. 대한민국 헌법 원문이 데이터 파이프라인을
거치고, 질문 30개가 서로 연결된 두 모델을 거칩니다. 임베딩 모델이 패시지를 찾고, 언어 모델이
그 패시지를 근거로 인용하며 답합니다. `trace.json`에는 각 단계가 만든 데이터가 그대로 들어 있습니다.

| 파일                   | 내용                                                                      |
| ---------------------- | ------------------------------------------------------------------------- |
| `constitution.warc.gz` | 국가법령정보센터(law.go.kr)가 보낸 원문 응답. `fetch.py`로 기록(2026-12-02) |
| `prepare.py`           | 원문을 전문과 제1조~제130조로 나눠 문서 하나씩 만들고, law.go.kr의 조문 URL을 출처로 붙여 gold 스냅샷을 만듭니다 |
| `sources.toml`         | 출처 레지스트리: 이 법령, 신뢰 등급 `primary`                               |
| `gold.toml`            | gold 정책과, 파이프라인 기본값과 다르게 둔 이유                             |
| `questions.jsonl`      | 평가용 질문 30개(학습에 쓰지 않음). 각각 답, 조문 URL, 답이 들어 있는 문장(`evidence`)이 있습니다. 답이 evidence 안에, evidence가 조문 안에 있는지 테스트가 확인합니다 |
| `train.jsonl`          | 학습용 질문 99개. 형식은 같고, 평가용 질문이 다루지 않는 조문 99개에 하나씩입니다. 이것도 테스트가 확인합니다 |
| `trace.json`           | 아래 `trustmodel ask`의 출력                                                |

헌법을 비롯한 법령은 저작권 보호를 받지 않습니다(저작권법 제7조).

## 실행

```sh
uv run python examples/constitution/prepare.py lake        # 스냅샷 id 출력: 6bbf519adcf979c9
uv run trustpipe --lake lake index 6bbf519adcf979c9 --embedder intfloat/multilingual-e5-small
uv run trustmodel --lake lake ask 6bbf519adcf979c9 \
  --base-model Qwen/Qwen2.5-0.5B-Instruct \
  --questions examples/constitution/questions.jsonl --output trace.json
```

macOS에서는 신경망 임베더로 `trustpipe index`를 실행하면 크래시가 납니다. PyTorch와 faiss가 각자
OpenMP 런타임을 갖고 있는데, 파이프라인이 둘을 한 프로세스에 올리기 때문입니다. 파이프라인이
고쳐지기 전까지는 PyTorch를 먼저 불러오고, 두 번째 런타임이 시작되도록 허용하세요.

```sh
KMP_DUPLICATE_LIB_OK=TRUE uv run python -c "import torch, sys; from trustpipe.cli import main; \
sys.exit(main(['--lake', 'lake', 'index', '6bbf519adcf979c9', '--embedder', 'intfloat/multilingual-e5-small']))"
```

`trustmodel`은 둘을 분리해 둡니다. 질의 임베딩은 자기 프로세스에서 하고, 인덱스 검색은 별도
프로세스에서 합니다.

## trace가 보여주는 것

`trace.json`은 파인튜닝 없이 `Qwen/Qwen2.5-0.5B-Instruct`로 노트북 CPU에서 만든 결과입니다.
CPU로는 몇 분, GPU나 맥북(MPS)으로는 1분이 채 걸리지 않습니다. 질문마다 세 단계가 기록됩니다.

```text
대통령의 임기는 몇 년인가요?
├─ 검색: multilingual-e5-small + BM25, 순위 융합
│   [1] …/대한민국헌법/제70조   primary  cosine 0.887  bm25 14.4   대통령의 임기는 5년으로 하며, 중임할 수 없다.
│   [2] …/대한민국헌법/제68조   primary  cosine 0.860  bm25  9.3
│   [3] …/대한민국헌법/제98조   primary  cosine 0.834  bm25 10.0   (감사원장의 임기는 4년)
│   [4] …/대한민국헌법/제105조  primary  cosine 0.841  bm25  8.5   (대법원장의 임기는 6년)
├─ 생성: Qwen2.5-0.5B-Instruct, 패시지 4개와 질문
│   출력: "5년"
└─ 답: 인용 없음. 기대 답 "5년"(제70조): 검색 ✓, 인용 ✗, 정답 ✓
```

질문 30개 전체 결과:

| 단계 | 결과                                                         |
| ---- | ------------------------------------------------------------ |
| 검색 | 답이 담긴 조문이 30개 중 30개 모두 1위                        |
| 생성 | 출력에 기대 답이 들어 있는 경우 30개 중 15개, 패시지를 그대로 옮긴 경우가 많음 |
| 인용 | `[n]` 인용 0개, "답을 찾을 수 없습니다" 0개                   |

검색은 이미 제 역할을 하고 있습니다. 베이스 모델은 맞는 패시지를 읽고도 학습된 형식으로 답하지
못합니다. 출력의 절반은 조문 번호("제12조")나 틀린 숫자("40세"가 아니라 "1세")를 내어 답을
놓치고, 출처를 인용한 출력은 하나도 없습니다.

`trace.json`의 출처 URI는 파이프라인이 저장한 그대로 퍼센트 인코딩되어 있습니다. 모델이 읽는
프롬프트에는 위 예시처럼 디코딩된 주소가 들어가서, 제70조의 주소가 78토큰이 아니라 22토큰입니다.

## 학습하고 비교하기

이 차이를 메우는 것이 `trustmodel train`입니다. RAFT 예제로 번호 붙은 출처만 보고 답하고, 그
출처를 인용하고, 출처가 없으면 "답 없음"이라고 하도록 학습시킵니다. `train.jsonl`에는 학습용 질문
99개가 있고, 모두 `questions.jsonl`의 질문이 다루지 않는 조문에 관한 것입니다. 그래서 30개는
학습에 쓰이지 않은 채로 남고, 모델은 답하는 법을 배운 적 없는 조문으로 평가받습니다.

```sh
uv run trustpipe --lake lake tokens 6bbf519adcf979c9 --eos '<|endoftext|>' \
  --tokenizer "$(uv run hf download Qwen/Qwen2.5-0.5B-Instruct tokenizer.json --quiet)"
uv run trustmodel --lake lake train 6bbf519adcf979c9 --base-model Qwen/Qwen2.5-0.5B-Instruct \
  --output runs/constitution --qa examples/constitution/train.jsonl

# 학습한 실행과 베이스 모델을 같은 질문으로 평가합니다.
uv run trustmodel --lake lake eval 6bbf519adcf979c9 --run runs/constitution \
  --qa examples/constitution/questions.jsonl --output eval-tuned.json
uv run trustmodel --lake lake eval 6bbf519adcf979c9 --base-model Qwen/Qwen2.5-0.5B-Instruct \
  --qa examples/constitution/questions.jsonl --output eval-base.json
uv run trustmodel --lake lake ask 6bbf519adcf979c9 --run runs/constitution \
  --questions examples/constitution/questions.jsonl --output trace-tuned.json
```

기본 설정(16행짜리 step 1,000번, 행마다 최대 2,048토큰)은 GPU에 맞춰져 있습니다. CPU에서는
`--steps`, `--batch-size`, `--seq-len`을 낮추세요. 질문 100개는 답의 형식을 가르치기에는 충분하지만,
모델이 헌법을 알게 만들지는 못하고 모델을 평가하기에도 부족합니다. 그러려면 더 큰 질문 세트가
필요합니다.
