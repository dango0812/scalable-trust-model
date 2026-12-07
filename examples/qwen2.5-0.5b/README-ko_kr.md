# 대한민국 헌법으로 학습한 Qwen2.5-0.5B-Instruct

[English](./README.md) | 한국어

[samples/constitution](../../samples/constitution)으로 파인튜닝한
[Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)(Alibaba Cloud) 샘플이며,
[`examples/finetune.sh`](../finetune.sh)로 만들었습니다. 가중치는 git에 넣지 않습니다. 이
디렉터리에는 실행이 남긴 기록과, 같은 실행을 다시 만드는 명령이 있습니다.

이 저장소의 명령 예시가 쓰는 모델입니다. 다국어 모델이고, 노트북에서 학습하고 서빙할 수 있을 만큼 작습니다.

## 아키텍처

![번호 붙은 패시지와 질문으로 된 프롬프트가 고정된 베이스 모델을 지나갑니다. 모든 선형 계층에 학습된 저랭크 행렬 쌍이 더해지고, 모델은 인용과 함께 답하거나 "답 없음" 문장으로 답합니다](./architecture.svg)

|                |                                                                        |
| -------------- | ---------------------------------------------------------------------- |
| 베이스 모델    | 파라미터 494.0 M, 24개 층, hidden size 896, 위치 32,768개, 가중치 988 MB. 학습하지 않고 고정합니다 |
| 어댑터         | 모든 선형 계층(`down_proj`, `gate_proj`, `k_proj`, `o_proj`, `q_proj`, `up_proj`, `v_proj`)에 붙는 rank 16 LoRA. 파라미터 8.8 M(베이스의 1.8%), 파일 35 MB |
| 고정된 커밋    | 베이스 모델의 커밋 `7ae557604adf`. manifest에는 베이스 파일별 SHA-256도 남습니다 |
| 프롬프트       | 턴 표시는 `<\|im_start\|>` … `<\|im_end\|>`이고, 지시문은 시스템 메시지로 들어갑니다. `trace.json`의 질문들은 출처 2개일 때 213~893 토큰(중앙값 378)이고, 기본값인 4개일 때는 476~1,089 토큰(중앙값 797)입니다 |
| 문서 구분 토큰 | `<\|endoftext\|>`. 이 모델로 `trustpipe tokens`를 실행할 때의 `--eos` 값입니다 |
| 라이선스       | Apache-2.0. 작성 시점의 모델 카드 기준이므로, 배포 전에 모델 카드를 직접 확인하세요 |

## 이 실행이 한 일

노트북 CPU에서 100스텝을 10분 동안 학습했습니다. 스텝마다 학습 질문 99개 중에서 무작위로
뽑은 답변 예제 하나를 패시지 2개와 함께 봅니다. CPU에 맞춘 샘플이어서, 학습이 무엇을 바꾸는지
보기에는 충분하지만 믿고 쓸 모델을 만들기에는 짧습니다. 그다음 베이스 모델과 이 실행이 held-out
질문 30개에 패시지 2개씩으로 두 번 답했습니다. 한 번은 답이 든 패시지를 포함했고, 한 번은
뺐습니다.

| held-out 질문 30개                | 베이스 모델 | 이 실행 |
| ---------------------------------------- | ----------- | ------- |
| 출처 제시: 답이 맞음                   | 57%         | 70%     |
| 출처 제시: 그 출처를 인용함               | 0%          | 80%     |
| 출처 제시: 답도 맞고 인용도 함             | 0%          | 63%     |
| 출처 제시: "답 없음"이라고 함(오답)         | 0%          | 10%     |
| 출처 제외: "답 없음"이라고 함(정답)         | 0%          | 40%     |

베이스 모델은 이미 한국어를 읽습니다. 조문을 그대로 인용해 답하는 경우가 많고 출력의 57%에 기대한 답이
들어 있지만, 출처를 인용하지 않고 "답 없음"이라고도 하지 않습니다. 100스텝 뒤에는 답 30개 중
27개가 짧은 답 뒤에 `[n]`을 붙인 형식이고, 63%가 정답이면서 출처도 인용합니다. 대신 답이 든
패시지를 보여줬는데도 "답 없음"이라고 한 질문이 3개 생겼습니다. 답이 든 패시지를 빼면 30번 중
12번은 "답 없음"이라고 하고, 나머지 18번은 그래도 답을 냅니다.

출처를 제시했을 때의 처음 세 질문입니다.

| 질문 | 정답 | 베이스 모델 | 이 실행 |
| ---- | ---- | ----------- | ------- |
| 현행 헌법 전문에 따르면 대한민국임시정부는 무엇으로 건립되었나요? | 3ㆍ1운동 | 대한민국임시정부 | 제공된 출처에서 답을 찾을 수 없습니다. |
| 헌법상 대한민국의 국가 형태는 무엇인가요? | 민주공화국 | 제1조 ①대한민국은 민주공화국이다. | 민주공화국 [1] |
| 헌법이 정한 대한민국의 영토는 어디인가요? | 한반도와 그 부속도서 | 영토는 한반도와 그 부속도서로 한다. | 한반도와 그 부속도서 [1] |

| 파일                                | 내용                                                    |
| ----------------------------------- | ------------------------------------------------------- |
| `train_manifest.json`               | 설정, 데이터, 베이스 모델의 커밋과 파일 해시, 결과, 버전 |
| `train_log.jsonl`                   | 10스텝마다의 loss와 학습률                             |
| `eval-base.json`, `eval-tuned.json` | 베이스 모델과 이 실행의 모든 출력과 점수                |
| `trace.json`                        | 이 실행이 같은 질문에 검색을 거쳐 답한 기록: 패시지, 점수, 출력, 인용 |

## 다시 만들기

```sh
uv sync --extra cpu
uv run python samples/constitution/prepare.py lake        # 스냅샷 6bbf519adcf979c9
uv run trustpipe --lake lake index 6bbf519adcf979c9 --embedder intfloat/multilingual-e5-small

SOURCES=2 MAX_NEW_TOKENS=48 sh examples/finetune.sh qwen2.5-0.5b Qwen/Qwen2.5-0.5B-Instruct \
  --steps 100 --batch-size 1 --grad-accum 1 --learning-rate 0.0003 --warmup-steps 5 \
  --rag-ratio 1 --log-every 10 --checkpoint-every 25 --device cpu
```

어댑터가 든 run 디렉터리는 `runs/qwen2.5-0.5b`입니다. 실제로 쓸 실행이라면 GPU에서 기본값(스텝마다
16행, 출처 4개)으로 학습하고 지식 윈도우도 함께 넣으세요. 지식 윈도우에는 이 모델의 토큰 파일이
필요합니다. 아래 명령은 여기서 실행해 보지 않았습니다.

```sh
uv sync --extra gpu                                       # CUDA용 PyTorch
uv run trustpipe --lake lake tokens 6bbf519adcf979c9 --eos '<|endoftext|>' \
  --tokenizer "$(uv run hf download Qwen/Qwen2.5-0.5B-Instruct tokenizer.json --quiet)"
sh examples/finetune.sh qwen2.5-0.5b Qwen/Qwen2.5-0.5B-Instruct --steps 100
```

기본값의 스텝 하나는 16행이고 그 절반이 답변 예제이므로, 이 100스텝은 질문 99개를 여덟 번쯤
도는 분량입니다. 위의 실행이 본 예제는 모두 100개입니다. 기본값인 1,000스텝은 더 큰 질문
세트에 맞춘 값입니다.

## 적용하기

![trustpipe가 스냅샷과 인덱스를 만들고, trustmodel train이 run 디렉터리를 쓰고, eval과 ask로 확인한 뒤, run 디렉터리를 한 프로세스에서, 모델 서버와 함께, 또는 애플리케이션 안에서 서빙합니다](./apply.svg)

```sh
# 한 프로세스에서: 검색, 프롬프트, 생성.
uv run trustmodel --lake lake serve 6bbf519adcf979c9 --run runs/qwen2.5-0.5b --port 8000
curl -s localhost:8000/answer -d '{"question": "국회의원의 임기는 몇 년인가요?"}'

# 어댑터를 불러오는 모델 서버에서 생성. vLLM 예시이며, 여기서 실행해 보지는 않았습니다.
# 사용하는 서버가 `qwen2` 아키텍처와 LoRA 어댑터를 지원하는지 확인하세요.
vllm serve Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
  --enable-lora --lora-modules qwen2.5-0.5b=runs/qwen2.5-0.5b/adapter
uv run trustmodel --lake lake serve 6bbf519adcf979c9 --run runs/qwen2.5-0.5b \
  --api-url http://localhost:8000/v1 --api-model qwen2.5-0.5b --port 8100

# 어댑터를 불러오지 못하는 서버: 어댑터를 가중치에 병합한 모델을 서빙합니다.
uv run python examples/server/python/merge.py runs/qwen2.5-0.5b merged/qwen2.5-0.5b
uv run trustmodel --lake lake serve 6bbf519adcf979c9 --base-model merged/qwen2.5-0.5b --sources 2
```

`--run`으로 서빙하면 이 실행이 학습한 대로 질문마다 패시지 2개로 묻습니다. 다른 수로 물으려면
`--sources`를 지정합니다. 병합 디렉터리는 더 이상 run을 가리키지 않으므로 `--sources`가
필요합니다. lake가 없는 서버에서는 인덱스 디렉터리를 복사해 `--index`로 지정하고, 베이스 모델이
디렉터리에 있으면 `--base-model <디렉터리>`를 추가합니다. 이 디렉터리는 manifest의 해시와
대조합니다. 서비스를 호출하는 Python과 Node 코드, 병합 스크립트, 서비스를 사용자에게 공개하기 전에
정할 것들은 [examples/server](../server/README-ko_kr.md)에 있습니다.
