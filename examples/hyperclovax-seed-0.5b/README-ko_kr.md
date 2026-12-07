# 대한민국 헌법으로 학습한 HyperCLOVA X SEED Text Instruct 0.5B

[English](./README.md) | 한국어

[samples/constitution](../../samples/constitution)으로 파인튜닝한
[naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B](https://huggingface.co/naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B)(NAVER) 샘플이며,
[`examples/finetune.sh`](../finetune.sh)로 만들었습니다. 가중치는 git에 넣지 않습니다. 이
디렉터리에는 실행이 남긴 기록과, 같은 실행을 다시 만드는 명령이 있습니다.

한국어를 위해 만든 모델입니다. 같은 프롬프트에 다섯 모델 중 가장 적은 토큰을 쓰므로, 같은 질문에 답하는 비용이 가장 적습니다.

## 아키텍처

![번호 붙은 패시지와 질문으로 된 프롬프트가 고정된 베이스 모델을 지나갑니다. 모든 선형 계층에 학습된 저랭크 행렬 쌍이 더해지고, 모델은 인용과 함께 답하거나 "답 없음" 문장으로 답합니다](./architecture.svg)

|                |                                                                        |
| -------------- | ---------------------------------------------------------------------- |
| 베이스 모델    | 파라미터 566.3 M, 24개 층, hidden size 1024, 위치 8,192개, 가중치 1,133 MB. 학습하지 않고 고정합니다 |
| 어댑터         | 모든 선형 계층(`down_proj`, `gate_proj`, `k_proj`, `o_proj`, `q_proj`, `up_proj`, `v_proj`)에 붙는 rank 16 LoRA. 파라미터 9.8 M(베이스의 1.7%), 파일 39 MB |
| 고정된 커밋    | 베이스 모델의 커밋 `3da5046fb019`. manifest에는 베이스 파일별 SHA-256도 남습니다 |
| 프롬프트       | 턴 표시는 `<\|im_start\|>` … `<\|im_end\|>`이고, 지시문은 시스템 메시지로 들어갑니다. `trace.json`의 질문들은 출처 2개일 때 188~708 토큰(중앙값 313)이고, 기본값인 4개일 때는 402~880 토큰(중앙값 620)입니다 |
| 문서 구분 토큰 | `<\|endoftext\|>`. 이 모델로 `trustpipe tokens`를 실행할 때의 `--eos` 값입니다 |
| 라이선스       | HyperCLOVA X SEED 모델 라이선스(Apache나 MIT가 아닌 자체 약관). 작성 시점의 모델 카드 기준이므로, 배포 전에 모델 카드를 직접 확인하세요 |

## 이 실행이 한 일

노트북 CPU에서 100스텝을 9분 동안 학습했습니다. 스텝마다 학습 질문 99개 중에서 무작위로
뽑은 답변 예제 하나를 패시지 2개와 함께 봅니다. CPU에 맞춘 샘플이어서, 학습이 무엇을 바꾸는지
보기에는 충분하지만 믿고 쓸 모델을 만들기에는 짧습니다. 그다음 베이스 모델과 이 실행이 held-out
질문 30개에 패시지 2개씩으로 두 번 답했습니다. 한 번은 답이 든 패시지를 포함했고, 한 번은
뺐습니다.

| held-out 질문 30개                | 베이스 모델 | 이 실행 |
| ---------------------------------------- | ----------- | ------- |
| 출처 제시: 답이 맞음                   | 0%          | 47%     |
| 출처 제시: 그 출처를 인용함               | 0%          | 83%     |
| 출처 제시: 답도 맞고 인용도 함             | 0%          | 37%     |
| 출처 제시: "답 없음"이라고 함(오답)         | 93%         | 3%      |
| 출처 제외: "답 없음"이라고 함(정답)         | 93%         | 30%     |

베이스 모델은 프롬프트를 따르지 않습니다. 출력 60개가 모두 프롬프트 마지막 줄의 이름표
`No-answer sentence:`로 시작하고, 그중 56개는 이어서 그 문장을 그대로 적습니다.
보고서는 이를 "답 없음"으로 세므로(93%), 베이스 열의 숫자는 모델에 없는 신중함을 보여줍니다. 학습한
실행은 30번 중 29번을 학습한 형식으로 답하고, 83%에서 답이 든 출처를 인용하며, 37%가 정답이면서
인용도 맞습니다. 패시지는 찾아내지만 답의 낱말을 틀리는 경우가 많습니다(`민주공화국` 대신
`민주공화당`).

이 모델은 턴을 `<|im_end|>`로 닫는데, 텍스트 끝 토큰은 `<|endofturn|>`입니다.
`trustmodel`은 둘 중 어느 것에서든 생성을 멈춥니다. 생성을 모델 서버에
맡기면(`--api-url`) 답이 어디서 끝나는지는 그 서버가 정하므로, `<|im_end|>`에서
멈추는지 확인하세요.

출처를 제시했을 때의 처음 세 질문입니다.

| 질문 | 정답 | 베이스 모델 | 이 실행 |
| ---- | ---- | ----------- | ------- |
| 현행 헌법 전문에 따르면 대한민국임시정부는 무엇으로 건립되었나요? | 3ㆍ1운동 | No-answer sentence: 제공된 출처에서 답을 찾을 수 없습니다. | 제공된 출처에서 답을 찾을 수 없습니다. |
| 헌법상 대한민국의 국가 형태는 무엇인가요? | 민주공화국 | No-answer sentence: 제공된 출처에서 답을 찾을 수 없습니다. | 민주공화당 [1] |
| 헌법이 정한 대한민국의 영토는 어디인가요? | 한반도와 그 부속도서 | No-answer sentence: 제공된 출처에서 답을 찾을 수 없습니다. | 한반도와 그 부속도서 [1] |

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

SOURCES=2 MAX_NEW_TOKENS=48 sh examples/finetune.sh hyperclovax-seed-0.5b naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B \
  --steps 100 --batch-size 1 --grad-accum 1 --learning-rate 0.0003 --warmup-steps 5 \
  --rag-ratio 1 --log-every 10 --checkpoint-every 25 --device cpu
```

어댑터가 든 run 디렉터리는 `runs/hyperclovax-seed-0.5b`입니다. 실제로 쓸 실행이라면 GPU에서 기본값(스텝마다
16행, 출처 4개)으로 학습하고 지식 윈도우도 함께 넣으세요. 지식 윈도우에는 이 모델의 토큰 파일이
필요합니다. 아래 명령은 여기서 실행해 보지 않았습니다.

```sh
uv sync --extra gpu                                       # CUDA용 PyTorch
uv run trustpipe --lake lake tokens 6bbf519adcf979c9 --eos '<|endoftext|>' \
  --tokenizer "$(uv run hf download naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B tokenizer.json --quiet)"
sh examples/finetune.sh hyperclovax-seed-0.5b naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B --steps 100
```

기본값의 스텝 하나는 16행이고 그 절반이 답변 예제이므로, 이 100스텝은 질문 99개를 여덟 번쯤
도는 분량입니다. 위의 실행이 본 예제는 모두 100개입니다. 기본값인 1,000스텝은 더 큰 질문
세트에 맞춘 값입니다.

## 적용하기

![trustpipe가 스냅샷과 인덱스를 만들고, trustmodel train이 run 디렉터리를 쓰고, eval과 ask로 확인한 뒤, run 디렉터리를 한 프로세스에서, 모델 서버와 함께, 또는 애플리케이션 안에서 서빙합니다](./apply.svg)

```sh
# 한 프로세스에서: 검색, 프롬프트, 생성.
uv run trustmodel --lake lake serve 6bbf519adcf979c9 --run runs/hyperclovax-seed-0.5b --port 8000
curl -s localhost:8000/answer -d '{"question": "국회의원의 임기는 몇 년인가요?"}'

# 어댑터를 불러오는 모델 서버에서 생성. vLLM 예시이며, 여기서 실행해 보지는 않았습니다.
# 사용하는 서버가 `llama` 아키텍처와 LoRA 어댑터를 지원하는지 확인하세요.
vllm serve naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B --revision 3da5046fb0195d14f2497de198136987d35fd644 \
  --enable-lora --lora-modules hyperclovax-seed-0.5b=runs/hyperclovax-seed-0.5b/adapter
uv run trustmodel --lake lake serve 6bbf519adcf979c9 --run runs/hyperclovax-seed-0.5b \
  --api-url http://localhost:8000/v1 --api-model hyperclovax-seed-0.5b --port 8100

# 어댑터를 불러오지 못하는 서버: 어댑터를 가중치에 병합한 모델을 서빙합니다.
uv run python examples/server/python/merge.py runs/hyperclovax-seed-0.5b merged/hyperclovax-seed-0.5b
uv run trustmodel --lake lake serve 6bbf519adcf979c9 --base-model merged/hyperclovax-seed-0.5b --sources 2
```

`--run`으로 서빙하면 이 실행이 학습한 대로 질문마다 패시지 2개로 묻습니다. 다른 수로 물으려면
`--sources`를 지정합니다. 병합 디렉터리는 더 이상 run을 가리키지 않으므로 `--sources`가
필요합니다. lake가 없는 서버에서는 인덱스 디렉터리를 복사해 `--index`로 지정하고, 베이스 모델이
디렉터리에 있으면 `--base-model <디렉터리>`를 추가합니다. 이 디렉터리는 manifest의 해시와
대조합니다. 서비스를 호출하는 Python과 Node 코드, 병합 스크립트, 서비스를 사용자에게 공개하기 전에
정할 것들은 [examples/server](../server/README-ko_kr.md)에 있습니다.
