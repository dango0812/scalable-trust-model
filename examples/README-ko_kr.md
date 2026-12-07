# 예제

[English](./README.md) | 한국어

| 디렉터리                 | 내용                                                                 |
| ------------------------ | -------------------------------------------------------------------- |
| [`qwen2.5-0.5b`](./qwen2.5-0.5b/README-ko_kr.md) | 헌법 샘플로 파인튜닝한 Qwen2.5-0.5B-Instruct(Alibaba Cloud) |
| [`hyperclovax-seed-0.5b`](./hyperclovax-seed-0.5b/README-ko_kr.md) | 헌법 샘플로 파인튜닝한 HyperCLOVA X SEED Text Instruct 0.5B(NAVER) |
| [`lfm2-350m`](./lfm2-350m/README-ko_kr.md) | 헌법 샘플로 파인튜닝한 LFM2-350M(Liquid AI) |
| [`granite-4.0-350m`](./granite-4.0-350m/README-ko_kr.md) | 헌법 샘플로 파인튜닝한 Granite 4.0 350M(IBM) |
| [`smollm2-135m`](./smollm2-135m/README-ko_kr.md) | 헌법 샘플로 파인튜닝한 SmolLM2-135M-Instruct(Hugging Face) |
| [`finetune.sh`](./finetune.sh) | 위 디렉터리를 만든 스크립트: 학습, 베이스 모델과 실행의 채점, trace 기록 |
| [`server`](./server/README-ko_kr.md) | 서빙 중인 실행을 Python과 Node에서 호출하는 코드, 사용자에게 공개하기 전에 정할 것들 |

## 샘플 파인튜닝

작은 베이스 모델 다섯 개를 같은 명령으로 [samples/constitution](../samples/constitution)에
학습했습니다. 노트북 CPU에서 100스텝, 스텝마다 패시지 2개가 붙은 답변 예제 하나입니다.
가중치는 git에 없습니다. 디렉터리마다 실행이 남긴 기록(manifest, 로그, 베이스 모델과 실행의 점수,
trace), 모델과 어댑터의 그림, 그리고 실행을 서버에 적용하는 방법이 있습니다.

![모델마다 베이스 모델과 실행의 정답 비율, 출처 인용 비율, 답 없음 응답 비율](./results.svg)

held-out 질문 30개에 패시지 2개씩으로 물었을 때의 베이스 모델 → 실행 점수입니다.

| 모델 | 파라미터 | 어댑터 | 프롬프트 토큰 | 학습 시간 | 정답 | 출처 인용 | 정답과 인용 | 출처 제외 시 "답 없음" |
| ---- | -------- | ------ | ------------- | --------- | ---- | --------- | ----------- | ---------------------- |
| [Qwen2.5 0.5B](./qwen2.5-0.5b/README-ko_kr.md) | 494.0 M | 8.8 M | 378 | 10 min | 57% → 70% | 0% → 80% | 0% → 63% | 0% → 40% |
| [HyperCLOVA X SEED 0.5B](./hyperclovax-seed-0.5b/README-ko_kr.md) | 566.3 M | 9.8 M | 313 | 9 min | 0% → 47% | 0% → 83% | 0% → 37% | 93% → 30% |
| [LFM2 350M](./lfm2-350m/README-ko_kr.md) | 354.5 M | 6.0 M | 398 | 11 min | 7% → 77% | 7% → 87% | 3% → 70% | 0% → 30% |
| [Granite 4.0 350M](./granite-4.0-350m/README-ko_kr.md) | 352.4 M | 6.7 M | 513 | 11 min | 7% → 37% | 3% → 60% | 0% → 37% | 80% → 80% |
| [SmolLM2 135M](./smollm2-135m/README-ko_kr.md) | 134.5 M | 4.9 M | 965 | 12 min | 0% → 7% | 0% → 43% | 0% → 3% | 47% → 7% |

프롬프트 토큰은 각 trace의 질문들에 출처 2개를 붙였을 때의 중앙값입니다. 같은 글이라도
토크나이저마다 토큰 수가 다릅니다. 앞의 세 점수는 답이 든 패시지를 함께 보여줬을 때이고, 마지막은
그 패시지를 뺐을 때입니다. 이때는 "답 없음"이 옳은 답입니다.

다섯 실행이 보여주는 것은 다음과 같습니다.

- **형식을 먼저 배웁니다.** 어느 베이스 모델도 질문의 7%를 넘겨 출처를 인용하지 않습니다.
  100스텝 뒤에는 모든 실행이 짧은 답과 `[n]`으로 답하고, 다섯 중 넷은 질문의 60~87%에서
  답이 든 패시지를 인용합니다.
- **답이 맞는지는 베이스 모델에 달려 있습니다.** LFM2-350M(정답과 인용 70%)과
  Qwen2.5-0.5B(63%)는 패시지를 읽고 답합니다. HyperCLOVA X SEED 0.5B와
  Granite 4.0 350M은 37%입니다. SmolLM2-135M은 형식만 배우고 낱말은
  추측합니다(3%).
- **"답 없음"이 약합니다.** 학습 예제 다섯 중 하나쯤만 출처를 뺀 예제여서(`oracle_rate`
  0.8), 100스텝 동안 실행이 보는 그런 예제는 스무 개 남짓입니다. 출처를 빼면 네 실행은 질문의
  7~40%에서 "답 없음"이라고 합니다. Granite는 80%이지만, 답이 든 패시지를 보여준 질문의
  37%에서도 "답 없음"이라고 합니다.
- **베이스 모델의 "답 없음"은 복사일 수 있습니다.** HyperCLOVA X, Granite,
  SmolLM2는 학습 전에도 프롬프트에 있는 답 없음 문장을, 흔히 그 앞의 이름표(`No-answer
  sentence: …`)까지 그대로 되풀이하는데, 보고서는 이를 "답 없음"으로 셉니다. 베이스 열은
  `eval-base.json`의 출력과 함께 읽으세요.

질문은 30개이므로 질문 하나가 약 3%p입니다. 모델 사이의 몇 %p 차이는 의미 있는 결과가 아닙니다.
이 실행들은 노트북 CPU에 맞춘 크기이며 믿고 쓸 모델이 아닙니다. 베이스 모델을 판단하려면 GPU에서 더
길게(더 많은 스텝, 기본값인 출처 4개) 학습하세요.

## 직접 실행하기

```sh
uv sync --extra cpu
uv run python samples/constitution/prepare.py lake        # 스냅샷 6bbf519adcf979c9
uv run trustpipe --lake lake index 6bbf519adcf979c9 --embedder intfloat/multilingual-e5-small

SOURCES=2 MAX_NEW_TOKENS=48 sh examples/finetune.sh qwen2.5-0.5b Qwen/Qwen2.5-0.5B-Instruct \
  --steps 100 --batch-size 1 --grad-accum 1 --learning-rate 0.0003 --warmup-steps 5 \
  --rag-ratio 1 --log-every 10 --checkpoint-every 25 --device cpu
```

각 디렉터리의 README에 그 실행의 명령, GPU에서 더 오래 학습할 때의 설정, 서빙 명령이 있습니다.
