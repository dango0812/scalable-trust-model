# Examples

English | [한국어](./README-ko_kr.md)

| Directory                | What                                                                 |
| ------------------------ | -------------------------------------------------------------------- |
| [`qwen2.5-0.5b`](./qwen2.5-0.5b) | Qwen2.5-0.5B-Instruct (Alibaba Cloud), fine-tuned on the constitution sample |
| [`hyperclovax-seed-0.5b`](./hyperclovax-seed-0.5b) | HyperCLOVA X SEED Text Instruct 0.5B (NAVER), fine-tuned on the constitution sample |
| [`lfm2-350m`](./lfm2-350m) | LFM2-350M (Liquid AI), fine-tuned on the constitution sample |
| [`granite-4.0-350m`](./granite-4.0-350m) | Granite 4.0 350M (IBM), fine-tuned on the constitution sample |
| [`smollm2-135m`](./smollm2-135m) | SmolLM2-135M-Instruct (Hugging Face), fine-tuned on the constitution sample |
| [`finetune.sh`](./finetune.sh) | the script that made each of them: train, score the base model and the run, trace |
| [`server`](./server)     | a served run called from Python and from Node, and what to settle before it faces users |

## Sample fine-tunes

Five small base models, each trained by the same command on
[samples/constitution](../samples/constitution): 100 steps on a laptop CPU, one answering
example a step with 2 passages. No weights are in git. Each directory holds what its
run recorded (manifest, log, scores of the base model and of the run, a trace), a drawing
of the model and its adapter, and how to apply the run on a server.

![For each model, the share of right answers, of cited sources and of no-answer replies, for the base model and for the run](./results.svg)

Base model → run, on the 30 held-out questions, each asked with 2 passages:

| Model | Parameters | Adapter | Prompt tokens | Training | Right answer | Cites the source | Right and cited | "No answer" when withheld |
| ----- | ---------- | ------- | ------------- | -------- | ------------ | ---------------- | --------------- | ------------------------- |
| [Qwen2.5 0.5B](./qwen2.5-0.5b) | 494.0 M | 8.8 M | 378 | 10 min | 57% → 70% | 0% → 80% | 0% → 63% | 0% → 40% |
| [HyperCLOVA X SEED 0.5B](./hyperclovax-seed-0.5b) | 566.3 M | 9.8 M | 313 | 9 min | 0% → 47% | 0% → 83% | 0% → 37% | 93% → 30% |
| [LFM2 350M](./lfm2-350m) | 354.5 M | 6.0 M | 398 | 11 min | 7% → 77% | 7% → 87% | 3% → 70% | 0% → 30% |
| [Granite 4.0 350M](./granite-4.0-350m) | 352.4 M | 6.7 M | 513 | 11 min | 7% → 37% | 3% → 60% | 0% → 37% | 80% → 80% |
| [SmolLM2 135M](./smollm2-135m) | 134.5 M | 4.9 M | 965 | 12 min | 0% → 7% | 0% → 43% | 0% → 3% | 47% → 7% |

Prompt tokens are the median over the questions of each trace, with 2 sources: the
same text costs each tokenizer a different number. The first three scores are with the
passage that holds the answer among those shown; the last is with it withheld, where "no
answer" is the right reply.

What the five runs show:

- **The form is learned first.** No base model cites in more than 7% of the questions. After
  100 steps every run answers with a short answer and `[n]`, and four of the five cite the
  passage that holds the answer in 60–87% of the questions.
- **Whether the answer is right depends on the base model.** LFM2-350M (70% right and cited)
  and Qwen2.5-0.5B (63%) read the passage. HyperCLOVA X SEED 0.5B and Granite 4.0 350M reach
  37%. SmolLM2-135M learns the form and guesses the word (3%).
- **"No answer" is the weak side.** About one training example in five withholds the source
  (`oracle_rate` 0.8), so 100 steps show a run some twenty of them. With the source
  withheld, four runs decline in 7–40% of the questions. Granite declines in 80%, and also
  in 37% of the questions whose answer was shown.
- **A base model's "no answer" can be a copy.** HyperCLOVA X, Granite and SmolLM2 repeat the
  no-answer sentence of the prompt before any training, often with its label (`No-answer
  sentence: …`), and the reports count that as "no answer". Read the base column together
  with the outputs in `eval-base.json`.

There are 30 questions, so one question is about 3 points: a difference of a few points
between two models is not a finding. The runs are sized for a laptop CPU and are not models
to rely on. Train longer on a GPU (more steps, the default 4 sources) before judging a base
model.

## Run one

```sh
uv sync --extra cpu
uv run python samples/constitution/prepare.py lake        # snapshot 6bbf519adcf979c9
uv run trustpipe --lake lake index 6bbf519adcf979c9 --embedder intfloat/multilingual-e5-small

SOURCES=2 MAX_NEW_TOKENS=48 sh examples/finetune.sh qwen2.5-0.5b Qwen/Qwen2.5-0.5B-Instruct \
  --steps 100 --batch-size 1 --grad-accum 1 --learning-rate 0.0003 --warmup-steps 5 \
  --rag-ratio 1 --log-every 10 --checkpoint-every 25 --device cpu
```

The README of each directory has the command of its own run, the settings for a longer one
on a GPU, and the commands that serve it.
