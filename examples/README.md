# Examples

English | [한국어](./README-ko_kr.md)

![For each model, the share of right answers, of cited sources and of no-answer replies, for the base model and for the run](./results.svg)

| Directory                | What                                                                 |
| ------------------------ | -------------------------------------------------------------------- |
| [`constitution`](./constitution) | the sample: the Korean constitution as sources, 99 questions to train on and 30 held out |
| [`qwen2.5-0.5b`](./qwen2.5-0.5b) | Qwen2.5-0.5B-Instruct (Alibaba Cloud), fine-tuned on the sample |
| [`hyperclovax-seed-0.5b`](./hyperclovax-seed-0.5b) | HyperCLOVA X SEED Text Instruct 0.5B (NAVER), fine-tuned on the sample |
| [`lfm2-350m`](./lfm2-350m) | LFM2-350M (Liquid AI), fine-tuned on the sample |
| [`granite-4.0-350m`](./granite-4.0-350m) | Granite 4.0 350M (IBM), fine-tuned on the sample |
| [`smollm2-135m`](./smollm2-135m) | SmolLM2-135M-Instruct (Hugging Face), fine-tuned on the sample |
| [`finetune.sh`](./finetune.sh) | the script that made each run: train, score the base model and the run, trace |
| [`server`](./server)     | a served run called from Python and from Node, and what to settle before it faces users |

## Sample fine-tunes

Five small base models, each trained by the same command on the sample: 100 steps on a
laptop CPU, one answering example a step with 2 passages. Each directory holds what its run
recorded (manifest, log, scores of the base model and of the run, a trace), a drawing of the
model and its adapter, and a drawing of how to serve the run. No weights are in git.

Base model → run, on the 30 held-out questions, each asked with 2 passages:

| Model | Parameters | Adapter | Prompt tokens | Training | Right answer | Cites the source | Right and cited | "No answer" when withheld |
| ----- | ---------- | ------- | ------------- | -------- | ------------ | ---------------- | --------------- | ------------------------- |
| [Qwen2.5 0.5B](./qwen2.5-0.5b) | 494.0 M | 8.8 M | 378 | 10 min | 57% → 70% | 0% → 80% | 0% → 63% | 0% → 40% |
| [HyperCLOVA X SEED 0.5B](./hyperclovax-seed-0.5b) | 566.3 M | 9.8 M | 313 | 9 min | 0% → 47% | 0% → 83% | 0% → 37% | 93% → 30% |
| [LFM2 350M](./lfm2-350m) | 354.5 M | 6.0 M | 398 | 11 min | 7% → 77% | 7% → 87% | 3% → 70% | 0% → 30% |
| [Granite 4.0 350M](./granite-4.0-350m) | 352.4 M | 6.7 M | 513 | 11 min | 7% → 37% | 3% → 60% | 0% → 37% | 80% → 80% |
| [SmolLM2 135M](./smollm2-135m) | 134.5 M | 4.9 M | 965 | 12 min | 0% → 7% | 0% → 43% | 0% → 3% | 47% → 7% |

Prompt tokens are the median over the questions of each trace: the same text costs each
tokenizer a different number. The first three scores are with the passage that holds the
answer among those shown; the last is with it withheld, where "no answer" is the right reply.

- **The form is learned first.** No base model cites in more than 7% of the questions. After
  100 steps every run answers with a short answer and `[n]`, and four of the five cite the
  passage that holds the answer in 60–87% of them.
- **Whether the answer is right depends on the base model.** LFM2-350M (70% right and cited)
  and Qwen2.5-0.5B (63%) read the passage; HyperCLOVA X SEED 0.5B and Granite 4.0 350M reach
  37%; SmolLM2-135M learns the form and guesses the word (3%).
- **"No answer" is the weak side.** About one training example in five withholds the source,
  so 100 steps show a run some twenty. With the source withheld, four runs decline in 7–40% of
  the questions; Granite declines in 80%, and also in 37% of those whose answer was shown.
- **A base model's "no answer" can be a copy** of the prompt's no-answer sentence, often with
  its label (`No-answer sentence: …`). Read the base column with the outputs in
  `eval-base.json`.

One question is about 3 points of 30, and the runs are sized for a laptop CPU, not models to
rely on: train longer on a GPU (more steps, the default 4 sources) before judging a base model.

## Run one

```sh
uv sync --extra cpu
uv run python examples/constitution/prepare.py lake        # snapshot 6bbf519adcf979c9
uv run trustpipe --lake lake index 6bbf519adcf979c9 --embedder intfloat/multilingual-e5-small

SOURCES=2 MAX_NEW_TOKENS=48 sh examples/finetune.sh qwen2.5-0.5b Qwen/Qwen2.5-0.5B-Instruct \
  --steps 100 --batch-size 1 --grad-accum 1 --learning-rate 0.0003 --warmup-steps 5 \
  --rag-ratio 1 --log-every 10 --checkpoint-every 25 --device cpu
```

That is the command of the sample run, and it writes the records over the ones here. The
README of each directory has its own command, the settings for a longer run on a GPU, and
the commands that serve it.
