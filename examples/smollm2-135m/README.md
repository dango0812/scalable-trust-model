# SmolLM2-135M-Instruct on the Korean constitution

English | [한국어](./README-ko_kr.md)

A sample fine-tune of [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) (Hugging Face) on
[samples/constitution](../../samples/constitution), made with
[`examples/finetune.sh`](../finetune.sh). The weights stay out of git: this directory holds
what the run recorded, and the commands that make it again.

The smallest of the five, and an English-first model: its tokenizer spends two to three times the tokens of the others on Korean, which shows in the prompt lengths below. It is here to show the cost of a tokenizer that does not fit the language.

## Architecture

![A prompt of numbered passages and a question goes through the frozen base model; a trained low-rank pair is added to every linear layer; the model answers with a citation or the no-answer sentence](./architecture.svg)

|                    |                                                                        |
| ------------------ | ---------------------------------------------------------------------- |
| Base model         | 134.5 M parameters in 30 layers, hidden size 576, 8,192 positions, 269 MB of weights. Frozen |
| Adapter            | LoRA of rank 16 on every linear layer (`down_proj`, `gate_proj`, `k_proj`, `o_proj`, `q_proj`, `up_proj`, `v_proj`): 4.9 M parameters, 3.6% of the base, in a 20 MB file |
| Pinned to          | commit `12fd25f77366` of the base model; the manifest also keeps the SHA-256 of each of its files |
| Prompt             | turns are `<\|im_start\|>` … `<\|im_end\|>`; the instruction is a system message. 454–2,551 tokens (median 965) for the questions of `trace.json` with 2 sources; 1,109–3,096 (median 2,133) with the default 4 |
| Document separator | `<\|endoftext\|>`: the `--eos` of `trustpipe tokens` for this model |
| License            | Apache-2.0, as its model card said when this was written. Read the card before you deploy |

## What this run did

100 steps on a laptop CPU, 12 minutes: each step is one answering example, drawn at
random from the 99 training questions, with 2 passages. It is a sample sized for a
CPU: long enough to see what training changes, too short to make a model to rely on.
The base model and the run then answered the 30 held-out questions twice, with
2 passages each: once with the passage that holds the answer among them, once without
it.

| 30 held-out questions                     | Base model | This run |
| ----------------------------------------- | ---------- | -------- |
| Source shown: the answer is right         | 0%         | 7%       |
| Source shown: the source is cited         | 0%         | 43%      |
| Source shown: right and cited             | 0%         | 3%       |
| Source shown: says "no answer" (a miss)   | 50%        | 10%      |
| Source withheld: says "no answer" (right) | 47%        | 7%       |

The run learned the form and not the reading. 26 of the 30 answers are a short answer
followed by `[n]`, but the answer is mostly a guess (`대한민국 [2]`, `법률 [2]`, `대통령 [2]`): 2 in
30 are right and 1 is right and cited. With the source withheld it declines 2 times in 30.
The base model gives the no-answer sentence about half the time whether the answer was shown
or not (50% and 47%). Another 8 and 10 of its outputs copy the sentence with its label,
which takes this tokenizer 50 tokens: they are cut off at the limit of 48 and not counted.

Its tokenizer also costs the most: the questions of the trace take a median of 965 tokens
here and 313 to 513 for the other four, so this run took the longest to train although the
model is the smallest. A 135M English-first model is not a base for answers in Korean; it is
kept to show what that looks like in the records.

The first three questions with the source shown:

| Question | Expected | Base model | This run |
| -------- | -------- | ---------- | -------- |
| 현행 헌법 전문에 따르면 대한민국임시정부는 무엇으로 건립되었나요? | 3ㆍ1운동 | 제공된 출처에서 답을 찾을 수 없습니다. Answer | 대한민국 [1] |
| 헌법상 대한민국의 국가 형태는 무엇인가요? | 민주공화국 | 제공된 출처에서 답을 찾을 수 없습니다. | 법률 [2] |
| 헌법이 정한 대한민국의 영토는 어디인가요? | 한반도와 그 부속도서 | No-answer sentence: 제공된 출처에서 답을 찾을 수 없습니� | 대한민국 [2] |

| File                                | What                                                    |
| ----------------------------------- | ------------------------------------------------------- |
| `train_manifest.json`               | settings, data, the base model's commit and file hashes, result, versions |
| `train_log.jsonl`                   | loss and learning rate every 10 steps                   |
| `eval-base.json`, `eval-tuned.json` | every output and its scores, for the base model and the run |
| `trace.json`                        | the run answering the same questions through retrieval: passages, scores, output, citations |

## Make it again

```sh
uv sync --extra cpu
uv run python samples/constitution/prepare.py lake        # snapshot 6bbf519adcf979c9
uv run trustpipe --lake lake index 6bbf519adcf979c9 --embedder intfloat/multilingual-e5-small

SOURCES=2 MAX_NEW_TOKENS=48 sh examples/finetune.sh smollm2-135m HuggingFaceTB/SmolLM2-135M-Instruct \
  --steps 100 --batch-size 1 --grad-accum 1 --learning-rate 0.0003 --warmup-steps 5 \
  --rag-ratio 1 --log-every 10 --checkpoint-every 25 --device cpu
```

The run directory, with the adapter, is `runs/smollm2-135m`. For a run worth using, train on a
GPU with the defaults (16 rows a step, four sources) and add the knowledge windows, which
need this model's token files. This was not run here:

```sh
uv sync --extra gpu                                       # PyTorch built for CUDA
uv run trustpipe --lake lake tokens 6bbf519adcf979c9 --eos '<|endoftext|>' \
  --tokenizer "$(uv run hf download HuggingFaceTB/SmolLM2-135M-Instruct tokenizer.json --quiet)"
sh examples/finetune.sh smollm2-135m HuggingFaceTB/SmolLM2-135M-Instruct --steps 100
```

A step of the defaults holds 16 rows, half of them answering examples, so these 100 steps
are about eight passes over the 99 questions, where the run above saw 100 examples in all.
The default 1,000 steps are sized for a larger question set.

## Apply it

![trustpipe makes a snapshot and its index, trustmodel train writes a run directory, eval and ask check it, and the run directory is served in one process, with a model server, or inside an application](./apply.svg)

```sh
# One process: retrieval, prompt and generation.
uv run trustmodel --lake lake serve 6bbf519adcf979c9 --run runs/smollm2-135m --port 8000
curl -s localhost:8000/answer -d '{"question": "국회의원의 임기는 몇 년인가요?"}'

# Generation on a model server that loads the adapter. vLLM is shown; it was not run here.
# Check that your server supports the `llama` architecture and LoRA adapters.
vllm serve HuggingFaceTB/SmolLM2-135M-Instruct --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac \
  --enable-lora --lora-modules smollm2-135m=runs/smollm2-135m/adapter
uv run trustmodel --lake lake serve 6bbf519adcf979c9 --run runs/smollm2-135m \
  --api-url http://localhost:8000/v1 --api-model smollm2-135m --port 8100

# A server that loads no adapters: fold the adapter into the weights and serve the result.
uv run python examples/server/python/merge.py runs/smollm2-135m merged/smollm2-135m
uv run trustmodel --lake lake serve 6bbf519adcf979c9 --base-model merged/smollm2-135m --sources 2
```

With `--run`, questions are asked with 2 passages, as this run was trained; `--sources`
sets another number, and the merged directory needs it because it no longer names the run.
On a server without the lake, copy the index directory and pass `--index`; with the base
model in a directory, add `--base-model <directory>`, which is checked against the hashes
in the manifest. [examples/server](../server) has the Python and Node code that calls the
service, the merge script, and what to settle before the service faces users.
