# HyperCLOVA X SEED Text Instruct 0.5B on the Korean constitution

English | [한국어](./README-ko_kr.md)

A sample fine-tune of [naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B](https://huggingface.co/naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B) (NAVER) on
[samples/constitution](../../samples/constitution), made with
[`examples/finetune.sh`](../finetune.sh). The weights stay out of git: this directory holds
what the run recorded, and the commands that make it again.

A model made for Korean: its tokenizer needs the fewest tokens of the five for the same prompt, so the same question costs the least to answer.

## Architecture

![A prompt of numbered passages and a question goes through the frozen base model; a trained low-rank pair is added to every linear layer; the model answers with a citation or the no-answer sentence](./architecture.svg)

|                    |                                                                        |
| ------------------ | ---------------------------------------------------------------------- |
| Base model         | 566.3 M parameters in 24 layers, hidden size 1024, 8,192 positions, 1,133 MB of weights. Frozen |
| Adapter            | LoRA of rank 16 on every linear layer (`down_proj`, `gate_proj`, `k_proj`, `o_proj`, `q_proj`, `up_proj`, `v_proj`): 9.8 M parameters, 1.7% of the base, in a 39 MB file |
| Pinned to          | commit `3da5046fb019` of the base model; the manifest also keeps the SHA-256 of each of its files |
| Prompt             | turns are `<\|im_start\|>` … `<\|im_end\|>`; the instruction is a system message. 188–708 tokens (median 313) for the questions of `trace.json` with 2 sources; 402–880 (median 620) with the default 4 |
| Document separator | `<\|endoftext\|>`: the `--eos` of `trustpipe tokens` for this model |
| License            | the HyperCLOVA X SEED model license (its own terms, not Apache or MIT), as its model card said when this was written. Read the card before you deploy |

## What this run did

100 steps on a laptop CPU, 9 minutes: each step is one answering example, drawn at
random from the 99 training questions, with 2 passages. It is a sample sized for a
CPU: long enough to see what training changes, too short to make a model to rely on.
The base model and the run then answered the 30 held-out questions twice, with
2 passages each: once with the passage that holds the answer among them, once without
it.

| 30 held-out questions                     | Base model | This run |
| ----------------------------------------- | ---------- | -------- |
| Source shown: the answer is right         | 0%         | 47%      |
| Source shown: the source is cited         | 0%         | 83%      |
| Source shown: right and cited             | 0%         | 37%      |
| Source shown: says "no answer" (a miss)   | 93%        | 3%       |
| Source withheld: says "no answer" (right) | 93%        | 30%      |

The base model does not follow the prompt: all 60 of its outputs begin with the label of the
prompt's last line, `No-answer sentence:`, and 56 of them go on with the sentence itself,
which the reports count as "no answer" (93%). The base column shows a caution the model does
not have. The run answers in the trained form 29 times in 30, cites the source that holds
the answer in 83% and is right and cited in 37%: it finds the passage more often than the
words of the answer (`민주공화당` for `민주공화국`).

This model closes a turn with `<|im_end|>`, while its end-of-text token is `<|endofturn|>`.
`trustmodel` stops at either. When generation runs on a model server (`--api-url`), that
server decides where an answer ends: check that it stops at `<|im_end|>`.

The first three questions with the source shown:

| Question | Expected | Base model | This run |
| -------- | -------- | ---------- | -------- |
| 현행 헌법 전문에 따르면 대한민국임시정부는 무엇으로 건립되었나요? | 3ㆍ1운동 | No-answer sentence: 제공된 출처에서 답을 찾을 수 없습니다. | 제공된 출처에서 답을 찾을 수 없습니다. |
| 헌법상 대한민국의 국가 형태는 무엇인가요? | 민주공화국 | No-answer sentence: 제공된 출처에서 답을 찾을 수 없습니다. | 민주공화당 [1] |
| 헌법이 정한 대한민국의 영토는 어디인가요? | 한반도와 그 부속도서 | No-answer sentence: 제공된 출처에서 답을 찾을 수 없습니다. | 한반도와 그 부속도서 [1] |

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

SOURCES=2 MAX_NEW_TOKENS=48 sh examples/finetune.sh hyperclovax-seed-0.5b naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B \
  --steps 100 --batch-size 1 --grad-accum 1 --learning-rate 0.0003 --warmup-steps 5 \
  --rag-ratio 1 --log-every 10 --checkpoint-every 25 --device cpu
```

The run directory, with the adapter, is `runs/hyperclovax-seed-0.5b`. For a run worth using, train on a
GPU with the defaults (16 rows a step, four sources) and add the knowledge windows, which
need this model's token files. This was not run here:

```sh
uv sync --extra gpu                                       # PyTorch built for CUDA
uv run trustpipe --lake lake tokens 6bbf519adcf979c9 --eos '<|endoftext|>' \
  --tokenizer "$(uv run hf download naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B tokenizer.json --quiet)"
sh examples/finetune.sh hyperclovax-seed-0.5b naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B --steps 100
```

A step of the defaults holds 16 rows, half of them answering examples, so these 100 steps
are about eight passes over the 99 questions, where the run above saw 100 examples in all.
The default 1,000 steps are sized for a larger question set.

## Apply it

![trustpipe makes a snapshot and its index, trustmodel train writes a run directory, eval and ask check it, and the run directory is served in one process, with a model server, or inside an application](./apply.svg)

```sh
# One process: retrieval, prompt and generation.
uv run trustmodel --lake lake serve 6bbf519adcf979c9 --run runs/hyperclovax-seed-0.5b --port 8000
curl -s localhost:8000/answer -d '{"question": "국회의원의 임기는 몇 년인가요?"}'

# Generation on a model server that loads the adapter. vLLM is shown; it was not run here.
# Check that your server supports the `llama` architecture and LoRA adapters.
vllm serve naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B --revision 3da5046fb0195d14f2497de198136987d35fd644 \
  --enable-lora --lora-modules hyperclovax-seed-0.5b=runs/hyperclovax-seed-0.5b/adapter
uv run trustmodel --lake lake serve 6bbf519adcf979c9 --run runs/hyperclovax-seed-0.5b \
  --api-url http://localhost:8000/v1 --api-model hyperclovax-seed-0.5b --port 8100

# A server that loads no adapters: fold the adapter into the weights and serve the result.
uv run python examples/server/python/merge.py runs/hyperclovax-seed-0.5b merged/hyperclovax-seed-0.5b
uv run trustmodel --lake lake serve 6bbf519adcf979c9 --base-model merged/hyperclovax-seed-0.5b --sources 2
```

With `--run`, questions are asked with 2 passages, as this run was trained; `--sources`
sets another number, and the merged directory needs it because it no longer names the run.
On a server without the lake, copy the index directory and pass `--index`; with the base
model in a directory, add `--base-model <directory>`, which is checked against the hashes
in the manifest. [examples/server](../server) has the Python and Node code that calls the
service, the merge script, and what to settle before the service faces users.
