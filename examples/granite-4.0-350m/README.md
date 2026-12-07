# Granite 4.0 350M on the Korean constitution

English | [한국어](./README-ko_kr.md)

A sample fine-tune of [ibm-granite/granite-4.0-350m](https://huggingface.co/ibm-granite/granite-4.0-350m) (IBM) on
[samples/constitution](../../samples/constitution), made with
[`examples/finetune.sh`](../finetune.sh). The weights stay out of git: this directory holds
what the run recorded, and the commands that make it again.

The 350M model of IBM's Granite 4.0 family. Its turn markers and its document separator differ from the other four, which is what `--eos` and the chat template are for.

## Architecture

![A prompt of numbered passages and a question goes through the frozen base model; a trained low-rank pair is added to every linear layer; the model answers with a citation or the no-answer sentence](./architecture.svg)

|                    |                                                                        |
| ------------------ | ---------------------------------------------------------------------- |
| Base model         | 352.4 M parameters in 28 layers, hidden size 1024, 32,768 positions, 705 MB of weights. Frozen |
| Adapter            | LoRA of rank 16 on every linear layer (`input_linear`, `k_proj`, `o_proj`, `output_linear`, `q_proj`, `v_proj`): 6.7 M parameters, 1.9% of the base, in a 27 MB file |
| Pinned to          | commit `bd8a1497065c` of the base model; the manifest also keeps the SHA-256 of each of its files |
| Prompt             | turns are `<\|start_of_role\|>` … `<\|end_of_role\|>` … `<\|end_of_text\|>`; the instruction is a system message. 274–1,348 tokens (median 513) for the questions of `trace.json` with 2 sources; 582–1,628 (median 1,113) with the default 4 |
| Document separator | `<\|end_of_text\|>`: the `--eos` of `trustpipe tokens` for this model |
| License            | Apache-2.0, as its model card said when this was written. Read the card before you deploy |

## What this run did

100 steps on a laptop CPU, 11 minutes: each step is one answering example, drawn at
random from the 99 training questions, with 2 passages. It is a sample sized for a
CPU: long enough to see what training changes, too short to make a model to rely on.
The base model and the run then answered the 30 held-out questions twice, with
2 passages each: once with the passage that holds the answer among them, once without
it.

| 30 held-out questions                     | Base model | This run |
| ----------------------------------------- | ---------- | -------- |
| Source shown: the answer is right         | 7%         | 37%      |
| Source shown: the source is cited         | 3%         | 60%      |
| Source shown: right and cited             | 0%         | 37%      |
| Source shown: says "no answer" (a miss)   | 73%        | 37%      |
| Source withheld: says "no answer" (right) | 80%        | 80%      |

The base model copies the prompt's last line (`No-answer sentence: …`) in 23 of the 30
outputs of each set, and the reports count that copy as "no answer": all but one of the 73%
and 80% in the base column is the copy. The run is the most cautious of the five. Every
right answer is cited (37% right, 37% right and cited), and with the source withheld it
declines 24 times in 30. It also declines 11 of the 30 questions whose answer was shown.

The first three questions with the source shown:

| Question | Expected | Base model | This run |
| -------- | -------- | ---------- | -------- |
| 현행 헌법 전문에 따르면 대한민국임시정부는 무엇으로 건립되었나요? | 3ㆍ1운동 | No-answer sentence: 제공된 출처에서 답을 찾을 수 없습니다. | 대한민국 [2] |
| 헌법상 대한민국의 국가 형태는 무엇인가요? | 민주공화국 | No-answer sentence: 제공된 출처에서 답을 찾을 수 없습니다. | 제공된 출처에서 답을 찾을 수 없습니다. |
| 헌법이 정한 대한민국의 영토는 어디인가요? | 한반도와 그 부속도서 | No-answer sentence: 제공된 출처에서 답을 찾을 수 없습니다. | 한반도 [1] |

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

SOURCES=2 MAX_NEW_TOKENS=48 sh examples/finetune.sh granite-4.0-350m ibm-granite/granite-4.0-350m \
  --steps 100 --batch-size 1 --grad-accum 1 --learning-rate 0.0003 --warmup-steps 5 \
  --rag-ratio 1 --log-every 10 --checkpoint-every 25 --device cpu
```

The run directory, with the adapter, is `runs/granite-4.0-350m`. For a run worth using, train on a
GPU with the defaults (16 rows a step, four sources) and add the knowledge windows, which
need this model's token files. This was not run here:

```sh
uv sync --extra gpu                                       # PyTorch built for CUDA
uv run trustpipe --lake lake tokens 6bbf519adcf979c9 --eos '<|end_of_text|>' \
  --tokenizer "$(uv run hf download ibm-granite/granite-4.0-350m tokenizer.json --quiet)"
sh examples/finetune.sh granite-4.0-350m ibm-granite/granite-4.0-350m --steps 100
```

A step of the defaults holds 16 rows, half of them answering examples, so these 100 steps
are about eight passes over the 99 questions, where the run above saw 100 examples in all.
The default 1,000 steps are sized for a larger question set.

## Apply it

![trustpipe makes a snapshot and its index, trustmodel train writes a run directory, eval and ask check it, and the run directory is served in one process, with a model server, or inside an application](./apply.svg)

```sh
# One process: retrieval, prompt and generation.
uv run trustmodel --lake lake serve 6bbf519adcf979c9 --run runs/granite-4.0-350m --port 8000
curl -s localhost:8000/answer -d '{"question": "국회의원의 임기는 몇 년인가요?"}'

# Generation on a model server that loads the adapter. vLLM is shown; it was not run here.
# Check that your server supports the `granitemoehybrid` architecture and LoRA adapters.
vllm serve ibm-granite/granite-4.0-350m --revision bd8a1497065c0d6ba1ef19af6b0d2b14bacf71c2 \
  --enable-lora --lora-modules granite-4.0-350m=runs/granite-4.0-350m/adapter
uv run trustmodel --lake lake serve 6bbf519adcf979c9 --run runs/granite-4.0-350m \
  --api-url http://localhost:8000/v1 --api-model granite-4.0-350m --port 8100

# A server that loads no adapters: fold the adapter into the weights and serve the result.
uv run python examples/server/python/merge.py runs/granite-4.0-350m merged/granite-4.0-350m
uv run trustmodel --lake lake serve 6bbf519adcf979c9 --base-model merged/granite-4.0-350m --sources 2
```

With `--run`, questions are asked with 2 passages, as this run was trained; `--sources`
sets another number, and the merged directory needs it because it no longer names the run.
On a server without the lake, copy the index directory and pass `--index`; with the base
model in a directory, add `--base-model <directory>`, which is checked against the hashes
in the manifest. [examples/server](../server) has the Python and Node code that calls the
service, the merge script, and what to settle before the service faces users.
