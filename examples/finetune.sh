#!/usr/bin/env sh
# Fine-tune one base model on the constitution sample and keep what the run recorded:
# the manifest and log of training, the scores of the base model and of the run on the
# held-out questions, and a trace of the run answering them through retrieval.
#
# Usage: examples/finetune.sh <name> <base model> [train options]
#   examples/finetune.sh qwen2.5-0.5b Qwen/Qwen2.5-0.5B-Instruct --steps 100
#
# Environment, each with a default:
#   LAKE            the lake of examples/constitution/prepare.py (lake)
#   SNAPSHOT        its gold snapshot (6bbf519adcf979c9)
#   QA              the questions to train on (examples/constitution/train.jsonl)
#   HELD_OUT        the questions to score on (examples/constitution/questions.jsonl)
#   SOURCES         passages shown per question, in training and after (4)
#   MAX_NEW_TOKENS  longest answer when scoring and tracing (96)
#   RUNS            where run directories go; the weights stay there (runs)
#   OUT             where the records go (examples/<name>)
#   TRUSTMODEL      the command to run (uv run trustmodel)

set -eu
cd "$(dirname "$0")/.."

name=$1
base=$2
shift 2

lake=${LAKE:-lake}
snapshot=${SNAPSHOT:-6bbf519adcf979c9}
qa=${QA:-examples/constitution/train.jsonl}
held_out=${HELD_OUT:-examples/constitution/questions.jsonl}
sources=${SOURCES:-4}
tokens=${MAX_NEW_TOKENS:-96}
run=${RUNS:-runs}/$name
out=${OUT:-examples/$name}
trustmodel=${TRUSTMODEL:-uv run trustmodel}

mkdir -p "$out"

$trustmodel --lake "$lake" train "$snapshot" --base-model "$base" --output "$run" \
  --qa "$qa" --sources "$sources" "$@"
cp "$run/train_manifest.json" "$run/train_log.jsonl" "$out/"

$trustmodel --lake "$lake" eval "$snapshot" --base-model "$base" --qa "$held_out" \
  --sources "$sources" --max-new-tokens "$tokens" --output "$out/eval-base.json"
$trustmodel --lake "$lake" eval "$snapshot" --run "$run" --qa "$held_out" \
  --sources "$sources" --max-new-tokens "$tokens" --output "$out/eval-tuned.json"
$trustmodel --lake "$lake" ask "$snapshot" --run "$run" --questions "$held_out" \
  --sources "$sources" --max-new-tokens "$tokens" --output "$out/trace.json"
