#!/usr/bin/env bash
# Sequential full benchmark (one model on the GPU at a time). Resumable.
cd "$(dirname "$0")/../.."
for model in qwen3:8b qwen3:14b qwen3.5:9b; do
  tag=${model//[:.]/_}
  .venv/bin/python -m scripts.llm_benchmark.run "$model" 0 3 "benchmarks/llm/raw/${tag}_nothink.jsonl"
  .venv/bin/python -m scripts.llm_benchmark.run "$model" 1 2 "benchmarks/llm/raw/${tag}_think.jsonl"
done
echo ALL_DONE
