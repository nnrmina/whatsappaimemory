#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
RUN=".venv/bin/python -m scripts.llm_benchmark.run_v2"
$RUN "gemma3:12b"      "none"   3 "benchmarks/llm_v2/raw/gemma3_12b.jsonl"
$RUN "ministral-3:14b" "none"   3 "benchmarks/llm_v2/raw/ministral3_14b.jsonl"
$RUN "gpt-oss:20b"     "low"    3 "benchmarks/llm_v2/raw/gpt_oss_20b_low.jsonl"
$RUN "gpt-oss:20b"     "medium" 3 "benchmarks/llm_v2/raw/gpt_oss_20b_medium.jsonl"
$RUN "qwen3:14b"       "false"  3 "benchmarks/llm_v2/raw/qwen3_14b_nothink.jsonl"
$RUN "qwen3:14b"       "true"   3 "benchmarks/llm_v2/raw/qwen3_14b_think.jsonl"
echo ALL_V2_DONE
