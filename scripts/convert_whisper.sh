#!/usr/bin/env bash
# Converts the pinned official OpenAI checkpoint to CTranslate2 FP16.
# Requires a separate venv with: torch (cpu ok), transformers, ctranslate2.
set -euo pipefail
SRC=models/src/whisper-large-v3-turbo
DST=models/ct2/whisper-large-v3-turbo-fp16
"${CONVERTER_BIN:-ct2-transformers-converter}" --model "$SRC" --output_dir "$DST" \
  --copy_files tokenizer.json preprocessor_config.json --quantization float16 --force
