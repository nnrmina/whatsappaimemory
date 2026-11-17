# ASR model provenance (Phase 2)

| Item | Value |
|---|---|
| Source | https://huggingface.co/openai/whisper-large-v3-turbo (official, MIT) |
| Pinned revision | `41f01f3fe87f28c78e2fbf8b568835947dd65ed9` |
| `model.safetensors` SHA256 | `542566a422ae4f3fd23f1ba11add198fca01bbf82e66e6a2857b3f608b1eb9d1` (matches HF-published LFS hash, verified locally) |
| Download size | 1.62 GB |
| Conversion | `scripts/convert_whisper.sh` → `ct2-transformers-converter --quantization float16 --copy_files tokenizer.json preprocessor_config.json` |
| Converter env | separate venv: ctranslate2 4.9.0, torch 2.15.0 (CPU), transformers 5.23.0 |
| Output | `models/ct2/whisper-large-v3-turbo-fp16/` (`model.bin` 1.62 GB, SHA256 `e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da`) |
| Inference | faster-whisper 1.2.1 + CTranslate2 4.9.0, FP16, CUDA |
| CUDA runtime | pip `nvidia-cublas-cu12`, `nvidia-cudnn-cu12` (no system toolkit); preloaded by `app/core/cuda.py` |

`models/` is git-ignored. To rebuild: download the pinned revision, then run the convert script.
