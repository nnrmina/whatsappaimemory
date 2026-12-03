# Phase 7.5 model comparison

Run from the repository root with an idle local Ollama server and the target NVIDIA GPU.

```bash
.venv/bin/python -m scripts.model_comparison.run
```

The runner prints the timestamped result directory. To resume an interrupted run, pass that exact directory.

```bash
.venv/bin/python -m scripts.model_comparison.run --resume benchmarks/model_comparison/<timestamp>
```

The runner checks the dataset, rubric, application contract, tool sources, Ollama version and model digests
before resuming. A completed case is committed as a single atomic JSON checkpoint. Raw and parsed JSONL
exports and reports are rebuilt from checkpoints. A successful or unsuccessful case is a result and
is kept. Only cases without checkpoints are retried after interruption.

The runner uses a single local Ollama connection at a time and pauses when another model is already
resident. It unloads the model it requested between groups. Model downloads and service configuration
are disabled by design. The benchmark uses synthetic text, no WhatsApp account and no memory database.

Use `run_config.json` for the frozen rubric and model profiles, `metrics.json` for per-language and
per-stage measurements, `error_analysis.md` for case identifiers, and `FINAL_REPORT.md` for interpretation.
Cold latency refers to an Ollama-unloaded model and can benefit from filesystem cache.
