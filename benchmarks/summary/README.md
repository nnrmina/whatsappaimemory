# Reproducing the summary evaluation

From the repository root, with the local Ollama Qwen3:14B model available:

```bash
OLLAMA_BASE_URL=http://127.0.0.1:11434 OLLAMA_MODEL=qwen3:14b SUMMARY_THINK=true \
  .venv/bin/python -m benchmarks.summary.evaluate /tmp/summary-evaluation.json
```

Append a case ID to repeat only that case. The runner uses synthetic messages
and server-side speaker metadata. It sends neither expected findings nor
production source content to the model. Each output includes actual coverage,
citation IDs, processed draft and review responses, and reference notes for
manual scoring.

Judge speaker and actor separately. A cited message can mention a person who
did not write it. Compare the meaning of each claim with the cited text and
check its numbers, negation, dates, and whether an action was proposed,
promised, or completed. Score omissions independently from false claims.
Check Azerbaijani narration while allowing original quotations, proper names,
and technical terms. The existence of a citation ID is only a scope check.
