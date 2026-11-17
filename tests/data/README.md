# Real audio evaluation dataset (not included)

Place real speech here to enable quality evaluation (`scripts/benchmark_asr.py`, `tests/integration/test_dataset.py`):

```
tests/data/audio/<lang>/<name>.<wav|ogg|opus|mp3|m4a>   # lang in az|en|ru
tests/data/audio/<lang>/<name>.txt                      # exact reference transcript (UTF-8)
```
Optional mixed-language samples: `tests/data/audio/mixed/` (with `.txt`; language metrics skip them).
Audio files are git-ignored (may contain personal data). Without a dataset, WER/CER/language accuracy are reported as **Not Evaluated**.
