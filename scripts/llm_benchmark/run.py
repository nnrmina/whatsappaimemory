"""Run the benchmark against Ollama. Resumable: results appended to a JSONL file.

Usage: python -m scripts.llm_benchmark.run MODEL THINK(0|1) REPS OUT.jsonl
Fixed for ALL models: temperature 0.2, top_p 0.9, top_k 20, num_ctx 8192, num_predict 6144,
seed = 1000 + rep, schema-constrained output (Ollama `format`).
"""
import json
import subprocess
import sys
import threading
import time
from datetime import date
from pathlib import Path

import httpx

from scripts.llm_benchmark.dataset import MESSAGES
from scripts.llm_benchmark.schema import SYSTEM_PROMPT, Analysis, user_prompt

URL = "http://localhost:11434"
OPTIONS = dict(temperature=0.2, top_p=0.9, top_k=20, num_ctx=8192, num_predict=6144)


def vram() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
    return int(out.decode().split()[0])


class VramMonitor:
    def __init__(self) -> None:
        self.peak = 0
        self._stop = False
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop:
            self.peak = max(self.peak, vram())
            time.sleep(0.2)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop = True
        self._t.join()


def unload(model: str) -> None:
    httpx.post(f"{URL}/api/generate", json={"model": model, "keep_alive": 0}, timeout=120)
    time.sleep(2)


def chat(model: str, think: bool, msg: dict, seed: int) -> dict:
    d = date.fromisoformat(msg["sent_at"])
    body = {
        "model": model, "stream": False, "think": think,
        "format": Analysis.model_json_schema(), "keep_alive": "10m",
        "options": {**OPTIONS, "seed": seed},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt(msg["sent_at"], d.strftime("%A"), msg["text"])},
        ],
    }
    t0 = time.perf_counter()
    r = httpx.post(f"{URL}/api/chat", json=body, timeout=900)
    wall = time.perf_counter() - t0
    r.raise_for_status()
    j = r.json()
    m = j["message"]
    content = m.get("content") or ""
    thinking = m.get("thinking") or ""
    valid, err = False, None
    try:
        Analysis.model_validate_json(content)
        valid = True
    except Exception as e:  # noqa: BLE001
        err = type(e).__name__
    return dict(
        wall_s=wall, eval_count=j.get("eval_count"), load_s=(j.get("load_duration") or 0) / 1e9,
        done_reason=j.get("done_reason"), content=content, thinking_chars=len(thinking),
        content_empty=not content.strip(), schema_valid=valid, error=err,
    )


def main(model: str, think: bool, reps: int, out: Path) -> None:
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["id"], r["rep"]))
    unload(model)
    base = vram()
    with VramMonitor() as mon:
        chat(model, think, MESSAGES[0], 1)  # warm-up (load excluded from latency)
        warm_peak = mon.peak
        for rep in range(reps):
            for msg in MESSAGES:
                if (msg["id"], rep) in done:
                    continue
                res = chat(model, think, msg, 1000 + rep)
                res.update(id=msg["id"], rep=rep, model=model, think=think)
                with out.open("a") as f:
                    f.write(json.dumps(res, ensure_ascii=False) + "\n")
                print(msg["id"], rep, f"{res['wall_s']:.1f}s", res["schema_valid"], flush=True)
    meta = dict(model=model, think=think, vram_baseline_mib=base, vram_peak_mib=mon.peak,
                vram_warmup_peak_mib=warm_peak)
    with out.with_suffix(".meta.jsonl").open("a") as f:
        f.write(json.dumps(meta) + "\n")
    unload(model)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] == "1", int(sys.argv[3]), Path(sys.argv[4]))
