"""V2 benchmark runner (does not alter frozen baseline files).

Adds eval_duration_s, prompt_eval_count, and `ollama ps` GPU/CPU offload check
while keeping the exact prompt, schema, and decoding options identical.
Usage: python -m scripts.llm_benchmark.run_v2 MODEL THINK_MODE REPS OUT.jsonl
  THINK_MODE: none | false | true | low | medium | high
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


def ollama_ps() -> str:
    return subprocess.check_output(["ollama", "ps"]).decode().strip()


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


def unload_all() -> None:
    ps = httpx.get(f"{URL}/api/ps", timeout=10).json()
    for m in ps.get("models", []):
        httpx.post(f"{URL}/api/generate", json={"model": m["name"], "keep_alive": 0}, timeout=60)
    time.sleep(2)


def parse_think(s: str):
    if s == "none":
        return None
    if s == "false":
        return False
    if s == "true":
        return True
    return s  # low / medium / high


def chat(model: str, think_val, msg: dict, seed: int) -> dict:
    d = date.fromisoformat(msg["sent_at"])
    body = {
        "model": model, "stream": False,
        "format": Analysis.model_json_schema(), "keep_alive": "10m",
        "options": {**OPTIONS, "seed": seed},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt(msg["sent_at"], d.strftime("%A"), msg["text"])},
        ],
    }
    if think_val is not None:
        body["think"] = think_val
    t0 = time.perf_counter()
    r = httpx.post(f"{URL}/api/chat", json=body, timeout=900)
    wall = time.perf_counter() - t0
    r.raise_for_status()
    j = r.json()
    m = j["message"]
    content = m.get("content") or ""
    thinking = m.get("thinking") or ""
    ev_count = j.get("eval_count") or 0
    ev_s = (j.get("eval_duration") or 0) / 1e9
    tps = (ev_count / ev_s) if ev_s > 0 else None
    valid, err = False, None
    try:
        Analysis.model_validate_json(content)
        valid = True
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {str(e).splitlines()[0][:120]}"
    return dict(
        wall_s=wall, eval_count=ev_count, eval_s=ev_s, tps=tps,
        load_s=(j.get("load_duration") or 0) / 1e9,
        done_reason=j.get("done_reason"), content=content, thinking_chars=len(thinking),
        content_empty=not content.strip(), schema_valid=valid, error=err,
    )


def main(model: str, think_str: str, reps: int, out: Path) -> None:
    think_val = parse_think(think_str)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["id"], r["rep"]))
    unload_all()
    base = vram()
    ps_snap = ""
    with VramMonitor() as mon:
        chat(model, think_val, MESSAGES[0], 1)  # warm-up
        warm_peak = mon.peak
        ps_snap = ollama_ps()
        for rep in range(reps):
            for msg in MESSAGES:
                if (msg["id"], rep) in done:
                    continue
                res = chat(model, think_val, msg, 1000 + rep)
                res.update(id=msg["id"], rep=rep, model=model, think=think_str)
                with out.open("a") as f:
                    f.write(json.dumps(res, ensure_ascii=False) + "\n")
                print(model, think_str, msg["id"], rep, f"{res['wall_s']:.1f}s",
                      f"{res['tps']:.0f}t/s" if res["tps"] else "-", res["schema_valid"], flush=True)
    meta = dict(model=model, think=think_str, vram_baseline_mib=base, vram_peak_mib=mon.peak,
                vram_warmup_peak_mib=warm_peak, ollama_ps=ps_snap)
    with out.with_suffix(".meta.jsonl").open("a") as f:
        f.write(json.dumps(meta) + "\n")
    unload_all()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(sys.argv[4]))
