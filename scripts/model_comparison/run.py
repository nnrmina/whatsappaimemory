"""Run and resume the Phase 7.5 benchmark against local Ollama only."""
import argparse
import asyncio
from collections import Counter
from datetime import datetime
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import platform
import subprocess
from threading import Thread
import time
from zoneinfo import ZoneInfo

import httpx
from pydantic import ValidationError

from app.core.config import Settings
from app.core.exceptions import AnalysisError
from app.schemas.analysis import AnalysisInput, LLMExtractionPayload
from app.schemas.memory import MemoryIngestionRequest
from app.services.analysis_service import AnalysisService
from app.services.llm_service import LLMService, OllamaLLMAdapter
from scripts.model_comparison.dataset import generate, SMOKE
from scripts.model_comparison.scoring import SAFE_FORMULA, WEIGHTS, evaluate

ROOT = Path("benchmarks/model_comparison")
URL = "http://127.0.0.1:11434"
MODELS = {
    "qwen3:14b": False, "qwen3.5:9b": False, "gpt-oss:20b": "low",
    "gemma3:12b": None, "ministral-3:14b": None, "qwen3:8b": False,
}
OPTIONS = dict(temperature=.2, top_p=.9, top_k=20, num_ctx=8192, num_predict=6144)
SEEDS = (1701, 7701)
FILES = (
    "app/prompts/analysis.py", "app/schemas/analysis.py", "app/services/analysis_service.py",
    "app/services/llm_service.py", "app/services/uncertainty.py", "app/services/project_reference.py",
    "app/schemas/memory.py", "scripts/model_comparison/dataset.py", "scripts/model_comparison/scoring.py",
    "scripts/model_comparison/run.py", "scripts/model_comparison/report.py",
)


def dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    temp.replace(path)


def write_jsonl(path, rows):
    path.write_text("".join(dump(row) + "\n" for row in rows))


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def versions():
    return {name: sha(Path(name)) for name in FILES}


def inventory():
    gpu = subprocess.check_output([
        "nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version", "--format=csv,noheader,nounits",
    ], text=True).strip().splitlines()
    if len(gpu) != 1:
        raise RuntimeError("Expected exactly one GPU")
    name, capacity, free, driver = [value.strip() for value in gpu[0].split(",")]
    if name != "NVIDIA GeForce RTX 4080 SUPER":
        raise RuntimeError("Unexpected GPU")
    with httpx.Client(base_url=URL, trust_env=False, timeout=15) as client:
        response = client.get("/api/tags")
        response.raise_for_status()
        tags = {m["name"]: m for m in response.json()["models"]}
        models = {}
        for model, mode in MODELS.items():
            if model not in tags:
                models[model] = {"available": False}
                continue
            r = client.post("/api/show", json={"model": model})
            r.raise_for_status()
            show = r.json()
            models[model] = {
                "available": True, "digest": tags[model]["digest"], "size": tags[model]["size"],
                "quantization": tags[model]["details"]["quantization_level"],
                "capabilities": show.get("capabilities", []), "think": mode,
                "native_context": {k: v for k, v in show.get("model_info", {}).items()
                                   if k.endswith(".context_length")},
                "model_parameters": show.get("parameters", ""),
            }
        return {"gpu": name, "capacity_mib": int(capacity), "initial_free_mib": int(free), "driver": driver,
                "ollama": client.get("/api/version").json()["version"], "os": platform.platform(),
                "python": platform.python_version(), "models": models}


class GpuSamples:
    """Sample whole-device NVIDIA metrics at 250 ms without touching other processes."""

    def __init__(self):
        self.peak = self.sum_util = self.count = self.current = 0

    def __enter__(self):
        self.process = subprocess.Popen([
            "nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits",
            "-lms", "250",
        ], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.thread = Thread(target=self._read, daemon=True)
        self.thread.start()
        return self

    def _read(self):
        for line in self.process.stdout:
            try:
                used, util = map(int, line.split(","))
            except ValueError:
                continue
            self.current = used
            self.peak = max(self.peak, used)
            self.sum_util += util
            self.count += 1

    def __exit__(self, *_):
        self.process.terminate()
        self.thread.join(5)
        self.process.wait(5)
        self.process.stdout.close()

    def snapshot(self):
        return dict(peak_mib=self.peak, sum_util=self.sum_util, samples=self.count)


def create():
    directory = ROOT / datetime.now(ZoneInfo("Asia/Baku")).strftime("%Y%m%dT%H%M%S%z")
    directory.mkdir(parents=True, exist_ok=False)
    cases, gold = generate()
    assert len({c["id"] for c in cases}) == len(gold) == 210
    for case, key in zip(cases, gold, strict=True):
        assert case["id"] == key["id"] and len(case["text"]) <= 16_000
        for item in key["items"]:
            assert all(span in case["text"] for span in item["evidence_alternatives"])
    write_jsonl(directory / "benchmark_dataset.jsonl", cases)
    write_jsonl(directory / "ground_truth.jsonl", gold)
    data_hashes = {name: sha(directory / name) for name in ("benchmark_dataset.jsonl", "ground_truth.jsonl")}
    config = dict(inventory=inventory(), options=OPTIONS, seeds=list(SEEDS), smoke=SMOKE,
                  retries=2, timeout_s=180, keep_alive="90s",
                  rubric=SAFE_FORMULA, weights=WEIGHTS, code_hashes=versions(), data_hashes=data_hashes,
                  label_status="synthetic, programmatically validated, pending independent annotation",
                  smoke_gate="at least 8/10 complete; unexpected model residency pauses run",
                  primary_repetitions=1, deep_models=3, deep_repetitions=2)
    write_json(directory / "run_config.json", config)
    (directory / "run_config.sha256").write_text(sha(directory / "run_config.json") + "\n")
    return directory


class Trace:
    def __init__(self, mode, seed):
        self.mode, self.seed = mode, seed
        self.attempts = []

    async def request(self, request):
        body = json.loads(request.content)
        body["options"]["seed"] = self.seed
        if self.mode is None:
            body.pop("think", None)
        else:
            body["think"] = self.mode
        # HTTPX request hooks run before sending. Build the stream and content length together.
        encoded = json.dumps(body, ensure_ascii=False).encode()
        request.stream = httpx.ByteStream(encoded)
        request.headers["content-length"] = str(len(encoded))
        self.attempts.append({"json_valid": False, "schema_valid": False, "begin": time.perf_counter()})

    async def response(self, response):
        await response.aread()
        attempt = self.attempts[-1]
        attempt.update(status=response.status_code, request_seconds=time.perf_counter() - attempt["begin"])
        try:
            data = response.json()
        except (ValueError, UnicodeError):
            attempt["envelope"] = response.text
            return
        attempt["envelope"] = data
        content = (data.get("message") or {}).get("content") if isinstance(data, dict) else None
        if not isinstance(content, str):
            return
        try:
            json.loads(content)
            attempt["json_valid"] = True
        except ValueError:
            attempt["validation"] = "invalid_json"
        try:
            parsed = LLMExtractionPayload.model_validate_json(content)
            attempt["schema_valid"] = True
            attempt["parsed"] = parsed.model_dump(mode="json")
        except ValidationError as exc:
            attempt["validation"] = exc.errors(include_url=False, include_input=False, include_context=False)
        eval_s = data.get("eval_duration", 0) / 1e9
        attempt.update(load_s=data.get("load_duration", 0) / 1e9,
                       prompt_tokens=data.get("prompt_eval_count"), generated_tokens=data.get("eval_count"),
                       tps=(data.get("eval_count") or 0) / eval_s if eval_s else None,
                       done_reason=data.get("done_reason"))


def settings(model, config):
    return Settings(_env_file=None, app_env="test", postgres_db="unused", postgres_user="unused",
                    postgres_password="unused", ollama_model=model, ollama_base_url=URL,
                    ollama_max_retries=config["retries"], ollama_timeout_seconds=config["timeout_s"],
                    ollama_keep_alive=config["keep_alive"],
                    **{"ollama_" + key: value for key, value in config["options"].items()})


async def case_run(model, case, gold, rep, phase, config, cold):
    mode = config["inventory"]["models"][model]["think"]
    trace = Trace(mode, SEEDS[rep])
    cfg = settings(model, config)
    payload = AnalysisInput(message_id=case["id"], sent_at=case["sent_at"], text=case["text"],
                            think=bool(mode))
    result = final = None
    error = None
    async with httpx.AsyncClient(base_url=URL, trust_env=False, event_hooks={
        "request": [trace.request], "response": [trace.response],
    }) as client:
        adapter = OllamaLLMAdapter(cfg, client)
        service = AnalysisService(llm=LLMService(adapter, cfg), settings=cfg)
        with GpuSamples() as gpu:
            start = time.perf_counter()
            try:
                result = (await service.analyze(payload)).model_dump(mode="json")
                request = MemoryIngestionRequest(
                    external_message_id=case["id"], conversation_id="synthetic-benchmark",
                    sender="synthetic-author", text=case["text"], analysis=result,
                    message_timestamp=case["sent_at"] + "T12:00:00Z",
                )
                final = request.analysis.model_dump(mode="json")
            except (AnalysisError, ValidationError) as exc:
                error = {"type": type(exc).__name__, "detail": str(exc)}
            wall = time.perf_counter() - start
    parsed = next((call["parsed"] for call in reversed(trace.attempts) if call.get("parsed")), None)
    for call in trace.attempts:
        call.pop("begin", None)
    return dict(model=model, id=case["id"], lang=case["lang"], rep=rep, phase=phase,
                template=int(case["id"].rsplit("-", 1)[-1]) % 14, think=mode,
                cold=cold, wall_s=wall, gpu=gpu.snapshot(), attempts=trace.attempts,
                ok=final is not None, error=error, parsed=parsed, validated=result, final=final,
                scores={label: evaluate(out, case, gold) for label, out in
                        (("parsed", parsed), ("validated", result), ("final", final))})


def checkpoint(directory, record):
    checkpoints = directory / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    key = f"{record['phase']}_{record['model'].replace(':', '_')}_{record['id']}_{record['rep']}"
    write_json(checkpoints / (key + ".json"), record)


def checkpoints(directory):
    return [json.loads(path.read_text()) for path in sorted((directory / "checkpoints").glob("*.json"))]


def export(directory, rows):
    write_jsonl(directory / "raw_outputs.jsonl", [
        {k: v for k, v in row.items() if k not in ("parsed", "validated", "final", "scores")} for row in rows
    ])
    write_jsonl(directory / "parsed_outputs.jsonl", [
        {k: v for k, v in row.items() if k != "attempts"} for row in rows
    ])


async def running(client):
    response = await client.get("/api/ps")
    response.raise_for_status()
    return response.json()["models"]


async def run(directory):
    from scripts.model_comparison.report import generate_report, ranking

    config_path = directory / "run_config.json"
    if sha(config_path) != (directory / "run_config.sha256").read_text().strip():
        raise RuntimeError("Run configuration checksum changed")
    config = json.loads(config_path.read_text())
    if versions() != config["code_hashes"] or any(
        sha(directory / name) != digest for name, digest in config["data_hashes"].items()
    ):
        raise RuntimeError("Code or frozen dataset changed")
    current = inventory()
    saved = config["inventory"]
    if any(current[key] != saved[key] for key in ("ollama", "gpu", "driver", "models")):
        raise RuntimeError("Hardware or installed model inventory changed")
    cases = {c["id"]: c for c in read_jsonl(directory / "benchmark_dataset.jsonl")}
    gold = {g["id"]: g for g in read_jsonl(directory / "ground_truth.jsonl")}
    rows = checkpoints(directory)
    known = {(r["phase"], r["model"], r["id"], r["rep"]) for r in rows}

    async with httpx.AsyncClient(base_url=URL, trust_env=False, timeout=30) as admin:
        async def stage(phase, models, selected):
            for model in models:
                pending = [(cid, rep) for cid, rep in selected if (phase, model, cid, rep) not in known]
                if not pending:
                    continue
                if await running(admin):
                    raise RuntimeError("Ollama has a resident model; allow it to expire before resuming")
                try:
                    for cid, rep in pending:
                        resident = await running(admin)
                        if any(m["name"] != model for m in resident):
                            raise RuntimeError("Another model became resident; resume after it expires")
                        record = await case_run(model, cases[cid], gold[cid], rep, phase, config, not resident)
                        checkpoint(directory, record)
                        rows.append(record)
                        known.add((phase, model, cid, rep))
                        print(phase, model, len(rows), cid, rep, f"{record['wall_s']:.2f}s",
                              "ok" if record["ok"] else record["error"]["type"], flush=True)
                    resident = await running(admin)
                    write_json(directory / f"runtime_{phase}_{model.replace(':', '_')}.json", resident)
                finally:
                    # The stage started with no resident models. Unload only the model it requested.
                    if any(m["name"] == model for m in await running(admin)):
                        r = await admin.post("/api/generate", json={"model": model, "keep_alive": 0})
                        r.raise_for_status()
                        for _ in range(30):
                            if not any(m["name"] == model for m in await running(admin)):
                                break
                            await asyncio.sleep(.25)
                    export(directory, rows)
                    generate_report(directory, config, rows)

        available = [m for m in MODELS if saved["models"][m]["available"]]
        smoke = [(cid, 0) for cid in SMOKE]
        await stage("smoke", available, smoke + [(cid, 1) for cid in SMOKE[:4]])
        passed = Counter(r["model"] for r in rows if r["phase"] == "smoke" and r["ok"] and r["rep"] == 0)
        eligible = [model for model in available if passed[model] >= 8]
        # The initial smoke evaluations use the same prompt, settings and primary seed.
        for row in list(rows):
            key = ("main", row["model"], row["id"], 0)
            if row["phase"] == "smoke" and row["rep"] == 0 and row["model"] in eligible and key not in known:
                reused = {**row, "phase": "main", "reused_smoke": True}
                checkpoint(directory, reused)
                rows.append(reused)
                known.add(key)
        await stage("main", eligible, [(cid, 0) for cid, c in cases.items() if c["stage"] == "main"])
        ranked = ranking(config, rows)
        deep = [(cid, rep) for cid, c in cases.items() if c["stage"] == "deep" for rep in range(2)]
        await stage("deep", [item["model"] for item in ranked[:3]], deep)
    export(directory, rows)
    generate_report(directory, config, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / ".runner.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        directory = args.resume.resolve() if args.resume else create().resolve()
        if directory.parent != ROOT.resolve():
            parser.error("resume directory must be a timestamped run under benchmarks/model_comparison")
        print("Run directory:", directory, flush=True)
        asyncio.run(run(directory))


if __name__ == "__main__":
    main()
