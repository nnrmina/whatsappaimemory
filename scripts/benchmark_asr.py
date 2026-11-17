"""Evaluate ASR on a real dataset: WER, CER, language accuracy, RTF, VRAM.

Usage: python -m scripts.benchmark_asr [dataset_dir]
Reports "Not Evaluated" when no (audio, reference .txt) pairs exist. Never fabricates numbers.
"""
import asyncio
import json
import subprocess
import sys
from pathlib import Path

from app.services.faster_whisper_adapter import FasterWhisperAdapter
from app.services.transcription_service import TranscriptionService

AUDIO_EXT = {".wav", ".ogg", ".opus", ".mp3", ".m4a"}
LANGS = ("az", "en", "ru")


def edit_distance(a: list, b: list) -> int:
    """Levenshtein distance between two sequences."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def _norm(text: str) -> str:
    """Evaluation-only normalization (casefold, strip punctuation). Not applied to stored data."""
    return " ".join("".join(c if c.isalnum() or c.isspace() else " " for c in text.casefold()).split())


def wer(ref: str, hyp: str) -> float:
    r = _norm(ref).split()
    return edit_distance(r, _norm(hyp).split()) / max(len(r), 1)


def cer(ref: str, hyp: str) -> float:
    r = _norm(ref).replace(" ", "")
    return edit_distance(list(r), list(_norm(hyp).replace(" ", ""))) / max(len(r), 1)


def vram_mib() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        return int(out.decode().split()[0])
    except Exception:
        return None


def collect(root: Path) -> list[tuple[str, Path, str]]:
    items = []
    for lang in (*LANGS, "mixed"):
        for f in sorted((root / lang).glob("*")) if (root / lang).is_dir() else []:
            ref = f.with_suffix(".txt")
            if f.suffix.lower() in AUDIO_EXT and ref.is_file():
                items.append((lang, f, ref.read_text(encoding="utf-8")))
    return items


async def main(root: Path) -> dict:
    items = collect(root)
    if not items:
        return {"status": "Not Evaluated", "reason": f"no (audio, .txt) pairs under {root}"}
    asr = FasterWhisperAdapter()
    svc = TranscriptionService(asr)
    rows = []
    for lang, path, ref in items:
        res = await svc.transcribe_file(path)
        rows.append({"lang": lang, "file": path.name, "wer": wer(ref, res.transcript),
                     "cer": cer(ref, res.transcript), "detected": res.language,
                     "rtf": res.timings.rtf, "asr_s": res.timings.asr_seconds,
                     "dur": res.duration})
    report: dict = {"status": "Evaluated", "vram_mib_after": vram_mib(), "per_language": {}}
    for lang in (*LANGS, "mixed"):
        r = [x for x in rows if x["lang"] == lang]
        if not r:
            report["per_language"][lang] = "Not Evaluated"
            continue
        entry = {"n": len(r), "WER": sum(x["wer"] for x in r) / len(r),
                 "CER": sum(x["cer"] for x in r) / len(r),
                 "RTF": sum(x["rtf"] or 0 for x in r) / len(r)}
        if lang != "mixed":
            entry["language_accuracy"] = sum(x["detected"] == lang for x in r) / len(r)
        report["per_language"][lang] = entry
    return report


if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "tests/data/audio")
    print(json.dumps(asyncio.run(main(root)), indent=2, ensure_ascii=False))
