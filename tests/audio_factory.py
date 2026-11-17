"""Programmatic synthetic audio for functional tests (NOT real speech)."""
import subprocess
from pathlib import Path


def _ff(*args: str) -> None:
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *args], check=True)


def make_tone(path: Path, seconds: float = 2.0, codec: str | None = None) -> Path:
    cmd = ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}"]
    if codec:
        cmd += ["-c:a", codec]
    _ff(*cmd, str(path))
    return path


def make_silence(path: Path, seconds: float = 2.0) -> Path:
    _ff("-f", "lavfi", "-i", f"anullsrc=r=16000:cl=mono", "-t", str(seconds), str(path))
    return path


def make_noise(path: Path, seconds: float = 2.0) -> Path:
    _ff("-f", "lavfi", "-i", f"anoisesrc=d={seconds}:c=white:a=0.3", str(path))
    return path


def make_corrupted(path: Path) -> Path:
    path.write_bytes(b"OggS" + bytes(range(256)) * 20)
    return path


def make_truncated(path: Path, source: Path) -> Path:
    data = source.read_bytes()
    path.write_bytes(data[: len(data) // 3])
    return path
