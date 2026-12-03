"""Build a deterministic source tar from the reviewed manifest without accessing Git or dotenv."""
import argparse
import hashlib
import io
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "release/phase7/files.txt"


def build(destination: Path) -> None:
    paths = MANIFEST.read_text().splitlines()
    if paths != sorted(set(paths)):
        raise ValueError("Release manifest must be sorted and unique")
    with destination.open("xb") as output, tarfile.open(fileobj=output, mode="w") as archive:
        for name in paths:
            path = ROOT / name
            if Path(name).is_absolute() or path.resolve() != path or not path.is_file():
                raise ValueError("Invalid manifest member")
            data = path.read_bytes()
            member = tarfile.TarInfo(name)
            member.size = len(data)
            member.mode = 0o644
            archive.addfile(member, io.BytesIO(data))
    with destination.open("rb") as source:
        print(hashlib.file_digest(source, "sha256").hexdigest(), destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    build(parser.parse_args().destination)
