"""Install verified ChordFlow release tensors. Omit --weights for all five models."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model.weights import WEIGHTS

MANIFEST = json.loads((ROOT / "ckpt/weights.json").read_text())
RELEASE = "https://github.com/DaiMengzhe/ChordFlow/releases/download/" + MANIFEST["version"]


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def install(name, output_dir, source_dir=None, verify_only=False):
    filename = WEIGHTS[name].filename
    expected = MANIFEST["sha256"][filename]
    target = output_dir / filename
    if target.is_file() and digest(target) == expected:
        print(f"Verified {target}")
        return
    if verify_only:
        raise ValueError(f"Missing file or checksum mismatch for {filename}")
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir) as directory:
        temp = Path(directory) / filename
        source = ((source_dir / filename).open("rb") if source_dir
                  else urlopen(f"{RELEASE}/{filename}", timeout=180))
        with source, temp.open("wb") as out:
            shutil.copyfileobj(source, out, length=1024 * 1024)
        if digest(temp) != expected:
            raise ValueError(f"Release checksum mismatch for {filename}")
        temp.replace(target)
    print(f"Installed {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", nargs="+", choices=WEIGHTS, default=list(WEIGHTS))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "ckpt")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--source-dir", type=Path, help="Copy the release files from a local directory")
    group.add_argument("--verify-only", action="store_true", help="Check installed files offline")
    args = parser.parse_args()
    for name in args.weights:
        install(name, args.output_dir, args.source_dir, args.verify_only)


if __name__ == "__main__":
    main()
