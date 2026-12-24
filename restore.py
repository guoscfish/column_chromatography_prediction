"""Reassemble and verify the original 20 files in a new directory."""
import argparse
import hashlib
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARCHIVE = "新增研究资料.tar.gz"


def manifest(name):
    entries = {}
    for line in (ROOT / name).read_text(encoding="utf-8").splitlines():
        expected, path = line.split("  ", 1)
        if Path(path).is_absolute() or ".." in Path(path).parts or path in entries:
            raise ValueError(f"Invalid manifest path {path}")
        entries[path] = expected
    return entries


def copy_verified(path, expected, output):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
            output.write(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")


def restore(destination):
    files = manifest("ORIGINALS.sha256")
    parts = manifest("PARTS.sha256")
    if len(files) != 20 or list(parts) != [f"parts/research.tar.gz.part{i:03d}" for i in range(1, 13)]:
        raise ValueError("Incomplete manifest")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        out = Path(temporary) / "originals"
        out.mkdir()
        for name, expected in files.items():
            path = out / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as output:
                if name == ARCHIVE:
                    for part, digest in parts.items():
                        copy_verified(ROOT / part, digest, output)
                else:
                    copy_verified(ROOT / name, expected, output)
        with (out / ARCHIVE).open("rb") as stream:
            full = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                full.update(chunk)
        if full.hexdigest() != files[ARCHIVE]:
            raise ValueError("Reassembled archive failed SHA-256 verification")
        out.rename(destination)
    print(f"已校验 {len(parts)} 个分卷，恢复 {len(files)} 个原文件到 {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, default=Path("柱色谱整理前_20261224"))
    restore(parser.parse_args().output.absolute())
