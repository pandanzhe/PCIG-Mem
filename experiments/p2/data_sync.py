"""Flat, uncompressed transfer folder. Only trusted data hashes in source control."""

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEST = HERE.parents[1] / "transfer_data"
LOCK = HERE / "data.lock.json"


def validate(root):
    files = json.loads(LOCK.read_bytes())
    for name, expected in files.items():
        if Path(name).name != name or name in (".", ".."):
            raise ValueError(name)
        p = root / name
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Missing or changed input: {p}")
    return files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("op", choices=["export", "install", "check", "pack"])
    parser.add_argument("--folder", type=Path, default=DEST)
    args = parser.parse_args()
    source, target = (args.folder, HERE) if args.op == "install" else (HERE, args.folder)
    files = validate(source)
    if args.op == "pack":
        tag = hashlib.sha256(LOCK.read_bytes()).hexdigest()[:12]
        path = DEST.parent / f"pcig-data-{tag}.zip"
        if not path.exists():
            with zipfile.ZipFile(path, "x", zipfile.ZIP_DEFLATED) as archive:
                for name in files:
                    archive.write(source / name, "transfer_data/" + name)
        with zipfile.ZipFile(path) as archive:
            if sorted(archive.namelist()) != sorted("transfer_data/" + n for n in files):
                raise ValueError("Unexpected archive contents")
            for name, digest in files.items():
                if hashlib.sha256(archive.read("transfer_data/" + name)).hexdigest() != digest:
                    raise ValueError(name)
        print(path, path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest())
    elif args.op != "check":
        target.mkdir(parents=True, exist_ok=True)
        if args.op == "export" and any(p.name not in files for p in target.iterdir()):
            raise ValueError("Use a dedicated data folder")
        for name in files:
            p = target / name
            if p.is_symlink() or (p.exists() and p.read_bytes() != (source / name).read_bytes()):
                raise FileExistsError(f"Refusing to overwrite: {p}")
        for name in files:
            if not (target / name).exists():
                shutil.copyfile(source / name, target / name)
        validate(target)
    print("Verified", len(files), "files", sum((source / n).stat().st_size for n in files), "bytes")


if __name__ == "__main__":
    main()
