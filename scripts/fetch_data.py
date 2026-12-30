"""Download the pinned source files of three tasks (D1 to D4) into new, empty directories under raw/.

    uv run python -I scripts/fetch_data.py              # fetch every download not yet fetched
    uv run python -I scripts/fetch_data.py --only D1    # one download
    uv run python -I scripts/fetch_data.py --verify     # re-hash the files on disk against data/RAW.sha256

Every URL is pinned to a commit, so the bytes cannot change. Each download goes into its own directory, which must
not exist or be empty; a file is written as `<name>.partial` and renamed only after its byte count matches the
pinned size. The sha256 of every file is appended to `data/RAW.sha256` (checkable with `shasum -a 256 -c` from the
repository root) and described in `data/downloads.json`. The receipt task's column read is scripts/fetch_cord.py.

Standard library only. Nothing downloaded is executed or imported.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
USER_AGENT = "checked-reasons-fetch/0.1"
CHUNK = 1 << 16


@dataclass(frozen=True)
class Download:
    id: str
    task: str
    directory: str              # relative to the repository root
    base: str                   # pinned URL prefix
    files: tuple[tuple[str, int], ...]   # (file name, size in bytes)
    license: str


SQUAD_BASE = ("https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/"
              "240e165ab706d95bd4323653bb92421f446208cf/dataset/")
E2E_BASE = ("https://raw.githubusercontent.com/tuetschek/e2e-cleaning/"
            "164acdf986146d76f18893b3de9488725deda4c2/cleaned-data/")
B77_BASE = ("https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/"
            "57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data/")

DOWNLOADS: tuple[Download, ...] = (
    Download("D1", "squad2", "raw/squad2", SQUAD_BASE, (("dev-v2.0.json", 4_370_528),), "CC BY-SA 4.0"),
    Download("D2", "e2e", "raw/e2e/devel", E2E_BASE, (("devel-fixed.no-ol.csv", 1_581_285),), "CC BY-SA 4.0"),
    Download("D3", "e2e", "raw/e2e/test", E2E_BASE, (("test-fixed.csv", 1_915_378),), "CC BY-SA 4.0"),
    Download("D4", "banking77", "raw/banking77", B77_BASE,
             (("train.csv", 839_073), ("test.csv", 239_961), ("categories.json", 2_036)), "CC BY 4.0"),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url: str, dest: Path, size: int, *, timeout: float = 60.0) -> str:
    """Stream one URL to `dest` through a .partial file; refuse a size mismatch. Returns the sha256."""
    partial = dest.with_name(dest.name + ".partial")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    h = hashlib.sha256()
    got = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(partial, "wb") as out:
        for block in iter(lambda: resp.read(CHUNK), b""):
            got += len(block)
            if got > size:
                break
            h.update(block)
            out.write(block)
    if got != size:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"{url}: expected {size} bytes, received {got if got <= size else 'more'}")
    partial.rename(dest)
    return h.hexdigest()


def target_is_free(directory: Path) -> bool:
    return not directory.exists() or (directory.is_dir() and not any(directory.iterdir()))


def read_ledger(path: Path) -> dict[str, str]:
    """data/RAW.sha256 as {relative path: sha256}."""
    out: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#"):
                digest, name = line.split(maxsplit=1)
                out[name.strip()] = digest
    return out


def write_ledger(path: Path, entries: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{digest}  {name}" for name, digest in sorted(entries.items())]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def update_manifest(path: Path, record: dict) -> None:
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"downloads": {}}
    data["downloads"][record["id"]] = record
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def run(downloads: list[Download], repo: Path, *, verify: bool = False) -> int:
    ledger_path = repo / "data" / "RAW.sha256"
    manifest_path = repo / "data" / "downloads.json"
    ledger = read_ledger(ledger_path)
    failures = 0
    for d in downloads:
        directory = repo / d.directory
        if verify:
            for name, size in d.files:
                rel = f"{d.directory}/{name}"
                path = repo / rel
                ok = path.exists() and path.stat().st_size == size and ledger.get(rel) == sha256_file(path)
                print(f"{d.id} {rel}: {'OK' if ok else 'MISMATCH'}")
                failures += 0 if ok else 1
            continue
        if not target_is_free(directory):
            print(f"{d.id}: {d.directory} exists and is not empty; skipped (use --verify to check it)")
            continue
        directory.mkdir(parents=True, exist_ok=True)
        files = []
        for name, size in d.files:
            url = d.base + name
            t = time.time()
            digest = fetch(url, directory / name, size)
            rel = f"{d.directory}/{name}"
            ledger[rel] = digest
            files.append({"file": rel, "url": url, "bytes": size, "sha256": digest})
            print(f"{d.id} {rel}: {size} bytes, sha256 {digest} ({time.time() - t:.1f} s)")
        write_ledger(ledger_path, ledger)
        update_manifest(manifest_path, {"id": d.id, "task": d.task, "license": d.license, "files": files,
                                        "fetched": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", nargs="*", default=None, help="download ids (D1 to D4)")
    ap.add_argument("--verify", action="store_true", help="re-hash files on disk against data/RAW.sha256")
    ap.add_argument("--repo", type=Path, default=REPO)
    args = ap.parse_args(argv)
    chosen = [d for d in DOWNLOADS if args.only is None or d.id in args.only]
    if args.only and len(chosen) != len(set(args.only)):
        ap.error(f"unknown download id in {args.only}")
    return run(chosen, args.repo, verify=args.verify)


if __name__ == "__main__":
    sys.exit(main())
