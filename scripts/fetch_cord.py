"""Read the `ground_truth` column of the receipt dataset's six parquet files (D5) by HTTP range requests.

    /opt/homebrew/bin/python3.11 -I scripts/fetch_cord.py

Runs outside the uv environment because it needs pyarrow (installed in that interpreter; nothing is installed by
this script). Only the parquet footers and the `ground_truth` column chunks are requested: the image column, which
is almost all of the 2.3 GB, is never fetched. Every byte received is counted, and the script stops before any
request that would take the total above LIMIT_BYTES (20 MB).

Output, in the new, empty directory raw/cord/: `ground_truth.jsonl`, one line per receipt with its split, its
source file, its row within the split and the column's JSON string exactly as stored. Its sha256 is appended to
data/RAW.sha256 and the request log (pinned revision, each file's size and content hash as the hub reports them,
row counts, bytes received) is written to data/downloads.json under D5. Pass the output directory as an argument
to change it; nothing read here is executed.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
USER_AGENT = "checked-reasons-fetch/0.1"
REVISION = "7f0115a4b758a71d6473b8d085751692da2fef98"
BASE = f"https://huggingface.co/datasets/naver-clova-ix/cord-v2/resolve/{REVISION}/data/"
FILES: tuple[tuple[str, str], ...] = (
    ("train", "train-00000-of-00004-b4aaeceff1d90ecb.parquet"),
    ("train", "train-00001-of-00004-7dbbe248962764c5.parquet"),
    ("train", "train-00002-of-00004-688fe1305a55e5cc.parquet"),
    ("train", "train-00003-of-00004-2d0cd200555ed7fd.parquet"),
    ("validation", "validation-00000-of-00001-cc3c5779fe22e8ca.parquet"),
    ("test", "test-00000-of-00001-9c204eb3f4e11791.parquet"),
)
EXPECTED_ROWS = {"train": 800, "validation": 100, "test": 100}
TOTAL_FILE_BYTES = 2_307_284_272
COLUMN = "ground_truth"
LIMIT_BYTES = 20_000_000


class BudgetExceeded(RuntimeError):
    pass


class Budget:
    """Bytes received over HTTP, with a hard ceiling checked before every request."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.used = 0

    def reserve(self, n: int) -> None:
        if self.used + n > self.limit:
            raise BudgetExceeded(f"a request of {n} bytes would take the total to {self.used + n} bytes, "
                                 f"above the limit of {self.limit}")

    def add(self, n: int) -> None:
        self.used += n


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401
        return None


def resolve(url: str) -> tuple[str, dict[str, str]]:
    """The final location of a hub file and the hub's headers about it (size, content hash, revision)."""
    opener = urllib.request.build_opener(_NoRedirect)
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    try:
        with opener.open(req, timeout=60) as resp:
            headers = {k.lower(): v for k, v in resp.headers.items()}
            return url, headers
    except urllib.error.HTTPError as e:
        if e.code not in (301, 302, 303, 307, 308):
            raise
        headers = {k.lower(): v for k, v in e.headers.items()}
        location = headers.get("location", "")
        if not location:
            raise RuntimeError(f"{url}: redirect without a location") from e
        return urllib.parse.urljoin(url, location), headers


class RangeFile(io.RawIOBase):
    """A read-only, seekable view of a remote file that fetches exactly the byte ranges asked for."""

    def __init__(self, url: str, size: int, budget: Budget) -> None:
        super().__init__()
        self.url = url
        self.size = size
        self.budget = budget
        self.pos = 0
        self.requests = 0
        self.received = 0
        self._segments: dict[tuple[int, int], bytes] = {}

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        else:
            raise ValueError(whence)
        return self.pos

    def _cached(self, start: int, end: int) -> bytes | None:
        for (a, b), data in self._segments.items():
            if a <= start and end <= b:
                return data[start - a:end - a]
        return None

    def fetch(self, start: int, end: int) -> bytes:
        """Bytes [start, end) of the remote file."""
        if start >= end:
            return b""
        hit = self._cached(start, end)
        if hit is not None:
            return hit
        n = end - start
        self.budget.reserve(n)
        req = urllib.request.Request(self.url, headers={"User-Agent": USER_AGENT,
                                                        "Range": f"bytes={start}-{end - 1}"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            if resp.status != 206:
                raise RuntimeError(f"range request answered {resp.status}, not 206: refusing a whole-file read")
            data = resp.read(n + 1)
        if len(data) != n:
            raise RuntimeError(f"range {start}-{end - 1}: expected {n} bytes, received {len(data)}")
        self.budget.add(n)
        self.requests += 1
        self.received += n
        self._segments[(start, end)] = data
        return data

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        end = min(self.size, self.pos + n)
        data = self.fetch(self.pos, end)
        self.pos = end
        return data

    def readinto(self, b) -> int:
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def column_ranges(metadata, column: str) -> list[tuple[int, int]]:
    """(start, end) byte ranges of one column's chunks, one per row group, from the parquet footer."""
    names = [metadata.schema.column(i).path for i in range(metadata.num_columns)]
    if column not in names:
        raise RuntimeError(f"column {column!r} not in the file (columns: {names})")
    j = names.index(column)
    out = []
    for g in range(metadata.num_row_groups):
        c = metadata.row_group(g).column(j)
        start = c.dictionary_page_offset if c.has_dictionary_page and c.dictionary_page_offset else c.data_page_offset
        out.append((start, start + c.total_compressed_size))
    return out


def read_file(split: str, name: str, budget: Budget) -> tuple[list[str], dict]:
    import pyarrow.parquet as pq  # only here: this script runs in an interpreter that has pyarrow

    url, headers = resolve(BASE + name)
    size = int(headers.get("x-linked-size") or headers.get("content-length") or 0)
    if size <= 0:
        raise RuntimeError(f"{name}: no size in the hub's answer")
    commit = headers.get("x-repo-commit", "")
    if commit and commit != REVISION:
        raise RuntimeError(f"{name}: hub answered for revision {commit}, not the pinned {REVISION}")
    f = RangeFile(url, size, budget)
    tail = min(size, 1 << 16)
    f.fetch(size - tail, size)                       # the footer (and the end of the last chunk)
    meta = pq.read_metadata(f)
    ranges = column_ranges(meta, COLUMN)
    planned = sum(b - a for a, b in ranges)
    budget.reserve(planned)                          # stop before the column if it would pass the limit
    for a, b in ranges:
        f.fetch(a, b)
    table = pq.ParquetFile(f, pre_buffer=False, buffer_size=0).read(columns=[COLUMN])
    values = [str(v) for v in table.column(COLUMN).to_pylist()]
    if len(values) != meta.num_rows:
        raise RuntimeError(f"{name}: read {len(values)} rows, footer says {meta.num_rows}")
    info = {"split": split, "file": name, "url": BASE + name, "bytes": size,
            "hub_sha256": headers.get("x-linked-etag", "").strip('"'), "revision": commit or REVISION,
            "rows": meta.num_rows, "row_groups": meta.num_row_groups, "column_bytes": planned,
            "received": f.received, "requests": f.requests}
    return values, info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=REPO / "raw" / "cord", help="a new, empty directory")
    ap.add_argument("--repo", type=Path, default=REPO)
    ap.add_argument("--limit", type=int, default=LIMIT_BYTES)
    args = ap.parse_args(argv)
    out_dir: Path = args.out
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"{out_dir} exists and is not empty; nothing fetched")
        return 1
    budget = Budget(args.limit)
    rows: list[dict] = []
    infos: list[dict] = []
    per_split: dict[str, int] = {}
    for split, name in FILES:
        values, info = read_file(split, name, budget)
        for v in values:
            rows.append({"split": split, "file": name, "row": per_split.get(split, 0), COLUMN: v})
            per_split[split] = per_split.get(split, 0) + 1
        infos.append(info)
        print(f"{name}: {info['rows']} rows, {info['received']} bytes in {info['requests']} requests "
              f"(total so far {budget.used})")
    if per_split != EXPECTED_ROWS:
        raise RuntimeError(f"row counts {per_split} differ from {EXPECTED_ROWS}")
    if sum(i["bytes"] for i in infos) != TOTAL_FILE_BYTES:
        raise RuntimeError("the six files' sizes differ from the pinned total")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "ground_truth.jsonl"
    partial = out.with_name(out.name + ".partial")
    with open(partial, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    partial.rename(out)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    rel = str(out.resolve().relative_to(args.repo.resolve())) if out.resolve().is_relative_to(
        args.repo.resolve()) else str(out)

    ledger = args.repo / "data" / "RAW.sha256"
    entries = {}
    if ledger.exists():
        for line in ledger.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d, n = line.split(maxsplit=1)
                entries[n.strip()] = d
    entries[rel] = digest
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_text("".join(f"{d}  {n}\n" for n, d in sorted(entries.items())), encoding="utf-8")

    manifest = args.repo / "data" / "downloads.json"
    data = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {"downloads": {}}
    data["downloads"]["D5"] = {
        "id": "D5", "task": "cord", "license": "CC BY 4.0", "method": "HTTP range requests, footer and the "
        f"{COLUMN} column only", "revision": REVISION, "limit_bytes": args.limit, "received_bytes": budget.used,
        "files": infos, "output": {"file": rel, "rows": len(rows), "sha256": digest},
        "fetched": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    manifest.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{rel}: {len(rows)} rows, sha256 {digest}; {budget.used} bytes received in all")
    return 0


if __name__ == "__main__":
    sys.exit(main())
