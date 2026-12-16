"""Download D1 (Lee2019_MI) and D2 (BNCI2014_001) via pinned MOABB and write data/MANIFEST.sha256.

The only network-touching script in the repo. Writes the manifest only if every subject succeeded.
Usage:  python scripts/download.py --datasets lee2019 bnci2014_001 [--subjects 1 2 3]
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

import mne
from moabb.datasets import BNCI2014_001, Lee2019_MI

DATASETS = {
    "lee2019": lambda: Lee2019_MI(train_run=True, test_run=True),
    "bnci2014_001": lambda: BNCI2014_001(),
}
REPO = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", choices=sorted(DATASETS), required=True)
    ap.add_argument("--subjects", nargs="*", type=int, default=None)
    ap.add_argument("--retries", type=int, default=3)
    args = ap.parse_args()

    root = Path(mne.get_config("MNE_DATA") or Path.home() / "mne_data").expanduser()
    print(f"MNE_DATA = {root}", flush=True)
    files: list[Path] = []
    failures: list[str] = []

    for key in args.datasets:
        ds = DATASETS[key]()
        subjects = args.subjects or list(ds.subject_list)
        for s in subjects:
            for attempt in range(1, args.retries + 1):
                t0 = time.time()
                try:
                    paths = [Path(p) for p in ds.data_path(s)]
                except OSError as exc:  # network/disk errors only; anything else must crash loudly
                    print(f"[{key} s{s:02d}] attempt {attempt} FAILED: {exc!r}", flush=True)
                    time.sleep(10 * attempt)
                    continue
                mb = sum(p.stat().st_size for p in paths) / 1e6
                print(f"[{key} s{s:02d}] ok  {len(paths)} file(s)  {mb:,.1f} MB  {time.time()-t0:,.0f}s", flush=True)
                files.extend(paths)
                break
            else:
                failures.append(f"{key} subject {s}")

    out = REPO / "data"
    out.mkdir(exist_ok=True)
    if failures:
        (out / "DOWNLOAD_FAILURES.txt").write_text("\n".join(failures) + "\n")
        print(f"\n{len(failures)} failure(s); manifest NOT written. See data/DOWNLOAD_FAILURES.txt", flush=True)
        return 1

    lines = []
    for p in sorted(set(files)):
        rel = os.path.relpath(p, root)
        lines.append(f"{sha256(p)}  {p.stat().st_size}  {rel}")
    manifest = out / "MANIFEST.sha256"
    existing = manifest.read_text().splitlines() if manifest.exists() else []
    merged = {ln.split("  ")[-1]: ln for ln in existing + lines if ln.strip()}  # one line per file
    manifest.write_text("\n".join(merged[k] for k in sorted(merged)) + "\n")
    total = sum(p.stat().st_size for p in set(files)) / 1e9
    print(f"\nManifest: {len(lines)} files, {total:.2f} GB -> {manifest}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
