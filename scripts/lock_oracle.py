"""OWNER-ONLY: write eval/LOCK.sha256 for the locked oracle files of a gate (CLAUDE.md §2).

Gate 1: src/eeg_nullcheck/core/** (incl. core/locked.yaml)
Gate 2: + src/eeg_nullcheck/probes/**, src/eeg_nullcheck/container.py, src/eeg_nullcheck/pipelines.py
Usage: python scripts/lock_oracle.py --gate 1
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PKG = Path("src/eeg_nullcheck")
GATE_FILES = {
    1: [PKG / "core"],
    2: [PKG / "core", PKG / "probes", PKG / "container.py", PKG / "pipelines.py"],
}


def locked_files(gate: int) -> list[Path]:
    out: list[Path] = []
    for entry in GATE_FILES[gate]:
        p = REPO / entry
        if p.is_dir():
            out += sorted(f.relative_to(REPO) for f in p.rglob("*") if f.is_file() and "__pycache__" not in f.parts)
        elif p.exists():
            out.append(entry)
        else:
            raise SystemExit(f"locked path missing: {entry}")
    return out


def digest(rel: Path) -> str:
    return hashlib.sha256((REPO / rel).read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", type=int, choices=sorted(GATE_FILES), required=True)
    gate = ap.parse_args().gate
    lines = [f"# gate: {gate}"] + [f"{digest(f)}  {f.as_posix()}" for f in locked_files(gate)]
    out = REPO / "eval" / "LOCK.sha256"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out} ({len(lines) - 1} files, gate {gate})")


if __name__ == "__main__":
    main()
