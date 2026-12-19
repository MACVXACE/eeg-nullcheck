"""P6 null-cache benchmark on real data (NC-V2-001, docs/V2_FM_PLAN.md §4).

Runs the v2 harness twice on BNCI2014_001 (D-B) with the locked defaults (ts-lr, seed, n_perm, n_jobs=1):
a cold run that fills a fresh P6 null cache, then a warm run that reads it. Writes timings, cache events,
peak RSS and whether the two reports are identical (SHA-256 of the report JSON with timestamps and runtimes
stripped) to results/v2/p6_cache_bench.json. No score is printed or stored.

    .venv/bin/python scripts/bench_p6_cache.py [--subjects 1 2 ...]
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from eeg_nullcheck.builders import build_moabb
from eeg_nullcheck.fm import harness as h

REPO = Path(__file__).resolve().parents[1]


def _strip(d: Any) -> Any:
    if isinstance(d, dict):
        return {k: _strip(v) for k, v in d.items() if k not in ("created", "runtime_s", "n_jobs")}
    if isinstance(d, list):
        return [_strip(v) for v in d]
    return d


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 10)))
    ap.add_argument("--out", type=Path, default=REPO / "results" / "v2" / "p6_cache_bench.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    ds = build_moabb("BNCI2014_001", args.subjects, manifest=REPO / "data" / "MANIFEST.sha256")
    build_s = time.perf_counter() - t0
    runs: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="nullcheck-p6cache-") as cache:
        for label in ("cold", "warm"):
            t = time.perf_counter()
            result, prov = h.run_audit(ds, n_jobs=1, p6_cache_dir=cache)
            wall = time.perf_counter() - t
            report = json.dumps(_strip(result.to_dict()), sort_keys=True).encode()
            runs[label] = {
                "wall_s": wall,
                "probe_runtime_s": {k: v.runtime_s for k, v in result.probes.items()},
                "perm_computed": prov["perm_computed"],
                "p6_cache": prov["p6_cache"],
                "report_sha256_stripped": hashlib.sha256(report).hexdigest(),
            }
            dataset_sha = prov["dataset_sha256"]
    cold, warm = runs["cold"], runs["warm"]
    identical = cold["report_sha256_stripped"] == warm["report_sha256_stripped"]
    out = {
        "schema": "nullcheck-v2-p6-cache-bench/1",
        "created": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "command": " ".join([Path(sys.executable).name, *sys.argv]),
        "dataset": {"name": "BNCI2014_001", "subjects": args.subjects, "n_epochs": ds.n_epochs,
                    "dataset_sha256": dataset_sha},
        "estimator": "ts-lr (locked default)",
        "n_jobs": 1,
        "build_s": build_s,
        "runs": runs,
        "cold_warm_reports_identical": identical,
        "p6_runtime_s": {"cold": cold["probe_runtime_s"]["P6"], "warm": warm["probe_runtime_s"]["P6"]},
        "p6_speedup": cold["probe_runtime_s"]["P6"] / warm["probe_runtime_s"]["P6"],
        "wall_speedup": cold["wall_s"] / warm["wall_s"],
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,  # bytes on macOS
        "host": {"system": platform.system(), "machine": platform.machine(), "python": platform.python_version(),
                 "physical_memory_bytes": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")},
        "oracle_sha256": h.oracle_sha256(),
        "versions": h.numeric_versions(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(f"wrote {args.out}: P6 cold {out['p6_runtime_s']['cold']:.1f} s, warm {out['p6_runtime_s']['warm']:.1f} s; "
          f"wall cold {cold['wall_s']:.1f} s, warm {warm['wall_s']:.1f} s; identical={identical}")
    return 0 if identical else 1


if __name__ == "__main__":
    sys.exit(main())
