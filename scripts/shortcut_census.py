"""Module C census: "The EEG Shortcut Tax" (NC-V2-001, docs/V2_FM_PLAN.md §5, signed docs/V2_PREREG_PACKET.md).

Runs the 36 pre-registered units (21 audited rows, 3 MIRepNet P7-only rows, 12 pooled P3 identity runs) under
the rules of packet §6, then aggregates census.json, census.md and census.svg. Logic: src/eeg_nullcheck/fm/census.py.

    .venv/bin/python scripts/shortcut_census.py --data ~/data/nullcheck-fm --out results/census   # from the repo root

- Every pin (packet, manifest, models.yaml, locked oracle, P7 fixtures, v1.0 reports, 18 embedding files) is
  checked before anything runs. Any drift stops the census.
- Containers are rebuilt from configs/demo/*.yaml exactly as scripts/export_fm_container.py builds them, and must
  match the pinned container_sha256.
- P7 fetches each pinned card live once (read-only Hugging Face GETs, CLAUDE.md §9, NC-V2-001).
- Re-running resumes: completed units (done.json + matching SHA-256) are skipped. census.lock refuses a second run.
- n_jobs is 1 (owner Q10). NullCheck errors are never caught.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from eeg_nullcheck.container import AuditDataset
from eeg_nullcheck.fm.census import Hooks, run_census
from export_fm_container import build  # same directory: the exact container builder used for the exports

REPO = Path(__file__).resolve().parents[1]


def census_build(cfg_path: Path) -> tuple[AuditDataset, str]:
    """The export builder, with the MOABB manifest passed the way v1.0 cli.execute passes it: NULLCHECK_MANIFEST,
    else 'data/MANIFEST.sha256' relative to the working directory (the repository root). provenance.manifest then
    equals the v1.0 reports' value (packet §6 rule 6). The manifest file, and so the container and its pinned
    SHA-256, is the same."""
    return build(cfg_path, manifest=Path(os.environ.get("NULLCHECK_MANIFEST", "data/MANIFEST.sha256")))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path("~/data/nullcheck-fm"),
                    help="directory holding embeddings/ (the 15 npz and 3 .skipped.json of the signed manifest)")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "census")
    ap.add_argument("--p6-cache", type=Path, default=REPO / "results" / "cache" / "census_p6",
                    help="content-keyed P6 null cache (docs/V2_FM_PLAN.md §4)")
    args = ap.parse_args()
    census = run_census(REPO, args.data.expanduser(), args.out.expanduser(), Hooks(build=census_build),
                        blocked=REPO / "BLOCKED.md", p6_cache=args.p6_cache.expanduser())
    print(f"census complete: {len(census['rows'])} rows, plan {census['plan_sha256']}; "
          f"{args.out / 'census.json'}, census.md, census.svg", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
