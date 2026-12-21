"""Export an audited container for frozen-embedding extraction (NC-V2-001, docs/V2_FM_PLAN.md §3.2).

Builds the dataset exactly as the v1.0 demo did (configs/demo/<name>.yaml through the locked builders) and writes
eeg.npy, the per-epoch SHA-256 digests, the valid P5 windows and export.json to OUT/<config stem>/. No labels and no
subject ids are exported. No score is computed. Refuses an existing output directory.

    .venv/bin/python scripts/export_fm_container.py --config configs/demo/bnci2014_001.yaml --out ~/data/nullcheck-fm
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import yaml

from eeg_nullcheck.builders import build_bids, build_moabb
from eeg_nullcheck.container import AuditDataset
from eeg_nullcheck.fm.embeddings import export_container

REPO = Path(__file__).resolve().parents[1]


def build(cfg_path: Path, manifest: Path | None = None) -> tuple[AuditDataset, str]:
    """(dataset, canonical P7 id) for one configs/demo/*.yaml, built as cli.execute builds it.

    manifest: the MOABB data manifest, verified and recorded in provenance. None means NULLCHECK_MANIFEST, else the
    absolute REPO/data/MANIFEST.sha256, which is what the pinned export.json files record. The census passes v1.0's
    relative path instead (scripts/shortcut_census.py). The BIDS builder ignores it.
    """
    cfg = yaml.safe_load(cfg_path.read_text())
    classes = tuple(cfg["classes"])
    if cfg["builder"] == "moabb":
        if manifest is None:
            manifest = Path(os.environ.get("NULLCHECK_MANIFEST", REPO / "data" / "MANIFEST.sha256"))
        return build_moabb(cfg["dataset"], [int(s) for s in cfg["subjects"]], classes=classes,
                           manifest=manifest), str(cfg["dataset"])
    if cfg["builder"] == "bids":
        root = Path(cfg["root"]).expanduser()
        label = str(cfg["label"]).split(":", 1)[-1]
        return build_bids(root, cfg["task"], label, classes, segment_s=cfg.get("segment_s")), root.name
    raise ValueError(f"{cfg_path}: unknown builder {cfg['builder']!r}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, required=True, help="configs/demo/<name>.yaml")
    ap.add_argument("--out", type=Path, required=True, help="parent directory; writes OUT/<config stem>/")
    args = ap.parse_args()
    t0 = time.perf_counter()
    ds, dataset_id = build(args.config)
    meta = export_container(ds, args.out.expanduser() / args.config.stem, dataset_id)
    size = sum(p.stat().st_size for p in (args.out.expanduser() / args.config.stem).iterdir())
    print(f"exported {dataset_id}: {meta['n_epochs']} epochs, {meta['n_pre_valid']} P5 windows, "
          f"{size / 1e9:.2f} GB, container_sha256 {meta['container_sha256']} in {time.perf_counter() - t0:.0f} s",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
