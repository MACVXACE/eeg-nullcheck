"""Gate 2 packet (Day 5): checks, sanity gates S1-S6, locked audits on D-B (+ D-C s1), D-A cost projection.

Run on the data machine:  python scripts/gate2_packet.py [--n-jobs 4]
Writes results/gate2/*.json and docs/GATE_2_PACKET.md. Every number in the packet comes from these runs.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import platform
import resource
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from eeg_nullcheck.builders import build_bids, build_moabb
from eeg_nullcheck.config import locked
from eeg_nullcheck.pipelines import DEFAULTS, LogPSD, make_lr
from eeg_nullcheck.probes import audit as au
from eeg_nullcheck.probes.p3_identity import _identity_fold

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "gate2"
MANIFEST = Path(os.environ.get("NULLCHECK_MANIFEST", REPO / "data" / "MANIFEST.sha256"))
DS004504 = Path(os.environ.get("NULLCHECK_DS004504", "~/data/ds004504")).expanduser()

CHECKS = [
    ("unit tests", [sys.executable, "-m", "pytest", "-q", "tests/unit"]),
    ("real-data tests", [sys.executable, "-m", "pytest", "-q", "tests/realdata",
                         f"--junitxml={OUT / 'realdata_junit.xml'}"]),
    ("AST no-synthetic gate (R1-R5)", [sys.executable, "-m", "pytest", "-q", "tests/test_no_synthetic.py"]),
    ("oracle lock", [sys.executable, "-m", "pytest", "-q", "tests/test_oracle_lock.py"]),
    ("ruff", ["ruff", "check", "src", "tests", "scripts"]),
    ("mypy (strict)", [sys.executable, "-m", "mypy"]),
]


def run(cmd: list[str]) -> tuple[int, str]:
    p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    return p.returncode, "\n".join((p.stdout + p.stderr).strip().splitlines()[-30:])


def sanity_rows() -> list[str]:
    xml = OUT / "realdata_junit.xml"
    if not xml.exists():
        return ["| S1-S6 | junit XML missing |"]
    rows = []
    for tc in ET.parse(xml).getroot().iter("testcase"):
        if tc.get("classname", "").endswith("test_sanity_gates"):
            ok = not any(child.tag in ("failure", "error") for child in tc)
            rows.append(f"| {tc.get('name')} | {'PASS' if ok else 'FAIL'} |")
    return rows


def verdict_table(label: str, d: dict[str, Any]) -> list[str]:
    h = d["headline"]
    out = [f"### {label}", "",
           f"- Headline ({d['user_split']}): **{h['score']:.3f}** "
           f"[{h['ci'][0]:.3f}, {h['ci'][1]:.3f}], chance {h['chance']:.3f}",
           f"- Honest ({d['honest']['honest_split']}): **{d['honest']['honest']:.3f}**; "
           f"gap {d['honest']['gap_pp']:.1f} pp [{d['honest']['gap_ci_pp'][0]:.1f}, {d['honest']['gap_ci_pp'][1]:.1f}]",
           f"- Summary: **{d['summary_state']}**; not scored: {d['not_scored']}; deviations: {d['deviations']}",
           "", "| Probe | State | Reason | Conv. warnings | Runtime (s) |", "|---|---|---|---|---|"]
    for k, p in d["probes"].items():
        v = p["verdict"]
        out.append(f"| {k} | {v['state']} | {v['reason']} | {p['n_convergence_warnings']} | {p['runtime_s']:.1f} |")
    return [*out, ""]


def project_da(n_jobs: int) -> dict[str, Any]:
    """Time single units of D-A work (no full run, no score recorded) and project a full locked audit per
    estimator: headline + honest (k folds each), P3 identity (k folds), P6 eeg_high (k folds + n_perm perms).

    Parallel parts are timed as they will run: one batch of max(2, n_jobs) permutations under n_jobs
    workers gives the wall time per batch, so the projection is ceil(n_perm / batch) * batch wall time.
    P3 identity folds are timed serially and run ceil(k / n_jobs) rounds."""
    n_perm = int(locked()["stats"]["n_perm_estimator"])
    t0 = time.perf_counter()
    ds = build_bids(DS004504, "eyesclosed", "Group", ["A", "C"])
    proj: dict[str, Any] = {"build_s": time.perf_counter() - t0, "n_epochs": ds.n_epochs, "n_jobs": n_jobs,
                            "n_perm": n_perm}
    for name in DEFAULTS:
        ctx, _ = au.build_context(ds, estimator=DEFAULTS[name](20261216), n_jobs=n_jobs)
        eng, f0 = ctx.engine, ctx.user_folds[:1]
        t = time.perf_counter()
        feats, tail = eng.prepare(ds.eeg, ctx.estimator, ctx.user_folds, "t")   # L1 for all epochs + L2 x k
        t_prep = time.perf_counter() - t
        t = time.perf_counter()
        eng.predict(feats[:1], tail, ctx.y, ds.n_epochs, "t")
        t_tail = time.perf_counter() - t
        t = time.perf_counter()
        _identity_fold(feats[0].train, feats[0].test, ctx.subject[f0[0].train], 0)
        t_id = time.perf_counter() - t
        del feats
        p6 = make_pipeline(LogPSD(40.0, 100.0, ((50.0, 2.0), (100.0, 2.0))), StandardScaler(), make_lr(0))
        t = time.perf_counter()
        f6, tail6 = eng.prepare(ds.eeg, p6, ctx.user_folds, "t6")
        t_p6_prep = time.perf_counter() - t
        t = time.perf_counter()
        eng.predict(f6[:1], tail6, ctx.y, ds.n_epochs, "t6")
        t_tail6 = time.perf_counter() - t
        batch = max(2, n_jobs)
        t = time.perf_counter()
        eng.permutation_null(f6, tail6, ds.n_epochs, ctx.permuter(), ctx.scorer(), batch, "t6")
        t_batch = time.perf_counter() - t
        del f6
        k = len(ctx.user_folds)
        total = (2 * t_prep + 2 * k * t_tail + math.ceil(k / n_jobs) * t_id
                 + t_p6_prep + k * t_tail6 + math.ceil(n_perm / batch) * t_batch)
        proj[name] = {"prep_l1_l2_s": t_prep, "tail_fit_1fold_s": t_tail, "identity_fit_1fold_s": t_id,
                      "p6_prep_s": t_p6_prep, "p6_tail_fit_1fold_s": t_tail6,
                      "p6_perm_batch_size": batch, "p6_perm_batch_wall_s": t_batch,
                      "p6_perm_amortized_s": t_batch / batch, "projected_total_min": total / 60}
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    proj["peak_rss_main_process_gb"] = rss / 1e9
    return proj


def main() -> None:
    ap = argparse.ArgumentParser()
    # 4 workers max: on an 8 GB machine D-A holds ~2 GB of EEG plus ~1.1 GB of P6 fold features in the parent,
    # and each loky worker adds its interpreter plus one fold's aligned copy (~0.2 GB).
    ap.add_argument("--n-jobs", type=int, default=min(4, max(1, (os.cpu_count() or 2) // 2)))
    ap.add_argument("--skip-da", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    sha = run(["git", "rev-parse", "--short", "HEAD"])[1]
    lines = ["# Gate 2 packet — Probes, engine, sanity gates", "",
             f"- Generated {dt.datetime.now().isoformat(timespec='seconds')} on {platform.platform()}, "
             f"Python {platform.python_version()}, git `{sha}`, n_jobs={a.n_jobs}", "",
             "## Automated checks", "", "| Check | Result |", "|---|---|"]
    details = []
    for name, cmd in CHECKS:
        code, out = run(cmd)
        lines.append(f"| {name} | {'PASS' if code == 0 else f'FAIL (exit {code})'} |")
        details += [f"### {name}", "", "```", out, "```", ""]
    lines += ["", "## Sanity gates (SPEC §7)", "", "| Gate test | Result |", "|---|---|", *sanity_rows(), ""]

    lines += ["## Locked audits (default oracle; no deviations)", ""]
    bnci = build_moabb("BNCI2014_001", list(range(1, 10)), manifest=MANIFEST)
    for name, make in DEFAULTS.items():
        t = time.perf_counter()
        res = au.audit(bnci, estimator=make(20261216), n_jobs=a.n_jobs, cache_dir=REPO / "results" / "cache")
        d = res.to_dict()
        res.to_json(OUT / f"bnci2014_001_{name}.json")
        lines += verdict_table(f"D-B BNCI2014_001 (9 subjects), {name} — {time.perf_counter() - t:.0f} s", d)
    lee = build_moabb("Lee2019_MI", [1], manifest=MANIFEST)
    res = au.audit(lee, n_jobs=a.n_jobs, cache_dir=REPO / "results" / "cache")
    res.to_json(OUT / "lee2019_mi_s1_ts-lr.json")
    lines += verdict_table("D-C Lee2019_MI subject 1 only (exploratory; NOT the D-C demo), ts-lr", res.to_dict())

    if not a.skip_da:
        proj = project_da(a.n_jobs)
        (OUT / "ds004504_projection.json").write_text(json.dumps(proj, indent=2))
        lines += ["## D-A (ds004504) cost projection — no D-A audit was run", "", "```json",
                  json.dumps(proj, indent=2), "```", ""]
    lines += ["## Command output", "", *details,
              "## Owner sign-off checklist", "",
              "- [ ] Read `src/eeg_nullcheck/probes/**`, `container.py`, `pipelines.py`",
              "- [ ] `python scripts/lock_oracle.py --gate 2`; re-run the oracle-lock test",
              "- [ ] Add deny rules for `probes/**`, `container.py`, `pipelines.py`", ""]
    (REPO / "docs" / "GATE_2_PACKET.md").write_text("\n".join(lines))
    print(f"wrote {REPO / 'docs' / 'GATE_2_PACKET.md'}")


if __name__ == "__main__":
    main()
