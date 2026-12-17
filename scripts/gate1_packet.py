"""Assemble docs/GATE_1_PACKET.md from real command output (CLAUDE.md §8.6). Run on the data machine.

Usage: python scripts/gate1_packet.py   (after scripts/gate1_timing.py has written docs/gate1_timing.json)
"""

from __future__ import annotations

import datetime as dt
import json
import platform
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

CHECKS = [
    ("unit tests", [sys.executable, "-m", "pytest", "-q", "tests/unit"]),
    ("real-data tests", [sys.executable, "-m", "pytest", "-q", "tests/realdata"]),
    ("AST no-synthetic gate (R1-R5)", [sys.executable, "-m", "pytest", "-q", "tests/test_no_synthetic.py"]),
    ("oracle lock", [sys.executable, "-m", "pytest", "-q", "tests/test_oracle_lock.py"]),
    ("ruff", ["ruff", "check", "src", "tests", "scripts"]),
    ("mypy (strict)", [sys.executable, "-m", "mypy"]),
]


def run(cmd: list[str]) -> tuple[int, str]:
    p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    out = (p.stdout + p.stderr).strip().splitlines()
    return p.returncode, "\n".join(out[-40:])


def main() -> None:
    sha = run(["git", "rev-parse", "--short", "HEAD"])[1] or "no commit"
    dirty = run(["git", "status", "--porcelain"])[1]
    lines = [
        "# Gate 1 packet — Data & Oracle Lock",
        "",
        f"- Generated: {dt.datetime.now().isoformat(timespec='seconds')} on {platform.platform()}, "
        f"Python {platform.python_version()}",
        f"- Git: `{sha}`{' (uncommitted changes present)' if dirty else ''}",
        "",
        "## Automated checks",
        "",
        "| Check | Result |",
        "|---|---|",
    ]
    details = []
    for name, cmd in CHECKS:
        code, out = run(cmd)
        lines.append(f"| {name} | {'PASS' if code == 0 else f'FAIL (exit {code})'} |")
        details += [f"### {name}", "", f"`{' '.join(cmd[1:] if cmd[0] == sys.executable else cmd)}`", "",
                    "```", out, "```", ""]
    timing = REPO / "docs" / "gate1_timing.json"
    lines += ["", "## Timing and dataset summaries (docs/gate1_timing.json)", ""]
    if timing.exists():
        t = json.loads(timing.read_text())
        proj = {k: f"{v / 60:.1f} min" for k, v in t.items() if "projected" in k}
        builds = {k: f"{v:.1f} s" for k, v in t.items() if k.endswith(("_s_9subj", "_s_1subj", "build_s"))}
        lines += ["```json", json.dumps({"builds": builds, "projections": proj}, indent=2), "```", "",
                  "<details><summary>Full timing JSON</summary>", "", "```json",
                  json.dumps(t, indent=2), "```", "</details>", ""]
    else:
        lines += ["**MISSING**: run `python scripts/gate1_timing.py` first.", ""]
    lines += ["## Command output", "", *details]
    lines += [
        "## Owner sign-off checklist",
        "",
        "- [ ] Read `src/eeg_nullcheck/core/{splits,stats,verdicts}.py` and `core/locked.yaml`",
        "- [ ] Read the three RNG call sites in `core/stats.py`; uncomment them in `tests/synthetic_allowlist.txt`",
        "- [ ] `python scripts/lock_oracle.py --gate 1`, then re-run this packet (oracle lock must PASS)",
        "- [ ] Thresholds justified in `docs/THRESHOLDS.md`",
        "- [ ] Enable `.claude/settings.json` deny rules incl. `core/**`",
        "",
    ]
    out = REPO / "docs" / "GATE_1_PACKET.md"
    out.write_text("\n".join(lines))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
