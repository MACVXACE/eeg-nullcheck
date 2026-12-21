"""action.yml gate logic (NC-V2-001 Module D, docs/V2_FM_PLAN.md §6.1).

The inline script is extracted from action.yml and run, with the action's env wiring, on the committed real reports
(read-only): the six v1.0 demo reports and two v2 census unit reports. Edge cases use tmp_path copies of a real report
with one field changed or removed, or its bytes truncated. Nothing under results/ is written.
Exit codes: 0 pass, 1 summary_state at or above fail-on, 2 report rejected.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
ACTION = REPO / "action.yml"
LOCK = REPO / "eval" / "LOCK.sha256"
DEMO_REPORTS = sorted((REPO / "results" / "demo").glob("*/*/nullcheck-report.json"))
CENSUS_FM_REPORT = REPO / "results/census/units/bnci2014_001/fm_STEEGFormer-base@150c4156e07b/nullcheck-report.json"
CENSUS_SKIPPED_REPORT = REPO / "results/census/units/bnci2014_001/pooled-p3_psd-lr/nullcheck-report.json"
ORDER = {"GREEN": 0, "AMBER": 1, "RED": 2}


def _step() -> dict[str, Any]:
    steps = yaml.safe_load(ACTION.read_text())["runs"]["steps"]
    assert len(steps) == 1
    step: dict[str, Any] = steps[0]
    return step


def _script() -> str:
    lines = _step()["run"].splitlines()
    start = lines.index("python3 - <<'PY'") + 1
    return "\n".join(lines[start : lines.index("PY", start)])


def _run(report: Path | str, fail_on: str = "RED", lock: Path = LOCK) -> subprocess.CompletedProcess[str]:
    env = {"PATH": os.environ["PATH"], "NULLCHECK_REPORT": str(report), "NULLCHECK_FAIL_ON": fail_on,
           "NULLCHECK_LOCK": str(lock)}
    return subprocess.run([sys.executable, "-I", "-c", _script()], env=env, capture_output=True, text=True,
                          check=False)


def _copy(tmp_path: Path, edit: dict[str, Any] | None = None, drop: str | None = None) -> Path:
    report = json.loads(DEMO_REPORTS[0].read_text())
    report.update(edit or {})
    if drop is not None:
        del report[drop]
    out = tmp_path / "nullcheck-report.json"
    out.write_text(json.dumps(report))
    return out


def test_real_reports_are_present() -> None:
    assert len(DEMO_REPORTS) == 6
    assert CENSUS_FM_REPORT.is_file()
    assert CENSUS_SKIPPED_REPORT.is_file()


def test_inputs_reach_the_script_only_through_env() -> None:
    action = yaml.safe_load(ACTION.read_text())
    assert set(action["inputs"]) == {"report", "fail-on"}
    assert action["inputs"]["fail-on"]["default"] == "RED"
    step = _step()
    assert "${{" not in step["run"]
    assert step["env"] == {"NULLCHECK_REPORT": "${{ inputs.report }}", "NULLCHECK_FAIL_ON": "${{ inputs.fail-on }}",
                           "NULLCHECK_LOCK": "${{ github.action_path }}/eval/LOCK.sha256"}


@pytest.mark.parametrize("fail_on", ["RED", "AMBER"])
@pytest.mark.parametrize("report", [*DEMO_REPORTS, CENSUS_FM_REPORT], ids=lambda p: str(p.relative_to(REPO)))
def test_real_report_exit_code_follows_its_summary_state(report: Path, fail_on: str) -> None:
    state = json.loads(report.read_text())["summary_state"]
    proc = _run(report, fail_on)
    assert proc.returncode == (1 if ORDER[state] >= ORDER[fail_on] else 0), proc.stderr
    assert f"NullCheck summary: {state};" in proc.stdout


@pytest.mark.parametrize(("state", "fail_on", "code"), [
    ("GREEN", "RED", 0), ("GREEN", "AMBER", 0), ("AMBER", "RED", 0), ("AMBER", "AMBER", 1), ("RED", "RED", 1),
    ("RED", "AMBER", 1)])
def test_threshold(tmp_path: Path, state: str, fail_on: str, code: int) -> None:
    proc = _run(_copy(tmp_path, {"summary_state": state}), fail_on)
    assert proc.returncode == code, proc.stderr
    assert ("NullCheck gate: passed" in proc.stdout) is (code == 0)


def test_skipped_summary_is_rejected_not_passed() -> None:
    assert json.loads(CENSUS_SKIPPED_REPORT.read_text())["summary_state"] == "SKIPPED"
    proc = _run(CENSUS_SKIPPED_REPORT)
    assert proc.returncode == 2
    assert "summary_state is 'SKIPPED'" in proc.stderr


def test_oracle_hash_mismatch_is_rejected(tmp_path: Path) -> None:
    oracle = json.loads(DEMO_REPORTS[0].read_text())["oracle"]
    oracle["locked_config_sha256"] = oracle["locked_config_sha256"][::-1]
    proc = _run(_copy(tmp_path, {"oracle": oracle, "summary_state": "GREEN"}))
    assert proc.returncode == 2
    assert "not produced by the locked oracle" in proc.stderr


def test_lock_entry_differing_from_report_is_rejected(tmp_path: Path) -> None:
    lock = tmp_path / "LOCK.sha256"
    want = json.loads(DEMO_REPORTS[0].read_text())["oracle"]["locked_config_sha256"]
    assert want in LOCK.read_text()
    lock.write_text(LOCK.read_text().replace(want, want[::-1]))
    proc = _run(DEMO_REPORTS[0], lock=lock)
    assert proc.returncode == 2
    assert "not produced by the locked oracle" in proc.stderr


@pytest.mark.parametrize("field", ["oracle", "summary_state"])
def test_report_missing_a_field_is_rejected(tmp_path: Path, field: str) -> None:
    assert _run(_copy(tmp_path, drop=field)).returncode == 2


def test_missing_report_is_rejected(tmp_path: Path) -> None:
    proc = _run(tmp_path / "absent.json")
    assert proc.returncode == 2
    assert "cannot read" in proc.stderr


def test_truncated_report_is_rejected(tmp_path: Path) -> None:
    out = tmp_path / "nullcheck-report.json"
    out.write_bytes(DEMO_REPORTS[0].read_bytes()[:200])
    proc = _run(out)
    assert proc.returncode == 2
    assert "cannot read" in proc.stderr


def test_non_object_report_is_rejected(tmp_path: Path) -> None:
    out = tmp_path / "nullcheck-report.json"
    out.write_text(json.dumps([json.loads(DEMO_REPORTS[0].read_text())]))
    assert _run(out).returncode == 2


@pytest.mark.parametrize("fail_on", ["red", "GREEN", "SKIPPED", ""])
def test_invalid_fail_on_is_rejected(fail_on: str) -> None:
    proc = _run(DEMO_REPORTS[0], fail_on)
    assert proc.returncode == 2
    assert "fail-on must be RED or AMBER" in proc.stderr


def test_missing_lock_file_is_rejected(tmp_path: Path) -> None:
    assert _run(DEMO_REPORTS[0], lock=tmp_path / "LOCK.sha256").returncode == 2

