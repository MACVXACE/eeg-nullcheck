"""Report rendering and CLI smoke tests on real audit outputs (SPEC §5, §2.5).

Inputs are the Gate-2 locked audits of BNCI2014_001 (results/gate2/*.json, generated from the real data by
scripts/gate2_packet.py). One CLI `run` audits real BNCI2014_001 subject 1 end to end.
"""

import html
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from eeg_nullcheck.probes.result import AI_DISCLOSURE, NON_CLAIMS
from eeg_nullcheck.report import figures_for, load_report, render_html
from eeg_nullcheck.report.figures import to_svg
from eeg_nullcheck.report.html import MAX_BYTES, PROBE_ORDER
from eeg_nullcheck.report.json import REQUIRED_KEYS, validate

REPO = Path(__file__).resolve().parents[2]
GATE2 = [REPO / "results" / "gate2" / f"bnci2014_001_{e}.json" for e in ("ts-lr", "psd-lr")]
CLI = Path(sys.executable).parent / "eeg-nullcheck"


@pytest.fixture(params=GATE2, ids=lambda p: p.stem)
def report(request):
    return load_report(request.param)


def test_html_is_self_contained_and_deterministic(report):
    doc = render_html(report)
    assert doc == render_html(report)
    assert len(doc.encode()) <= MAX_BYTES
    assert "<script" not in doc.lower()
    assert not re.findall(r'(?:src|href)\s*=\s*"(?:https?:)?//', doc)
    assert set(re.findall(r"https?://[^\"\s<]+", doc)) <= {"http://www.w3.org/2000/svg", "http://www.w3.org/1999/xlink"}
    assert doc.count("<svg") == len(figures_for(report))


def test_html_carries_every_verdict_number_and_required_text(report):
    doc = render_html(report)
    for name in PROBE_ORDER:
        state = report["probes"][name]["verdict"]["state"]
        card = doc[doc.index(f'id="{name}"'):]
        card = card[:card.index("</article>")]
        assert f">{html.escape(state)}</span>" in card
        assert html.escape(report["probes"][name]["verdict"]["reason"]) in card
        assert "Does not mean." in card
    assert f'chip {report["summary_state"]}">{report["summary_state"]}</span>' in doc
    assert f'{report["headline"]["score"]:.3f}' in doc and f'{report["honest"]["honest"]:.3f}' in doc
    assert f'{report["honest"]["gap_pp"]:.1f} pp' in doc
    for claim in NON_CLAIMS:
        assert html.escape(claim) in doc
    assert html.escape(AI_DISCLOSURE) in doc
    assert "No deviations from the locked oracle" in doc
    for sha in report["provenance"]["source_sha256"].values():
        assert sha in doc
    for cls, n in report["dataset"]["class_counts"].items():
        assert f"{cls} {n}" in doc


def test_untrusted_strings_are_escaped():
    r = json.loads(GATE2[0].read_text())
    r["estimator"] = "<script>alert(1)</script>"
    r["deviations"] = ['n_permutations=10 <b onmouseover="x">']
    doc = render_html(validate(r))
    assert "<script>" not in doc and "&lt;script&gt;alert(1)&lt;/script&gt;" in doc
    assert "onmouseover=\"x\"" not in doc and "Deviations from the locked oracle" in doc


def test_schema_is_checked():
    r = json.loads(GATE2[0].read_text())
    assert REQUIRED_KEYS <= set(r)
    with pytest.raises(ValueError, match="schema_version"):
        validate({**r, "schema_version": "0.9"})
    with pytest.raises(ValueError, match="missing keys"):
        validate({k: v for k, v in r.items() if k != "oracle"})


def test_figures_are_deterministic_svg(report):
    a = {k: to_svg(f) for k, f in figures_for(report).items()}
    b = {k: to_svg(f) for k, f in figures_for(report).items()}
    assert a == b
    assert set(a) == {"p1_shared_units", "p2_headline_vs_honest", "p4_position_null", "p4_lag1_null",
                      "p5_prestim_null", "p6_eog_null", "p6_eeg_high_null"}
    assert all(s.startswith("<svg") and "<metadata>" not in s for s in a.values())


def test_cli_report_rerenders_existing_json(tmp_path):
    out = tmp_path / "rep"
    p = subprocess.run([str(CLI), "report", str(GATE2[0]), "--out", str(out)], capture_output=True, text=True,
                       cwd=REPO)
    assert p.returncode == 0, p.stderr
    doc = (out / "nullcheck-report.html").read_text()
    assert doc == render_html(load_report(GATE2[0]), run_provenance=json.loads((out / "provenance.json").read_text()))
    assert not (out / "nullcheck-report.json").exists()  # report re-renders; it never recomputes or rewrites
    stems = set(figures_for(load_report(GATE2[0])))
    assert {f.name for f in (out / "figures").iterdir()} == {f"{s}.{x}" for s in stems for x in ("svg", "png")}
    prov = json.loads((out / "provenance.json").read_text())
    assert prov["rendered_from"] == str(GATE2[0]) and prov["git_sha"]


def test_cli_run_bnci_s1_end_to_end(tmp_path):
    """`run` on real BNCI2014_001 subject 1: JSON matches the locked schema of the Gate-2 audit."""
    out = tmp_path / "run"
    p = subprocess.run([sys.executable, "-m", "eeg_nullcheck.cli", "run", "--moabb", "BNCI2014_001", "--classes",
                        "left_hand,right_hand", "--subjects", "1", "--estimator", "psd-lr", "--out", str(out)],
                       capture_output=True, text=True, cwd=REPO)
    assert p.returncode == 0, p.stderr[-3000:]
    got = load_report(out / "nullcheck-report.json")
    ref = load_report(GATE2[1])
    assert set(got) == set(ref)
    assert set(got["probes"]) == set(PROBE_ORDER)
    assert got["deviations"] == [] and got["provenance"]["subjects"] == [1]
    assert "LogPSD" in got["estimator"]
    assert (out / "nullcheck-report.html").read_text() == render_html(
        got, run_provenance=json.loads((out / "provenance.json").read_text()))


def test_cli_unverified_dataset_raises_numbered_error(tmp_path):
    p = subprocess.run([sys.executable, "-m", "eeg_nullcheck.cli", "run", "--moabb", "Cho2017", "--classes", "a,b",
                        "--out", str(tmp_path)], capture_output=True, text=True, cwd=REPO)
    assert p.returncode != 0 and "[NC-E009]" in p.stderr
    assert not any(tmp_path.iterdir())
