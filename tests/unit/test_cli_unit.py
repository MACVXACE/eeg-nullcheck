"""CLI argument handling, the demo plan and the demo index (SPEC §2.5, §9 item 1). No EEG data is read or computed;
the demo-index tests read the committed demo outputs in reports/demo/ and results/."""

import hashlib
import json
from pathlib import Path

import pytest

from eeg_nullcheck.cli import build_parser, collect_demo, demo_plan, main, spec_from_args
from eeg_nullcheck.errors import MissingDataError
from eeg_nullcheck.report.html import _p, chip

REPO = Path(__file__).resolve().parents[2]


def parse(*argv):
    return build_parser().parse_args(list(argv))


def test_commands_are_exactly_run_demo_report():
    sub = next(a for a in build_parser()._actions if a.dest == "command")
    assert set(sub.choices) == {"run", "demo", "report"}


def test_run_moabb_spec():
    a = parse("run", "--moabb", "BNCI2014_001", "--classes", "left_hand,right_hand", "--subjects", "1", "2",
              "--estimator", "psd-lr", "--out", "r")
    s = spec_from_args(a, [])
    assert (s.builder, s.moabb, s.subjects, s.classes, s.estimator) == (
        "moabb", "BNCI2014_001", ("1", "2"), ("left_hand", "right_hand"), "psd-lr")


def test_run_bids_spec_and_label_syntax():
    a = parse("run", "--bids", "/d", "--task", "eyesclosed", "--label", "participants.tsv:Group", "--classes", "A,C",
              "--segment", "2.0", "--out", "r")
    s = spec_from_args(a, [])
    assert (s.builder, s.label_column, s.segment_s, s.estimator) == ("bids", "Group", 2.0, "ts-lr")
    with pytest.raises(SystemExit):
        parse("run", "--bids", "/d", "--task", "t", "--label", "Group", "--classes", "A,C", "--out", "r")


def test_run_rejects_bad_combinations():
    with pytest.raises(SystemExit):  # needs one source
        parse("run", "--classes", "a,b", "--out", "r")
    with pytest.raises(SystemExit):  # both sources
        parse("run", "--moabb", "X", "--bids", "/d", "--classes", "a,b", "--out", "r")
    with pytest.raises(SystemExit):  # one class
        parse("run", "--moabb", "X", "--classes", "a", "--out", "r")
    with pytest.raises(SystemExit):  # BIDS-only flag with --moabb
        spec_from_args(parse("run", "--moabb", "X", "--classes", "a,b", "--task", "t", "--out", "r"), [])
    with pytest.raises(SystemExit):  # --bids without --task/--label
        spec_from_args(parse("run", "--bids", "/d", "--classes", "a,b", "--out", "r"), [])
    with pytest.raises(SystemExit):  # estimators are the two defaults only
        parse("run", "--moabb", "X", "--classes", "a,b", "--estimator", "svm", "--out", "r")


def test_demo_plan_matches_locked_configs():
    plan = demo_plan(REPO / "configs" / "demo", Path("reports"))
    got = {(s.out.as_posix(), s.builder, s.estimator) for s in plan}
    assert got == {(f"reports/{c}/{e}", b, e) for c, b in
                   (("bnci2014_001", "moabb"), ("ds004504", "bids"), ("lee2019_mi", "moabb"))
                   for e in ("ts-lr", "psd-lr")}
    lee = next(s for s in plan if s.moabb == "Lee2019_MI")
    assert lee.subjects == tuple(str(i) for i in range(1, 11))  # NC-15
    da = next(s for s in plan if s.builder == "bids")
    assert (da.task, da.label_column, da.classes, da.segment_s) == ("eyesclosed", "Group", ("A", "C"), 2.0)


def test_demo_fails_closed_outside_a_checkout(tmp_path, monkeypatch):
    """Installed from a wheel and run outside a repository checkout, `demo` has no configs/demo/*.yaml. It must raise
    MissingDataError before writing anything, never exit 0 with an empty results/provenance.json."""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(MissingDataError, match=r"\[NC-E000\].*needs a repository checkout"):
        main(["demo"])
    assert list(tmp_path.iterdir()) == []
    (tmp_path / "configs" / "demo").mkdir(parents=True)  # the folder alone, with no config in it, also fails
    with pytest.raises(MissingDataError):
        demo_plan(tmp_path / "configs" / "demo", tmp_path / "reports")
    assert not (tmp_path / "results").exists()


def test_p_value_shows_minimum_attainable():
    assert _p(0.004975124378109453, 200) == "p = 0.0050; min attainable 0.0050"
    assert _p(None, 200) == "p n/a"


def test_chip_always_carries_its_word():
    for state in ("RED", "AMBER", "GREEN", "SKIPPED", "N/A"):
        assert f">{state}</span>" in chip(state)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_collect_demo_copies_committed_outputs_and_indexes_them(tmp_path):
    plan = demo_plan(REPO / "configs" / "demo", REPO / "reports" / "demo")
    results, index = tmp_path / "results" / "demo", tmp_path / "results" / "provenance.json"
    written = collect_demo(plan, REPO / "configs" / "demo", results, index)
    assert index in written and len(written) == 2 * len(plan) + 1
    doc = json.loads(index.read_text())
    assert {(r["config"], r["estimator"]) for r in doc["runs"]} == {(s.out.parent.name, s.estimator) for s in plan}
    for run in doc["runs"]:
        for name, f in run["files"].items():
            committed = REPO / "results" / "demo" / run["config"] / run["estimator"] / name
            assert Path(f["path"]).read_bytes() == committed.read_bytes()
            assert f["sha256"] == _sha256(committed)
        assert run["run_provenance"] == json.loads((REPO / run["report_dir"] / "provenance.json").read_text())


def test_collect_demo_raises_on_missing_run_output(tmp_path):
    plan = demo_plan(REPO / "configs" / "demo", tmp_path / "reports")  # no run outputs exist here
    with pytest.raises(FileNotFoundError):
        collect_demo(plan, REPO / "configs" / "demo", tmp_path / "results", tmp_path / "provenance.json")


def test_committed_demo_index_matches_committed_results():
    doc = json.loads((REPO / "results" / "provenance.json").read_text())
    plan = demo_plan(REPO / "configs" / "demo", Path("reports/demo"))
    assert {(r["config"], r["estimator"]) for r in doc["runs"]} == {(s.out.parent.name, s.estimator) for s in plan}
    assert doc["configs"] == {f"configs/demo/{p.name}": _sha256(p)
                              for p in sorted((REPO / "configs" / "demo").glob("*.yaml"))}
    for run in doc["runs"]:
        for f in run["files"].values():
            assert f["sha256"] == _sha256(REPO / f["path"])
