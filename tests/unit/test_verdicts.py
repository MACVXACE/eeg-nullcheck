"""Boundary tests for every locked verdict rule (SPEC §4.3)."""

import pytest

from eeg_nullcheck.core import verdicts as v
from eeg_nullcheck.core.verdicts import State

CH = 0.5


def test_p1():
    assert v.p1(1, "subject").state is State.RED
    assert v.p1(0, "subject").state is State.GREEN


@pytest.mark.parametrize("gap,lo,ident,exp", [
    (10.0, 0.1, False, State.RED), (9.99, 0.1, False, State.AMBER), (3.0, 0.1, False, State.AMBER),
    (2.99, 0.1, False, State.GREEN), (25.0, 0.0, False, State.GREEN), (25.0, 5.0, True, State.GREEN),
])
def test_p2(gap, lo, ident, exp):
    assert v.p2(gap, lo, ident).state is exp


def test_p3_states():
    assert v.p3_lookup(0.9, 0.9, CH, 0.001, 1.0, "trial").state is State.NA
    assert v.p3_lookup(0.9, 0.9, CH, 0.001, 0.0, "subject").state is State.NA
    assert v.p3_lookup(0.9, 0.55, CH, 0.001, 1.0, "subject").state is State.NA       # near chance
    assert v.p3_lookup(0.86, 0.90, CH, 0.009, 1.0, "subject").state is State.RED
    assert v.p3_lookup(0.84, 0.90, CH, 0.009, 1.0, "subject").state is State.AMBER  # 0.84 < 0.85
    assert v.p3_lookup(0.86, 0.90, CH, 0.011, 1.0, "subject").state is State.GREEN


def test_p3_and_p6_red_needs_chance_plus_010():
    # headline 0.62: headline-0.05 = 0.57 but chance+0.10 = 0.60 -> 0.58 is not RED
    assert v.p3_lookup(0.58, 0.62, CH, 0.001, 1.0, "subject").state is State.AMBER
    assert v.p6_family("eog", 0.58, 0.62, CH, 0.001).state is State.AMBER
    assert v.p6_family("eog", 0.60, 0.62, CH, 0.001).state is State.RED


def test_p4_worst_of_two_and_skips():
    assert v.p4(None, CH, None, None, None, None, "subject-level static label").state is State.SKIPPED
    assert v.p4(0.66, CH, 0.001, 0.5, 0.5, 0.6).state is State.RED
    assert v.p4(0.52, CH, 0.3, 0.70, 0.49, 0.001).state is State.RED
    assert v.p4(0.52, CH, 0.3, 0.55, 0.49, 0.03).state is State.AMBER
    assert v.p4(0.52, CH, 0.3, 0.50, 0.49, 0.4).state is State.GREEN


def test_p5():
    assert v.p5(0.80, 0.90, CH, 0.001).state is State.RED     # >= 0.5 + 0.5*0.4 = 0.70
    assert v.p5(0.60, 0.90, CH, 0.001).state is State.AMBER
    assert v.p5(0.52, 0.90, CH, 0.2).state is State.GREEN
    assert v.p5(0.80, 0.54, CH, 0.001).state is State.NA


def test_summary_ignores_skipped_and_na():
    per = {"P1": v.p1(0, "s"), "P4": v.skipped("x"), "P5": v.na("y"), "P2": v.p2(5.0, 1.0, False)}
    state, not_scored = v.summary(per)
    assert state is State.AMBER and sorted(not_scored) == ["P4", "P5"]
