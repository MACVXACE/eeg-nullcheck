"""Verdict rules (SPEC §4.3). LOCKED at Gate 1. Pure functions of numbers + locked thresholds.

Rationale for every threshold: docs/THRESHOLDS.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from eeg_nullcheck.config import locked


class State(StrEnum):
    RED = "RED"
    AMBER = "AMBER"
    GREEN = "GREEN"
    SKIPPED = "SKIPPED"
    NA = "N/A"


SEVERITY = {State.RED: 2, State.AMBER: 1, State.GREEN: 0}


@dataclass(frozen=True)
class Verdict:
    state: State
    reason: str


def _v() -> dict[str, Any]:
    cfg: dict[str, Any] = locked()["verdicts"]
    return cfg


def skipped(reason: str) -> Verdict:
    return Verdict(State.SKIPPED, reason)


def na(reason: str) -> Verdict:
    return Verdict(State.NA, reason)


EPS = 1e-9  # float tolerance so that headline - chance == delta exactly counts as near chance


def _near_chance(headline: float, chance: float) -> Verdict | None:
    if headline - chance <= float(_v()["near_chance_delta"]) + EPS:
        return na(f"headline near chance (headline - chance = {headline - chance:.3f} "
                  f"<= {_v()['near_chance_delta']})")
    return None


def _rivals(score: float, headline: float, chance: float) -> bool:
    v = _v()
    return score >= headline - float(v["rivals_margin"]) and score >= chance + float(v["rivals_min_above_chance"])


def p1(shared_required_units: int, unit_name: str) -> Verdict:
    if shared_required_units > 0:
        return Verdict(State.RED, f"{shared_required_units} {unit_name}(s) appear in both train and test")
    return Verdict(State.GREEN, f"no {unit_name} shared between train and test")


def p2(gap_pp: float, ci_low_pp: float, identical_split: bool) -> Verdict:
    v = _v()
    if identical_split:
        return Verdict(State.GREEN, "your split already matches the claim")
    if gap_pp >= float(v["p2_red_gap_pp"]) and ci_low_pp > 0:
        return Verdict(State.RED, f"gap {gap_pp:.1f} pp (CI low {ci_low_pp:.1f} pp > 0)")
    if gap_pp >= float(v["p2_amber_gap_pp"]) and ci_low_pp > 0:
        return Verdict(State.AMBER, f"gap {gap_pp:.1f} pp (CI low {ci_low_pp:.1f} pp > 0)")
    return Verdict(State.GREEN, f"gap {gap_pp:.1f} pp (CI low {ci_low_pp:.1f} pp)")


def p3_lookup(lookup: float, headline: float, chance: float, p: float, seen_fraction: float,
              label_scope: str) -> Verdict:
    if label_scope != "subject":
        return na("labels vary within subject")
    if seen_fraction == 0:
        return na("no test subject is in the training set: lookup impossible")
    if (nc := _near_chance(headline, chance)) is not None:
        return nc
    v = _v()
    if p < float(v["alpha_red"]) and _rivals(lookup, headline, chance):
        return Verdict(State.RED, f"identity lookup {lookup:.3f} rivals headline {headline:.3f} (p={p:.4f})")
    if p < float(v["alpha_red"]) and lookup >= chance + float(v["half_delta_fraction"]) * (headline - chance):
        return Verdict(State.AMBER, f"identity lookup {lookup:.3f} explains >= half of the margin over chance")
    return Verdict(State.GREEN, f"identity lookup {lookup:.3f} (p={p:.4f})")


def p4(classifier_score: float | None, chance: float, p_classifier: float | None,
       lag1: float | None, lag1_expected: float | None, p_lag1: float | None,
       skip_reason: str | None = None) -> Verdict:
    """Worse of two sub-tests: trial-position classifier and within-run lag-1 label agreement."""
    if skip_reason is not None:
        return skipped(skip_reason)
    v = _v()
    subs: list[Verdict] = []
    if classifier_score is not None and p_classifier is not None:
        if p_classifier < float(v["alpha_red"]) and \
                classifier_score >= chance + float(v["p4_classifier_min_above_chance"]):
            subs.append(Verdict(State.RED, f"trial position predicts label: {classifier_score:.3f} "
                                           f"(p={p_classifier:.4f})"))
        elif p_classifier < float(v["alpha_amber"]):
            subs.append(Verdict(State.AMBER, f"trial position weakly predicts label (p={p_classifier:.4f})"))
        else:
            subs.append(Verdict(State.GREEN, f"trial position: {classifier_score:.3f} (p={p_classifier:.4f})"))
    if lag1 is not None and lag1_expected is not None and p_lag1 is not None and not math.isnan(lag1):
        if p_lag1 < float(v["alpha_red"]) and lag1 >= lag1_expected + float(v["p4_lag1_min_above_expected"]):
            subs.append(Verdict(State.RED, f"lag-1 label agreement {lag1:.3f} vs expected "
                                           f"{lag1_expected:.3f} (p={p_lag1:.4f})"))
        elif p_lag1 < float(v["alpha_amber"]):
            subs.append(Verdict(State.AMBER, f"lag-1 label agreement elevated (p={p_lag1:.4f})"))
        else:
            subs.append(Verdict(State.GREEN, f"lag-1 label agreement {lag1:.3f} (p={p_lag1:.4f})"))
    if not subs:
        return skipped("no P4 sub-test could run")
    return worst(subs)


def p5(score: float, headline: float, chance: float, p: float) -> Verdict:
    if (nc := _near_chance(headline, chance)) is not None:
        return nc
    v = _v()
    if p < float(v["alpha_red"]) and score >= chance + float(v["half_delta_fraction"]) * (headline - chance):
        return Verdict(State.RED, f"pre-cue EEG scores {score:.3f} (p={p:.4f})")
    if p < float(v["alpha_amber"]):
        return Verdict(State.AMBER, f"pre-cue EEG beats chance (p={p:.4f})")
    return Verdict(State.GREEN, f"pre-cue EEG {score:.3f} (p={p:.4f})")


def p6_family(family: str, score: float, headline: float, chance: float, p: float) -> Verdict:
    if (nc := _near_chance(headline, chance)) is not None:
        return nc
    v = _v()
    if p < float(v["alpha_red"]) and _rivals(score, headline, chance):
        return Verdict(State.RED, f"{family} alone {score:.3f} rivals the EEG decoder {headline:.3f} (p={p:.4f})")
    if p < float(v["alpha_red"]):
        return Verdict(State.AMBER, f"{family} alone beats chance: {score:.3f} (p={p:.4f})")
    return Verdict(State.GREEN, f"{family} alone {score:.3f} (p={p:.4f})")


def worst(verdicts: list[Verdict]) -> Verdict:
    """Most severe among RED/AMBER/GREEN; SKIPPED and N/A never count as GREEN."""
    ranked = [v for v in verdicts if v.state in SEVERITY]
    if not ranked:
        return verdicts[0] if verdicts else skipped("nothing ran")
    return max(ranked, key=lambda v: SEVERITY[v.state])


def summary(per_probe: dict[str, Verdict]) -> tuple[State, list[str]]:
    """Report summary: worst state among scored probes, plus the list of SKIPPED/N/A probes."""
    scored = [v for v in per_probe.values() if v.state in SEVERITY]
    not_scored = [k for k, v in per_probe.items() if v.state not in SEVERITY]
    state = max(scored, key=lambda v: SEVERITY[v.state]).state if scored else State.SKIPPED
    return state, not_scored
