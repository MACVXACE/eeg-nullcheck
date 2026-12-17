"""Numbered errors on copies of real ds004504 files with fields removed (CLAUDE.md §1)."""

import shutil

import pandas as pd
import pytest

from eeg_nullcheck.builders import build_bids, build_moabb
from eeg_nullcheck.builders.bids import read_participants
from eeg_nullcheck.errors import (
    ClassValuesMissing,
    DatasetNotVerified,
    LabelColumnMissing,
    ParticipantsFileMissing,
    TaskNotFound,
    TooFewSubjectsPerClass,
)


@pytest.fixture
def part_copy(tmp_path, ds004504_root):
    shutil.copy(ds004504_root / "participants.tsv", tmp_path / "participants.tsv")
    return tmp_path


def test_e001(tmp_path):
    with pytest.raises(ParticipantsFileMissing):
        read_participants(tmp_path, "Group", ["A", "C"])


def test_e002(part_copy):
    df = pd.read_csv(part_copy / "participants.tsv", sep="\t").drop(columns=["Group"])
    df.to_csv(part_copy / "participants.tsv", sep="\t", index=False)
    with pytest.raises(LabelColumnMissing):
        read_participants(part_copy, "Group", ["A", "C"])


def test_e003(part_copy):
    with pytest.raises(ClassValuesMissing):
        read_participants(part_copy, "Group", ["A", "X"])


def test_e004(part_copy):
    df = pd.read_csv(part_copy / "participants.tsv", sep="\t")
    df = pd.concat([df[df["Group"] == "A"], df[df["Group"] == "C"].head(4)])
    df.to_csv(part_copy / "participants.tsv", sep="\t", index=False)
    with pytest.raises(TooFewSubjectsPerClass):
        read_participants(part_copy, "Group", ["A", "C"])


def test_e005(ds004504_root):
    with pytest.raises(TaskNotFound):
        build_bids(ds004504_root, "eyesopen", "Group", ["A", "C"])


def test_e009():
    with pytest.raises(DatasetNotVerified):
        build_moabb("Cho2017", [1])
