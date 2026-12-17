"""Real-data fixtures. No skips: a missing dataset raises MissingDataError and the test fails.

Environment:
  NULLCHECK_MANIFEST   path to data/MANIFEST.sha256 (default: <repo>/data/MANIFEST.sha256)
  NULLCHECK_DS004504   BIDS root of ds004504 (default: ~/data/ds004504)
"""

import os
from pathlib import Path

import pandas as pd
import pytest

from eeg_nullcheck.builders import build_bids, build_moabb
from eeg_nullcheck.errors import MissingDataError

REPO = Path(__file__).resolve().parents[2]
MANIFEST = Path(os.environ.get("NULLCHECK_MANIFEST", REPO / "data" / "MANIFEST.sha256"))
DS004504 = Path(os.environ.get("NULLCHECK_DS004504", "~/data/ds004504")).expanduser()


def pytest_collection_modifyitems(items):
    for item in items:
        if "realdata" in str(item.fspath):
            item.add_marker(pytest.mark.realdata)


@pytest.fixture(scope="session")
def manifest_path():
    return MANIFEST


@pytest.fixture(scope="session")
def ds004504_root():
    return DS004504


@pytest.fixture(scope="session")
def bnci_s1():
    return build_moabb("BNCI2014_001", [1], manifest=MANIFEST)


@pytest.fixture(scope="session")
def lee_s1():
    return build_moabb("Lee2019_MI", [1], manifest=MANIFEST)


@pytest.fixture(scope="session")
def ds004504_subset_ids():
    tsv = DS004504 / "participants.tsv"
    if not tsv.exists():
        raise MissingDataError(f"{tsv} missing; download ds004504 (SPEC §6)")
    part = pd.read_csv(tsv, sep="\t", dtype=str)
    ids = []
    for g in ("A", "C"):
        ids += part[part["Group"] == g]["participant_id"].str.removeprefix("sub-").head(5).tolist()
    return ids


@pytest.fixture(scope="session")
def ds004504_subset(ds004504_subset_ids):
    return build_bids(DS004504, "eyesclosed", "Group", ["A", "C"], subjects=ds004504_subset_ids)


@pytest.fixture(scope="session")
def bnci_all():
    return build_moabb("BNCI2014_001", list(range(1, 10)), manifest=MANIFEST)


@pytest.fixture(scope="session")
def ds004504_full():
    """D-A, A vs C, all subjects (~66 s, ~2 GB)."""
    return build_bids(DS004504, "eyesclosed", "Group", ["A", "C"])
