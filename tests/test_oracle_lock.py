"""Oracle lock (CLAUDE.md §2): every locked file matches eval/LOCK.sha256 and no locked file is unlisted."""

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LOCK = REPO / "eval" / "LOCK.sha256"


def _lock_module():
    spec = importlib.util.spec_from_file_location("lock_oracle", REPO / "scripts" / "lock_oracle.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_lock_matches():
    assert LOCK.exists(), "eval/LOCK.sha256 missing: the owner runs scripts/lock_oracle.py at Gate 1"
    lines = LOCK.read_text().splitlines()
    gate = int(lines[0].removeprefix("# gate: "))
    recorded = dict(reversed(line.split("  ", 1)) for line in lines[1:])
    mod = _lock_module()
    current = {f.as_posix(): mod.digest(f) for f in mod.locked_files(gate)}
    unlisted = sorted(set(current) - set(recorded))
    removed = sorted(set(recorded) - set(current))
    changed = sorted(k for k in current.keys() & recorded.keys() if current[k] != recorded[k])
    assert not unlisted and not removed and not changed, (
        f"oracle lock violated - changed: {changed}, unlisted: {unlisted}, removed: {removed}. "
        "Only the owner may re-lock, via a ticket in docs/ORACLE_CHANGELOG.md.")
