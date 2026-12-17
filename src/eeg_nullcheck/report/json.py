"""nullcheck-report.json I/O (SPEC §5, schema 1.0). The schema itself is AuditResult.to_dict (locked)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from eeg_nullcheck.probes.result import SCHEMA_VERSION, AuditResult

REQUIRED_KEYS = frozenset({
    "schema_version", "dataset", "provenance", "scopes", "estimator", "user_split", "headline", "honest",
    "probes", "summary_state", "not_scored", "oracle", "deviations", "created", "non_claims", "ai_disclosure",
})


def write_json(result: AuditResult, path: str | Path) -> Path:
    """Write the locked AuditResult JSON (strict JSON: NaN becomes null)."""
    return result.to_json(path)


def validate(report: dict[str, Any]) -> dict[str, Any]:
    """Check a report dict against schema 1.0; raise ValueError naming what is wrong."""
    if report.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"schema_version {report.get('schema_version')!r}; this renderer reads {SCHEMA_VERSION!r}")
    missing = sorted(REQUIRED_KEYS - set(report))
    if missing:
        raise ValueError(f"report JSON is missing keys {missing}")
    for name, p in report["probes"].items():
        if not {"verdict", "metrics", "null"} <= set(p) or not {"state", "reason"} <= set(p["verdict"]):
            raise ValueError(f"probe {name} lacks verdict/metrics/null")
    return report


def load_report(path: str | Path) -> dict[str, Any]:
    """Read and validate a nullcheck-report.json."""
    data: dict[str, Any] = json.loads(Path(path).read_text())
    return validate(data)


def as_report(obj: AuditResult | dict[str, Any] | str | Path) -> dict[str, Any]:
    """Accept an AuditResult, an already-loaded report dict, or a path to a report JSON.

    The result is canonicalised exactly as AuditResult.to_json writes it (sorted keys, strict JSON), so an
    in-memory result and its JSON file render byte-identical reports."""
    if isinstance(obj, AuditResult):
        obj = obj.to_dict()
    if isinstance(obj, dict):
        canonical: dict[str, Any] = json.loads(json.dumps(obj, sort_keys=True, allow_nan=False))
        return validate(canonical)
    return validate(json.loads(json.dumps(load_report(obj), sort_keys=True)))
