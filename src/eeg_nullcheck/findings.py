"""Finding and Report: what the v3 checks return. A report always lists what was not checked."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from eeg_nullcheck.errors import EvaluationInvalid


@dataclass(frozen=True, repr=False)
class Finding:
    code: str
    level: Literal["error", "info"]
    message: str
    fold: int | None = None                 # position in the list of folds; None for a single split
    rows: tuple[tuple[int, int], ...] = ()  # (test row, row it shares samples with)
    units: tuple[Any, ...] = ()             # subjects, (subject, session) or (subject, session, run)
    values: dict[str, Any] = field(default_factory=dict)  # the numbers behind the message

    def __str__(self) -> str:
        where = "" if self.fold is None else f" fold {self.fold}"
        return f"{self.code} {self.level}{where}: {self.message}"

    __repr__ = __str__  # notebooks show repr(); the fields stay available as attributes


@dataclass(frozen=True, repr=False)
class Report:
    claim: str | None  # None: the check does not depend on a claim
    findings: tuple[Finding, ...]
    not_checked: tuple[str, ...]

    @property
    def errors(self) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.level == "error")

    def raise_for_errors(self) -> None:
        """Raise if there is an error finding. Items under `not_checked` do not raise: read them."""
        if self.errors:
            raise EvaluationInvalid(str(self))

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=_plain)

    def __str__(self) -> str:
        title = "NullCheck" if self.claim is None else f"NullCheck, claim: {self.claim}"
        lines = [title, *(str(f) for f in self.findings)]
        if self.claim is None and not self.findings:  # check_reliance refused; it never looks for errors
            lines.append("Nothing was evaluated.")
        elif self.claim is not None and not self.errors:
            lines.append("No errors found in what was checked.")
        if self.not_checked:
            lines += ["Not checked:", *(f"  - {item}" for item in self.not_checked)]
        return "\n".join(lines)

    __repr__ = __str__


def _plain(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else str(value)
