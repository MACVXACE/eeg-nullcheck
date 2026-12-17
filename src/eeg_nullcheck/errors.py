"""Numbered NullCheck errors (SPEC §2.4). No error path falls back to substitute data."""

from __future__ import annotations


class NullCheckError(Exception):
    """Base class for every NullCheck error."""

    code: str = "NC-E000"

    def __init__(self, message: str) -> None:
        super().__init__(f"[{self.code}] {message}")


class MissingDataError(NullCheckError):
    """A required real data file is missing or its hash does not match the manifest."""

    code = "NC-E000"


class ParticipantsFileMissing(NullCheckError):
    code = "NC-E001"


class LabelColumnMissing(NullCheckError):
    code = "NC-E002"


class ClassValuesMissing(NullCheckError):
    code = "NC-E003"


class TooFewSubjectsPerClass(NullCheckError):
    code = "NC-E004"


class TaskNotFound(NullCheckError):
    code = "NC-E005"


class ChannelIntersectionTooSmall(NullCheckError):
    code = "NC-E006"


class LineFreqUnknown(NullCheckError):
    code = "NC-E007"


class SfreqNotResamplable(NullCheckError):
    code = "NC-E008"


class DatasetNotVerified(NullCheckError):
    code = "NC-E009"


class BidsReadFailed(NullCheckError):
    code = "NC-E010"


class EstimatorIncompatible(NullCheckError):
    code = "NC-E011"


class ContainerInvalid(NullCheckError):
    """An AuditDataset failed its internal consistency checks (programming or input error)."""

    code = "NC-E012"
