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


class CardNotAllowlisted(NullCheckError):
    """P7: a URL outside the NC-V2-001 read-only Hugging Face allowlist (CLAUDE.md §9)."""

    code = "NC-E013"


class CardRevisionMismatch(NullCheckError):
    """P7: the card changed during the fetch, or its frontmatter disagrees with the Hub metadata."""

    code = "NC-E014"


class CardFormatChanged(NullCheckError):
    """P7: the braindecode training-data section no longer has the expected structure."""

    code = "NC-E015"


class EmbeddingProvenanceError(NullCheckError):
    """Frozen-embedding file does not match the audited container or the model card (Module B)."""

    code = "NC-E016"


class NullCacheCorrupt(NullCheckError):
    """A cached P6 permutation null failed its integrity or recomputation check."""

    code = "NC-E017"


class MissingExtra(NullCheckError, ImportError):
    """A v2 name or command was used without the packages of the [v2] extra."""

    code = "NC-E018"


class WindowsInvalid(NullCheckError, ValueError):
    """The window table or the split indices are unusable (v3)."""

    code = "NC-E019"


class EvaluationInvalid(NullCheckError):
    """`Report.raise_for_errors()` found at least one error-level finding (v3)."""

    code = "NC-E020"
