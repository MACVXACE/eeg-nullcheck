"""NullCheck: does a finished EEG/BCI evaluation support its claim?

Names load on first use, so `import eeg_nullcheck` needs only the core dependencies. The v2 audit battery needs
`pip install "eeg-nullcheck[v2]"`.
"""

from importlib import import_module
from importlib.util import find_spec
from typing import TYPE_CHECKING, Any

__version__ = "3.0.0.dev0"

if TYPE_CHECKING:
    from eeg_nullcheck.api import (
        AuditDataset,
        AuditResult,
        audit,
        build_bids,
        build_moabb,
        from_arrays,
        from_epochs,
        load_report,
        render_html,
        save_figures,
        write_json,
    )
    from eeg_nullcheck.evaluate import check_predictions, compare
    from eeg_nullcheck.findings import Finding, Report
    from eeg_nullcheck.reliance import Band, Channels, check_reliance
    from eeg_nullcheck.split import check_split
    from eeg_nullcheck.windows import Windows

__all__ = ["AuditDataset", "AuditResult", "Band", "Channels", "Finding", "Report", "Windows", "__version__", "audit",
           "build_bids", "build_moabb", "check_predictions", "check_reliance", "check_split", "compare", "from_arrays",
           "from_epochs", "load_report", "render_html", "save_figures", "write_json"]

_CORE = {"Finding": "findings", "Report": "findings", "Windows": "windows", "check_split": "split",
         "check_predictions": "evaluate", "compare": "evaluate",
         "Band": "reliance", "Channels": "reliance", "check_reliance": "reliance"}
_V2_PACKAGES = ("mne", "mne_bids", "moabb", "pyriemann", "matplotlib")


def require_v2(what: str) -> None:
    """Raise MissingExtra, naming the install command, if a package of the [v2] extra is not installed."""
    missing = [name for name in _V2_PACKAGES if find_spec(name) is None]
    if missing:
        from eeg_nullcheck.errors import MissingExtra
        raise MissingExtra(f"`{what}` is part of the v2 audit battery and needs {', '.join(missing)}. "
                           'Run: pip install "eeg-nullcheck[v2]"')


def __getattr__(name: str) -> Any:
    if name in _CORE:
        return getattr(import_module(f"eeg_nullcheck.{_CORE[name]}"), name)
    if name in __all__:
        require_v2(f"eeg_nullcheck.{name}")
        return getattr(import_module("eeg_nullcheck.api"), name)
    raise AttributeError(f"module 'eeg_nullcheck' has no attribute {name!r}")
