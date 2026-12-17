"""NullCheck: shortcut and leakage probes for EEG/BCI decoding results."""

__version__ = "0.1.0.dev0"

from eeg_nullcheck.api import (  # after __version__: submodules read it during import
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

__all__ = ["AuditDataset", "AuditResult", "__version__", "audit", "build_bids", "build_moabb", "from_arrays",
           "from_epochs", "load_report", "render_html", "save_figures", "write_json"]
