"""Public API (SPEC §2.1)."""

from eeg_nullcheck.builders import build_bids, build_moabb
from eeg_nullcheck.container import AuditDataset
from eeg_nullcheck.probes.audit import audit
from eeg_nullcheck.probes.result import AuditResult
from eeg_nullcheck.report import load_report, render_html, save_figures, write_json

__all__ = ["AuditDataset", "AuditResult", "audit", "build_bids", "build_moabb", "load_report", "render_html",
           "save_figures", "write_json"]
