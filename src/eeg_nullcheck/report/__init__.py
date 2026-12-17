"""Report artifacts (SPEC §5): single-file HTML, nullcheck-report.json, static figures."""

from eeg_nullcheck.report.figures import figures_for, save_figures
from eeg_nullcheck.report.html import render_html
from eeg_nullcheck.report.json import load_report, write_json

__all__ = ["figures_for", "load_report", "render_html", "save_figures", "write_json"]
