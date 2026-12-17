"""Static figures for the report (SPEC §5): inline SVG in the HTML, and SVG + 300-dpi PNG files.

Every figure is drawn from the numbers stored in an audit result (nullcheck-report.json); nothing is
simulated. Figures use the object-oriented matplotlib API (no pyplot state), a fixed SVG hash salt and
no date metadata, so the same result always yields byte-identical SVG.
"""

from __future__ import annotations

import io
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.typing import RcKeyType

INK = "#1a1a1a"
NULL_FILL = "#b8b8b8"
CHANCE = "#6b6b6b"
HEADLINE = "#0b5cad"   # blue: the user's decoder
ACCENT = "#c75000"     # orange: the probe's own observed value
STYLE: dict[RcKeyType, Any] = {
    "svg.hashsalt": "eeg-nullcheck",
    "svg.fonttype": "none",
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
}
SMALL = (3.4, 1.8)  # inches; one column of a two-column journal page


def _finite(values: Sequence[Any] | None) -> list[float]:
    return [float(v) for v in values or [] if v is not None and math.isfinite(float(v))]


def _new(size: tuple[float, float] = SMALL) -> Figure:
    with mpl.rc_context(STYLE):
        return Figure(figsize=size, layout="constrained")


def null_histogram(null: Sequence[Any], observed: float | None, xlabel: str, *, chance: float | None = None,
                   headline: float | None = None) -> Figure:
    """Permutation null (grey histogram) with the observed statistic, chance and the headline marked."""
    with mpl.rc_context(STYLE):
        fig = _new()
        ax = fig.add_subplot()
        vals = _finite(null)
        if vals:
            ax.hist(vals, bins=min(30, max(5, len(set(vals)))), color=NULL_FILL, edgecolor="white", linewidth=0.3,
                    label=f"null (n = {len(vals)})")
        if chance is not None:
            ax.axvline(chance, color=CHANCE, linestyle="--", linewidth=0.8, label="chance")
        if headline is not None and math.isfinite(headline):
            ax.axvline(headline, color=HEADLINE, linestyle=":", linewidth=1.2, label="headline")
        if observed is not None and math.isfinite(observed):
            ax.axvline(observed, color=ACCENT, linewidth=1.6, label="observed")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("permutations")
        ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
        return fig


def p1_shared_units(shared: dict[str, int], required: str) -> Figure:
    """Units appearing in both train and test (any fold), per level; the required-disjoint unit highlighted."""
    with mpl.rc_context(STYLE):
        fig = _new((3.4, 1.3))
        ax = fig.add_subplot()
        levels = [lv for lv in ("subject", "session", "run") if lv in shared]
        counts = [int(shared[lv]) for lv in levels]
        colors = [ACCENT if lv == required else NULL_FILL for lv in levels]
        bars = ax.barh([f"{lv}s" for lv in levels], counts, color=colors, height=0.6)
        ax.bar_label(bars, padding=2, fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel(f"shared between train and test (required disjoint: {required})")
        ax.margins(x=0.15)
        return fig


def score_bars(labels: Sequence[str], values: Sequence[float | None],
               cis: Sequence[Sequence[float | None] | None], colors: Sequence[str], chance: float,
               ylabel: str = "balanced accuracy") -> Figure:
    """Bars with optional CI whiskers and a dashed chance line (P2 headline vs honest; P3 identity panel)."""
    with mpl.rc_context(STYLE):
        fig = _new((3.4, 2.0))
        ax = fig.add_subplot()
        xs = list(range(len(labels)))
        heights = [float(v) if v is not None and math.isfinite(float(v)) else 0.0 for v in values]
        bars = ax.bar(xs, heights, color=list(colors), width=0.6)
        for x, v, ci in zip(xs, values, cis, strict=True):
            if v is None or ci is None or ci[0] is None or ci[1] is None:
                continue
            ax.errorbar(x, float(v), yerr=[[float(v) - float(ci[0])], [float(ci[1]) - float(v)]], color=INK,
                        capsize=3, linewidth=0.8)
        texts = ax.bar_label(bars, labels=[f"{v:.3f}" if v is not None else "n/a" for v in values],
                             label_type="center", fontsize=7, fontweight="bold")
        for t, c in zip(texts, colors, strict=True):
            t.set_color(INK if c == NULL_FILL else "white")
        ax.axhline(chance, color=CHANCE, linestyle="--", linewidth=0.8, label="chance")
        ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
        ax.set_xticks(xs, list(labels))
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(ylabel)
        return fig


def confusion_heatmap(subjects: Sequence[str], counts: Sequence[Sequence[int]]) -> Figure:
    """Subject-ID confusion (rows: true subject, columns: predicted), row-normalised."""
    with mpl.rc_context(STYLE):
        n = len(subjects)
        side = min(6.5, max(2.6, 0.12 * n + 1.2))
        fig = _new((side, side * 0.85))
        ax = fig.add_subplot()
        rows = [[float(c) for c in r] for r in counts]
        norm = [[c / s if (s := sum(r)) else 0.0 for c in r] for r in rows]
        im = ax.imshow(norm, cmap="Greys", vmin=0.0, vmax=1.0, interpolation="nearest")
        ticks = list(range(n)) if n <= 30 else list(range(0, n, max(1, n // 15)))
        ax.set_xticks(ticks, [str(subjects[i]) for i in ticks], rotation=90)
        ax.set_yticks(ticks, [str(subjects[i]) for i in ticks])
        ax.set_xlabel("predicted subject")
        ax.set_ylabel("true subject")
        fig.colorbar(im, ax=ax, shrink=0.8, label="fraction of row")
        return fig


def figures_for(report: dict[str, Any]) -> dict[str, Figure]:
    """All figures for one audit result, keyed by a stable file stem."""
    probes = report.get("probes", {})
    head = report.get("headline", {})
    chance = float(head.get("chance", float("nan")))
    headline = head.get("score")
    figs: dict[str, Figure] = {}
    if "P1" in probes:
        m = probes["P1"]["metrics"]
        if "shared_units" in m:
            figs["p1_shared_units"] = p1_shared_units(m["shared_units"], str(m.get("required_unit", "")))
    if "P2" in probes and probes["P2"]["metrics"].get("honest") is not None:
        m = probes["P2"]["metrics"]
        figs["p2_headline_vs_honest"] = score_bars(
            ["your split", "honest split"], [headline, m["honest"]], [head.get("ci"), m.get("honest_ci")],
            [HEADLINE, ACCENT], chance)
    if "P3" in probes:
        m = probes["P3"]["metrics"]
        if m.get("lookup_accuracy") is not None:
            figs["p3_identity_lookup"] = score_bars(["headline", "Identity-Lookup", "chance"],
                                                    [headline, m["lookup_accuracy"], chance], [None, None, None],
                                                    [HEADLINE, ACCENT, NULL_FILL], chance)
            figs["p3_lookup_null"] = null_histogram(probes["P3"].get("null"), m["lookup_accuracy"],
                                                    "Identity-Lookup balanced accuracy", chance=chance,
                                                    headline=headline)
        conf = m.get("subject_confusion")
        if conf and m.get("subject_id_accuracy") is not None and len(conf.get("subjects", [])) <= 100:
            figs["p3_subject_confusion"] = confusion_heatmap(conf["subjects"], conf["counts"])
    if "P4" in probes:
        m = probes["P4"]["metrics"]
        if m.get("position_score") is not None:
            figs["p4_position_null"] = null_histogram(probes["P4"].get("null"), m["position_score"],
                                                      "trial-position balanced accuracy (median)", chance=chance)
        if m.get("lag1_agreement") is not None:
            figs["p4_lag1_null"] = null_histogram(m.get("lag1_null"), m["lag1_agreement"],
                                                  "within-run lag-1 label agreement")
    if "P5" in probes and probes["P5"]["metrics"].get("score") is not None:
        figs["p5_prestim_null"] = null_histogram(probes["P5"].get("null"), probes["P5"]["metrics"]["score"],
                                                 "pre-cue balanced accuracy", chance=chance, headline=headline)
    if "P6" in probes:
        for fam, fm in probes["P6"]["metrics"].get("families", {}).items():
            figs[f"p6_{fam}_null"] = null_histogram(fm.get("null"), fm.get("score"),
                                                    f"{fam} balanced accuracy", chance=chance, headline=headline)
    return figs


def to_svg(fig: Figure) -> str:
    """Inline-ready SVG markup (no XML prologue, no DOCTYPE, no metadata block)."""
    buf = io.StringIO()
    with mpl.rc_context(STYLE):
        fig.savefig(buf, format="svg", metadata={"Date": None, "Creator": None, "Format": None, "Type": None})
    text = buf.getvalue()
    start = text.index("<svg")
    svg = text[start:]
    if "<metadata>" in svg:
        a, b = svg.index("<metadata>"), svg.index("</metadata>") + len("</metadata>")
        svg = svg[:a] + svg[b:]
    return svg.strip()


def save_figures(report: dict[str, Any], out_dir: str | Path) -> list[Path]:
    """Write every figure as SVG (vector) and PNG (300 dpi) into out_dir. Returns the written paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for stem, fig in figures_for(report).items():
        svg = out / f"{stem}.svg"
        svg.write_text(to_svg(fig) + "\n")
        png = out / f"{stem}.png"
        with mpl.rc_context(STYLE):
            fig.savefig(png, format="png", dpi=300, metadata={"Software": None})
        written += [svg, png]
    return written
