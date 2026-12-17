"""Single-file HTML report (SPEC §5).

One self-contained file: inline CSS, inline SVG figures, no JavaScript beyond <details>, no network
requests. Every number is read from the audit result (nullcheck-report.json); nothing is typed by hand.
Every status chip carries its word, so the report never relies on colour alone. Output is a pure function
of the result (its own `created` timestamp included), so the same JSON always renders the same bytes.
"""

from __future__ import annotations

import html
import math
from pathlib import Path
from typing import Any

from eeg_nullcheck.probes.result import AuditResult
from eeg_nullcheck.report.figures import figures_for, to_svg
from eeg_nullcheck.report.json import as_report

MAX_BYTES = 5 * 1024 * 1024  # SPEC §5: <= 5 MB
PROBE_ORDER = ("P1", "P2", "P3", "P4", "P5", "P6")
TITLES = {"P1": "P1 · Split audit", "P2": "P2 · Honest re-split", "P3": "P3 · Identity-Lookup shortcut",
          "P4": "P4 · Trial order (no EEG)", "P5": "P5 · Pre-stimulus EEG", "P6": "P6 · Non-neural signals"}
# One sentence on what each probe measures, one on what it does NOT mean (SPEC §5, §1, §8).
MEASURES = {
    "P1": "Whether any subject, session or run appears in both the training and the test data of your split, "
          "at the unit your claim requires to be disjoint.",
    "P2": "The optimism of your split relative to your claim: your score minus the score of the same pipeline "
          "under a split that matches the claim.",
    "P3": "Whether recognising who the subject is, then answering with that subject's training label, can reach "
          "your score without decoding the task.",
    "P4": "Whether trial position or within-run label order alone, with no EEG at all, predicts your labels.",
    "P5": "Whether your pipeline can decode the labels from EEG that ends at least 0.2 s before the cue.",
    "P6": "Can these signals alone predict your labels, and do they rival your EEG decoder?",
}
NOT_MEANS = {
    "P1": "Shared units describe the split; on their own they do not show that the score is inflated (see P2).",
    "P2": "A gap can also come from genuine non-stationarity across subjects or sessions, not only from leakage.",
    "P3": "A high lookup score shows the shortcut is available under this split; it does not prove your decoder "
          "used it.",
    "P4": "Predictable order is a property of the protocol; it does not show that your decoder used it.",
    "P5": "A positive result can also come from legitimate anticipation when the cue order is predictable "
          "(compare P4).",
    "P6": "High-band (>40 Hz) scalp EEG mixes muscle activity with neural gamma, and EOG mixes eye movement with "
          "frontal EEG. NullCheck never claims any band or channel is purely muscle or purely ocular.",
}

CSS = """
:root{--ink:#1a1a1a;--muted:#555;--line:#d9d9d9;--bg:#fff;--soft:#f6f6f4;
--red:#a51d1d;--amber:#8a4b00;--green:#1d6b33;--grey:#4d4d4d}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",
Helvetica,Arial,sans-serif}
main{max-width:980px;margin:0 auto;padding:32px 24px 48px}
h1{font-size:22px;margin:0 0 4px;font-weight:650;letter-spacing:-.01em}
h2{font-size:15px;margin:36px 0 12px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);
font-weight:600}
h3{font-size:16px;margin:0;font-weight:620}
.sub{color:var(--muted);margin:0 0 20px}
dl.meta{display:grid;grid-template-columns:max-content 1fr;gap:4px 16px;margin:0;font-size:14px}
dl.meta dt{color:var(--muted)}dl.meta dd{margin:0}
pre{white-space:pre-wrap;word-break:break-word;font:12px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace;
margin:0;background:var(--soft);padding:8px 10px;border-radius:4px}
.chip{display:inline-block;font:700 12px/1 ui-monospace,SFMono-Regular,Menlo,monospace;letter-spacing:.04em;
padding:5px 8px;border-radius:3px;color:#fff;vertical-align:middle;white-space:nowrap}
.chip.RED{background:var(--red)}.chip.AMBER{background:var(--amber)}.chip.GREEN{background:var(--green)}
.chip.SKIPPED,.chip.NA{background:var(--grey)}
.strip{display:grid;grid-template-columns:repeat(3,1fr) auto;gap:16px;align-items:end;border-top:2px solid var(--ink);
border-bottom:1px solid var(--line);padding:18px 0}
.big{font-size:34px;font-weight:650;line-height:1.1;font-variant-numeric:tabular-nums}
.label{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.06em}
.ci{font-size:13px;color:var(--muted);font-variant-numeric:tabular-nums}
.summary{text-align:right}.summary .chip{font-size:16px;padding:8px 12px}
.note{border-left:3px solid var(--amber);background:#fbf6ee;padding:10px 14px;margin:16px 0;font-size:14px}
.note.ok{border-color:var(--line);background:var(--soft)}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-weight:600;color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.05em}
.cards{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.card{border:1px solid var(--line);border-radius:6px;padding:16px;display:flex;flex-direction:column;gap:10px}
.card header{display:flex;justify-content:space-between;align-items:center;gap:8px}
.main{font-size:20px;font-weight:620;font-variant-numeric:tabular-nums}
.reason{font-size:13px;color:var(--muted)}
.measures{margin:0;font-size:14px}.notmean{margin:0;font-size:13px;color:var(--muted)}
.notmean b{color:var(--ink)}
.fig svg{width:100%;height:auto;display:block}
.facts{font-size:13px;color:var(--muted);margin:0;padding-left:18px}
details{font-size:13px}details summary{cursor:pointer;color:var(--muted)}
footer{margin-top:40px;border-top:1px solid var(--line);padding-top:16px;font-size:13px}
footer ul{padding-left:18px}
.disclosure{font-style:italic}
@media (max-width:760px){.cards,.strip{grid-template-columns:1fr}.summary{text-align:left}}
@media print{.card{break-inside:avoid}}
"""


def _e(x: Any) -> str:
    return html.escape(str(x), quote=True)


def _num(x: Any, nd: int = 3) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{float(x):.{nd}f}"


def _p(p: Any, n_null: int) -> str:
    """p-value with its minimum attainable value under n_null permutations (FM1)."""
    if p is None:
        return "p n/a"
    floor = f"; min attainable {1 / (n_null + 1):.4f}" if n_null else ""
    return f"p = {float(p):.4f}{floor}"


def _ci(ci: Any, nd: int = 3, unit: str = "") -> str:
    if not ci or ci[0] is None or ci[1] is None:
        return ""
    return f"95% CI [{float(ci[0]):.{nd}f}{unit}, {float(ci[1]):.{nd}f}{unit}]"


def chip(state: str) -> str:
    cls = "NA" if state == "N/A" else state
    return f'<span class="chip {_e(cls)}">{_e(state)}</span>'


def _fig(svgs: dict[str, str], key: str) -> str:
    return f'<div class="fig">{svgs[key]}</div>' if key in svgs else ""


def _card(name: str, probe: dict[str, Any] | None, main: str, facts: list[str], figs: str) -> str:
    if probe is None:
        return (f'<article class="card" id="{_e(name)}"><header><h3>{_e(TITLES[name])}</h3>{chip("SKIPPED")}'
                f'</header><div class="reason">not run in this audit</div></article>')
    v = probe["verdict"]
    fact_html = "".join(f"<li>{f}</li>" for f in facts)
    warn = int(probe.get("n_convergence_warnings", 0))
    fact_html += f"<li>ConvergenceWarnings: {warn}</li>"
    return (f'<article class="card" id="{_e(name)}"><header><h3>{_e(TITLES[name])}</h3>{chip(v["state"])}</header>'
            f'<div class="main">{main}</div><div class="reason">{_e(v["reason"])}</div>{figs}'
            f'<p class="measures"><b>Measures.</b> {_e(MEASURES[name])}</p>'
            f'<p class="notmean"><b>Does not mean.</b> {_e(NOT_MEANS[name])}</p>'
            f'<ul class="facts">{fact_html}</ul></article>')


def _cards(r: dict[str, Any], svgs: dict[str, str]) -> str:
    P = r["probes"]
    n_perm = int(r["oracle"].get("n_perm_estimator", 0))
    n_cheap = int(r["oracle"].get("n_perm_cheap", 0))
    out = []

    p = P.get("P1")
    if p:
        m = p["metrics"]
        su = m.get("shared_units", {})
        main = f'{m.get("folds_sharing_required_unit", "n/a")} of {m.get("n_folds", "n/a")} folds share a ' \
               f'{_e(m.get("required_unit", ""))}'
        facts = [f"claim: {_e(m.get('claim'))}; required-disjoint unit: {_e(m.get('required_unit'))}",
                 "shared across folds: " + ", ".join(f"{_e(k)}s {_e(v)}" for k, v in su.items())]
        out.append(_card("P1", p, main, facts, _fig(svgs, "p1_shared_units")))
    else:
        out.append(_card("P1", None, "", [], ""))

    p = P.get("P2")
    if p:
        m = p["metrics"]
        main = (f'gap {_num(m.get("gap_pp"), 1)} pp <span class="ci">{_e(_ci(m.get("gap_ci_pp"), 1, " pp"))}</span>'
                if m.get("gap_pp") is not None else "n/a")
        facts = [f"honest split: {_e(m.get('honest_split'))}; tested epochs {_e(m.get('n_test_honest'))}",
                 f"honest score {_num(m.get('honest'))} {_e(_ci(m.get('honest_ci')))}"]
        if m.get("identical_split"):
            facts.append("your split already matches the claim")
        out.append(_card("P2", p, main, facts, _fig(svgs, "p2_headline_vs_honest")))
    else:
        out.append(_card("P2", None, "", [], ""))

    p = P.get("P3")
    if p:
        m = p["metrics"]
        if m.get("lookup_accuracy") is not None:
            main = f'lookup {_num(m["lookup_accuracy"])} <span class="ci">{_e(_p(m.get("lookup_p"), n_cheap))}</span>'
        else:
            main = "lookup not computed"
        facts = [f"seen fraction (test segments whose subject is in training): {_num(m.get('seen_fraction'))}"]
        if m.get("identity_feature_source"):
            facts.append(f"identity features: {_e(m['identity_feature_source'])}")
        if m.get("subject_id_accuracy") is not None:
            facts.append(f"subject-ID accuracy {_num(m['subject_id_accuracy'])} "
                         f"(chance {_num(m.get('subject_id_chance'))})")
        elif m.get("subject_id"):
            facts.append(f"subject ID: {_e(m['subject_id'])}")
        out.append(_card("P3", p, main, facts, _fig(svgs, "p3_lookup_null")))
    else:
        out.append(_card("P3", None, "", [], ""))

    p = P.get("P4")
    if p:
        m = p["metrics"]
        if m.get("position_score") is not None:
            main = (f'position {_num(m["position_score"])} '
                    f'<span class="ci">{_e(_p(m.get("position_p"), n_cheap))}</span>')
        else:
            main = "no position score"
        facts = []
        if m.get("lag1_agreement") is not None:
            facts.append(f"lag-1 agreement {_num(m['lag1_agreement'])} vs expected {_num(m.get('lag1_expected'))} "
                         f"({_e(_p(m.get('lag1_p'), n_cheap))})")
        if "subjects_used" in m:
            excl = m.get("subjects_excluded_lt2_runs") or []
            facts.append(f"subjects used {_e(m['subjects_used'])}; excluded (&lt; 2 runs) {len(excl)}")
        out.append(_card("P4", p, main, facts, _fig(svgs, "p4_position_null") + _fig(svgs, "p4_lag1_null")))
    else:
        out.append(_card("P4", None, "", [], ""))

    p = P.get("P5")
    if p:
        m = p["metrics"]
        main = (f'pre-cue {_num(m.get("score"))} <span class="ci">{_e(_p(m.get("p"), n_perm))}</span>'
                if m.get("score") is not None else "no pre-cue score")
        facts = []
        if m.get("window_s"):
            facts.append(f"window cue + [{_e(m['window_s'][0])}, {_e(m['window_s'][1])}] s; "
                         f"valid epochs {_e(m.get('n_valid'))} ({_num(m.get('pre_valid_fraction'))})")
        if m.get("processing"):
            facts.append(f"provenance: {_e(m['processing'])}")
        if "P4" in P:
            facts.append(f"P4 (trial order) for comparison: {P['P4']['verdict']['state']}")
        out.append(_card("P5", p, main, facts, _fig(svgs, "p5_prestim_null")))
    else:
        out.append(_card("P5", None, "", [], ""))

    p = P.get("P6")
    if p:
        m = p["metrics"]
        fams = m.get("families", {})
        rows = "".join(
            f"<tr><td>{_e(k)}</td><td>{chip(f['state'])}</td><td>{_num(f.get('score'))}</td>"
            f"<td>{_e(_p(f.get('p'), n_perm))}</td><td>{_e(f.get('band_hz', ['', ''])[0])}&ndash;"
            f"{_e(f.get('band_hz', ['', ''])[1])} Hz</td></tr>" for k, f in fams.items())
        main = (f'<table><thead><tr><th>family</th><th>state</th><th>score</th><th>p</th><th>band</th></tr></thead>'
                f'<tbody>{rows}</tbody></table>')
        excl = sorted({f"{c}±{hw} Hz" for f in fams.values() for c, hw in f.get("excluded_line_bands", [])})
        facts = [f"line bands excluded: {_e(', '.join(excl)) or 'none'}",
                 f"families absent: {_e(', '.join(m.get('families_absent', [])) or 'none')}"]
        figs = "".join(_fig(svgs, f"p6_{k}_null") for k in fams)
        out.append(_card("P6", p, main, facts, figs))
    else:
        out.append(_card("P6", None, "", [], ""))
    return '<section class="cards">' + "".join(out) + "</section>"


def _identity_panel(r: dict[str, Any], svgs: dict[str, str]) -> str:
    p = r["probes"].get("P3")
    if p is None:
        return ""
    m = p["metrics"]
    body = [f'<p>{chip(p["verdict"]["state"])} {_e(p["verdict"]["reason"])}</p>',
            _fig(svgs, "p3_identity_lookup")]
    conf = m.get("subject_confusion")
    if conf and m.get("subject_id_accuracy") is not None:
        if "p3_subject_confusion" in svgs:
            body.append(_fig(svgs, "p3_subject_confusion"))
        else:  # > 100 subjects: top-k summary instead of a heatmap
            subs, counts = conf["subjects"], conf["counts"]
            acc = []
            for i, s in enumerate(subs):
                tot = sum(counts[i])
                if tot:
                    acc.append((counts[i][i] / tot, s, tot))
            acc.sort(key=lambda t: (-t[0], str(t[1])))
            rows = "".join(f"<tr><td>{_e(s)}</td><td>{a:.3f}</td><td>{t}</td></tr>" for a, s, t in acc[:10])
            body.append(f"<p>{len(subs)} subjects (heatmap shown up to 100). Ten most identifiable:</p>"
                        f"<table><thead><tr><th>subject</th><th>ID accuracy</th><th>test segments</th></tr></thead>"
                        f"<tbody>{rows}</tbody></table>")
    else:
        body.append("<p>No subject-ID model was fitted for this audit.</p>")
    return "<h2>Identity panel (P3)</h2>" + "".join(body)


def _footer(r: dict[str, Any], run_provenance: dict[str, Any] | None) -> str:
    o, prov = r["oracle"], r["provenance"]
    rp = run_provenance or {}
    runtime = float(r["headline"].get("runtime_s") or 0.0) + sum(float(p.get("runtime_s") or 0.0)
                                                                    for p in r["probes"].values())
    versions = {"eeg-nullcheck": o.get("version"), "python": o.get("python"), "mne": prov.get("mne_version"),
                "moabb": prov.get("moabb_version")}
    versions.update(sorted(rp.get("packages", {}).items()))  # stable order, whatever the source dict
    vers = ", ".join(f"{_e(k)} {_e(v)}" for k, v in versions.items() if v)
    shas = prov.get("source_sha256", {})
    sha_rows = "".join(f"<tr><td>{_e(k)}</td><td><code>{_e(v)}</code></td></tr>" for k, v in sorted(shas.items()))
    claims = "".join(f"<li>{_e(c)}</li>" for c in r["non_claims"])
    return (
        "<footer><h2>Provenance</h2><dl class=\"meta\">"
        f"<dt>packages</dt><dd>{vers}</dd>"
        f"<dt>git SHA</dt><dd><code>{_e(rp.get('git_sha', 'not recorded with this result'))}</code></dd>"
        f"<dt>locked config SHA-256</dt><dd><code>{_e(o.get('locked_config_sha256'))}</code></dd>"
        f"<dt>seed</dt><dd>{_e(o.get('seed'))}</dd>"
        f"<dt>permutations</dt><dd>{_e(o.get('n_perm_estimator'))} (estimator nulls), {_e(o.get('n_perm_cheap'))} "
        f"(P3 lookup, P4); bootstrap {_e(o.get('bootstrap_b'))}</dd>"
        f"<dt>runtime</dt><dd>{runtime:.0f} s (n_jobs {_e(o.get('n_jobs'))})</dd>"
        f"<dt>builder</dt><dd>{_e(prov.get('builder', 'user'))}; {_e(prov.get('processing', ''))}</dd>"
        f"<dt>created</dt><dd>{_e(r.get('created'))} · schema {_e(r.get('schema_version'))}</dd></dl>"
        f"<details><summary>Source data SHA-256 ({len(shas)} files)</summary><table>{sha_rows}</table></details>"
        f"<h2>What this report does not claim</h2><ul>{claims}</ul>"
        f'<p class="disclosure">{_e(r["ai_disclosure"])}</p></footer>'
    )


def render_html(result: AuditResult | dict[str, Any] | str | Path, path: str | Path | None = None,
                run_provenance: dict[str, Any] | None = None) -> str:
    """Render the single-file report from an AuditResult, a report dict or a nullcheck-report.json path.

    run_provenance (optional): {"git_sha": ..., "packages": {...}} captured when the audit ran; shown in the
    footer. Writes the file if `path` is given; always returns the HTML text.
    """
    r = as_report(result)
    svgs = {k: to_svg(f) for k, f in figures_for(r).items()}
    ds, sc, head, hon = r["dataset"], r["scopes"], r["headline"], r["honest"]
    prov = r["provenance"]
    name = prov.get("dataset") or prov.get("root") or "user-supplied dataset"
    classes = ", ".join(f"{_e(k)} {_e(v)}" for k, v in (ds.get("class_counts") or {}).items())
    aux = ", ".join(f"{_e(k)} ({len(v)})" for k, v in (ds.get("aux") or {}).items()) or "none"
    not_scored = ", ".join(f"{_e(k)} ({_e(r['probes'][k]['verdict']['state'])})" for k in r["not_scored"]
                           if k in r["probes"])
    dev = r["deviations"]
    dev_html = (f'<div class="note"><b>Deviations from the locked oracle:</b><ul>'
                f'{"".join(f"<li>{_e(d)}</li>" for d in dev)}</ul></div>' if dev else
                '<div class="note ok">No deviations from the locked oracle (thresholds, permutations, seed and '
                'scope rules as pre-registered).</div>')
    gap = hon.get("gap_pp")
    doc = (
        "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
        f"<title>NullCheck report · {_e(name)}</title><style>{CSS}</style></head><body><main>"
        f"<h1>NullCheck report · {_e(name)}</h1>"
        f'<p class="sub">Six confound probes on one decoding result. Summary state = the worst of P1&ndash;P6; '
        f"SKIPPED and N/A are listed separately and never count as GREEN.</p>"
        '<dl class="meta">'
        f"<dt>dataset</dt><dd>{_e(name)} · {_e(ds.get('n_subjects'))} subjects · {_e(ds.get('n_epochs'))} epochs "
        f"· {_e(ds.get('n_eeg'))} EEG channels · aux {aux}</dd>"
        f"<dt>class counts</dt><dd>{classes}</dd>"
        f"<dt>scopes</dt><dd>label_scope {_e(sc.get('label_scope'))} · claim {_e(sc.get('claim'))} · "
        f"fit_scope {_e(sc.get('fit_scope'))}</dd>"
        f"<dt>user split</dt><dd>{_e(r['user_split'])}</dd>"
        f"<dt>estimator</dt><dd><pre>{_e(r['estimator'])}</pre></dd></dl>"
        '<section class="strip">'
        f'<div><div class="label">headline (your split)</div><div class="big">{_num(head.get("score"))}</div>'
        f'<div class="ci">{_e(_ci(head.get("ci")))} · chance {_num(head.get("chance"))}</div></div>'
        f'<div><div class="label">honest ({_e(hon.get("honest_split") or "not run")})</div>'
        f'<div class="big">{_num(hon.get("honest"))}</div><div class="ci">{_e(_ci(hon.get("honest_ci")))}</div></div>'
        f'<div><div class="label">gap</div><div class="big">{_num(gap, 1)}{" pp" if gap is not None else ""}</div>'
        f'<div class="ci">{_e(_ci(hon.get("gap_ci_pp"), 1, " pp"))}</div></div>'
        f'<div class="summary"><div class="label">summary</div>{chip(r["summary_state"])}'
        f'<div class="ci">not scored: {not_scored or "none"}</div></div></section>'
        f"{dev_html}<h2>Probes</h2>{_cards(r, svgs)}{_identity_panel(r, svgs)}{_footer(r, run_provenance)}"
        "</main></body></html>\n"
    )
    if len(doc.encode()) > MAX_BYTES:
        raise ValueError(f"report is {len(doc.encode())} bytes, above the {MAX_BYTES}-byte limit (SPEC §5)")
    if path is not None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(doc)
    return doc
