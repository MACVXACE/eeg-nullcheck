"""Generate the NC-V2-001 preprint assets (paper/generated/) from the committed census only.

    .venv/bin/python scripts/build_paper_assets.py                 # writes paper/generated/
    .venv/bin/python scripts/build_paper_assets.py --out DIR       # same files into DIR (used by verify_paper.py)

Inputs (read-only): results/census/census.json, results/census/plan.json, the committed unit reports under
results/census/units/, the six v2.0.0 pinned files (SHA-256 from disk) and installed package metadata.

Outputs:
- macros.tex: one \\newcommand per value cited in paper/main.tex, each with its JSON source path in a comment;
- tables.tex: booktabs tables for D-A, D-B, D-C, Rule 6 parity and FH1-FH4;
- fig1_shortcut_tax.pdf, fig2_esfr_vs_task.pdf: vector figures.

Every number is formatted with the census renderer's own helpers (eeg_nullcheck.fm.census._f/_ci/p7_word), so each
string equals the one in census.md. The script computes no score: it copies, counts and takes min/max over stored
values. The prose of main.tex depends on a few facts about the data (for example "D-A has four above-chance FMs");
those are asserted below (PROSE PRECONDITION), so the build stops if the census ever disagrees with the text.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import re
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from eeg_nullcheck.fm.census import _ci, _f, p7_word

REPO = Path(__file__).resolve().parents[1]
RELEASE_TAG = "v2.0.0"  # the release that ships the census; the paper reports this version, not the working tree's
CENSUS = Path("results/census/census.json")
PLAN = Path("results/census/plan.json")
UNITS = Path("results/census/units")
PINNED = {  # the six v2.0.0 files whose bytes must not change (macro suffix -> path)
    "Packet": Path("docs/V2_PREREG_PACKET.md"),
    "LockFile": Path("eval/LOCK.sha256"),
    "Plan": PLAN,
    "CensusJson": CENSUS,
    "CensusMd": Path("results/census/census.md"),
    "CensusSvg": Path("results/census/census.svg"),
}
MANIFEST = Path("docs/V2_PREREG_MANIFEST.json")
FM_REQUIREMENTS = Path("scripts/fm_extract_requirements.txt")
TAGS = {"D-A": "DA", "D-B": "DB", "D-C": "DC"}
DATASET_ORDER = ("ds004504", "BNCI2014_001", "Lee2019_MI")
EST = {"ts-lr": "Tslr", "psd-lr": "Psdlr", "cbramod-pretrained": "Cbramod", "eegpt-pretrained": "Eegpt",
       "labram-pretrained": "Labram", "STEEGFormer-base": "Steegformer", "signal-jepa": "Signaljepa",
       "mirepnet-pretrained": "Mirepnet"}
PROBE_WORD = {"P1": "POne", "P2": "PTwo", "P3": "PThree", "P4": "PFour", "P5": "PFive", "P6": "PSix"}
SKIP_RE = re.compile(r"^(\d+) of (\d+) template channels are not in the recording: (.+)$")

# Static-figure colours: categorical slots 1 and 2 of the dataviz reference palette (validated on white);
# identity is never colour alone (marker shape + text label carry P7 and estimator kind).
CLASSICAL_C = "#257de0"
FM_C = "#f47230"
INK = "#1a1a1a"
MUTED = "#6b6b6b"
GRID = "#e7e7e7"
P7_MARKER = {"GREEN": "o", "AMBER": "D", "RED": "^"}
FIG_STYLE: dict[Any, Any] = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],      # ships with matplotlib: same glyphs on every machine
    "font.size": 7.5,
    "axes.titlesize": 8,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "axes.edgecolor": "#8a8a8a",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "pdf.fonttype": 42,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
}
PDF_META = {"CreationDate": None, "ModDate": None, "Producer": None, "Creator": None}


class PreconditionFailed(RuntimeError):
    """The census no longer supports a sentence of paper/main.tex."""


def need(cond: bool, what: str) -> None:
    if not cond:
        raise PreconditionFailed(f"PROSE PRECONDITION failed: {what}")


# --------------------------------------------------------------------------------------------- helpers
def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tex_escape(s: str) -> str:
    out = []
    for ch in s:
        out.append({"_": r"\_", "&": r"\&", "%": r"\%", "#": r"\#", "$": r"\$", "{": r"\{", "}": r"\}",
                    "§": r"\S{}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
                    "\\": r"\textbackslash{}", "<": r"\ensuremath{<}", ">": r"\ensuremath{>}"}.get(ch, ch))
    return "".join(out)


def tex_num(s: str) -> str:
    """A census-formatted number string ("-3.8", "0.901", "N/A") in LaTeX text mode."""
    return r"\ensuremath{-}" + s[1:] if s.startswith("-") else s


def tex_int(n: int) -> str:
    return f"{n:,}".replace(",", "{,}")


def tt(s: str) -> str:
    return r"\texttt{" + tex_escape(s) + "}"


def release_version(repo: Path) -> str:
    """`__version__` of the release tag. The census was published in this release; later version bumps of the
    working tree (e.g. a packaging-only 2.0.1) must not change the version the paper reports."""
    init = subprocess.run(["git", "-C", str(repo), "show", f"{RELEASE_TAG}:src/eeg_nullcheck/__init__.py"],
                          capture_output=True, text=True, check=True).stdout
    m = re.search(r'^__version__ = "([^"]+)"$', init, re.M)
    need(m is not None, f"__version__ found at {RELEASE_TAG}")
    return m.group(1) if m else ""


def model_key(row: dict[str, Any]) -> str:
    label = str(row["label"])
    return label.split("/", 1)[1] if label.startswith("braindecode/") else label


def is_fm(row: dict[str, Any]) -> bool:
    return str(row["label"]).startswith("braindecode/")


def near_chance(row: dict[str, Any], delta: float) -> bool:
    return bool(row["headline"]["score"] - row["headline"]["chance"] <= delta)


class Macros:
    def __init__(self) -> None:
        self.items: dict[str, tuple[str, str]] = {}

    def add(self, name: str, value: str, src: str) -> None:
        if not re.fullmatch(r"nc[A-Za-z]+", name):
            raise ValueError(f"macro name {name!r} is not letters-only")
        if name in self.items:
            raise ValueError(f"duplicate macro {name}")
        self.items[name] = (value, src)

    def render(self) -> str:
        head = ["% GENERATED by scripts/build_paper_assets.py from results/census/census.json, plan.json, the",
                "% committed unit reports, on-disk SHA-256s and installed package metadata. Do not edit by hand:",
                "% scripts/verify_paper.py re-derives every value below independently.", ""]
        body = [f"\\newcommand{{\\{n}}}{{{v}}}% {s}" for n, (v, s) in self.items.items()]
        return "\n".join(head + body) + "\n"


# --------------------------------------------------------------------------------------------- macros
def build_macros(census: dict[str, Any], plan: dict[str, Any], repo: Path) -> Macros:
    M = Macros()
    rows: list[dict[str, Any]] = census["rows"]
    locked = plan["pins"]["locked"]
    delta = float(locked["near_chance_delta"])

    # ---- locked oracle settings (plan.json pins.locked)
    M.add("ncSeed", str(locked["seed"]), "plan.json pins.locked.seed")
    M.add("ncNPermEstimator", str(locked["n_perm_estimator"]), "plan.json pins.locked.n_perm_estimator")
    M.add("ncNPermCheap", tex_int(locked["n_perm_cheap"]), "plan.json pins.locked.n_perm_cheap")
    M.add("ncBootstrapB", tex_int(locked["bootstrap_b"]), "plan.json pins.locked.bootstrap_b")
    M.add("ncCILo", f"{locked['ci'][0]}", "plan.json pins.locked.ci[0]")
    M.add("ncCIHi", f"{locked['ci'][1]}", "plan.json pins.locked.ci[1]")
    M.add("ncNearChanceDelta", f"{delta}", "plan.json pins.locked.near_chance_delta")
    M.add("ncOracleGate", census["oracle"]["gate"].split(":")[-1].strip(), "census.json oracle.gate")

    # ---- counts (plan.json counts, cross-checked against census.json rows)
    counts = plan["counts"]
    audited = [r for r in rows if r["status"] == "AUDITED"]
    skipped = [r for r in rows if r["status"] != "AUDITED"]
    need(counts["rows"] == len(rows) and counts["audited"] == len(audited) and counts["p7_only"] == len(skipped),
         "plan.json counts equal census.json rows")
    need(counts["pooled"] == len(census["pooled_identity_runs"]), "pooled run count")
    M.add("ncNRows", str(counts["rows"]), "plan.json counts.rows")
    M.add("ncNAudited", str(counts["audited"]), "plan.json counts.audited")
    M.add("ncNSkippedRows", str(counts["p7_only"]), "plan.json counts.p7_only")
    M.add("ncNPooledRuns", str(counts["pooled"]), "plan.json counts.pooled")
    M.add("ncNUnits", str(counts["units"]), "plan.json counts.units")
    n_red = sum(r["summary_state"] == "RED" for r in audited)
    need(n_red == len(audited), "every audited row has summary_state RED")
    need(all(r["probes"]["P1"]["state"] == "RED" for r in audited), "P1 RED in every audited row")
    need(len(census["units"]) == counts["units"], "census.json holds every planned unit")
    M.add("ncNAuditedRed", str(n_red), "count(census.json rows[AUDITED].summary_state == RED)")
    fm_audited_models = sorted({model_key(r) for r in audited if is_fm(r)})
    M.add("ncNFmAudited", str(len(fm_audited_models)), "distinct FM labels among AUDITED rows")
    M.add("ncNFmRoster", str(len(census["p7_cards"])), "len(census.json p7_cards)")
    M.add("ncNDatasets", str(len(DATASET_ORDER)), "datasets in census.json rows")
    M.add("ncNSurprising", str(len(census["surprising_cells"])), "len(census.json surprising_cells)")

    # ---- per dataset
    for ds in DATASET_ORDER:
        drows = [r for r in rows if r["dataset_id"] == ds]
        a = next(r for r in drows if r["status"] == "AUDITED")
        T = TAGS[a["tag"]]
        M.add(f"nc{T}Id", tt(ds), "census.json rows[].dataset_id")
        M.add(f"nc{T}Claim", a["claim"], "census.json rows[].claim")
        M.add(f"nc{T}FitScope", a["fit_scope"], "census.json rows[].fit_scope")
        M.add(f"nc{T}NSubjects", str(a["n_subjects"]), "census.json rows[].n_subjects")
        M.add(f"nc{T}NEpochs", tex_int(a["n_epochs"]), "census.json rows[].n_epochs")
        M.add(f"nc{T}Chance", _f(a["headline"]["chance"], 3), "census.json rows[].headline.chance")

        for r in drows:
            E = EST[model_key(r)]
            p = f"nc{T}{E}"
            src = f"census.json rows[unit={r['unit']}]"
            if is_fm(r):
                M.add(p + "PSeven", tex_escape(p7_word(r).removeprefix("P7: ")), src + ".p7")
                M.add(p + "PSevenState", r["p7"]["state"], src + ".p7.state")
            if r["status"] != "AUDITED":
                m = SKIP_RE.match(r["skip_reason"])
                need(m is not None, f"{r['unit']} skip_reason format")
                assert m is not None
                M.add(p + "Status", tex_escape(r["status"]), src + ".status")
                M.add(p + "Missing", m.group(1), src + ".skip_reason")
                M.add(p + "Template", m.group(2), src + ".skip_reason")
                continue
            h, o, g = r["headline"], r["honest"], r["shortcut_tax_pp"]
            for nm, v, ci, nd in (("Headline", h["score"], h["ci"], 3), ("Honest", o["score"], o["ci"], 3),
                                  ("Tax", g["value"], g["ci"], 1)):
                M.add(p + nm, tex_num(_f(v, nd)), f"{src}.{nm.lower()}")
                M.add(p + nm + "Lo", tex_num(_f(ci[0], nd)), f"{src}.{nm.lower()}.ci[0]")
                M.add(p + nm + "Hi", tex_num(_f(ci[1], nd)), f"{src}.{nm.lower()}.ci[1]")
            M.add(p + "TaxState", g["state"], src + ".shortcut_tax_pp.state")
            for pr, w in PROBE_WORD.items():
                M.add(p + w + "State", r["probes"][pr]["state"], f"{src}.probes.{pr}.state")
            M.add(p + "Summary", r["summary_state"], src + ".summary_state")
            p3 = r["p3"]
            if p3["subject_id_accuracy"] is not None:
                M.add(p + "SubjID", _f(p3["subject_id_accuracy"], 3), src + ".p3.subject_id_accuracy")
                M.add(p + "SubjIDChance", _f(p3["subject_id_chance"], 3), src + ".p3.subject_id_chance")
                M.add(p + "Lookup", _f(p3["lookup_accuracy"], 3), src + ".p3.lookup_accuracy")
            for key, nm in (("esfr", "ESFR"), ("esfr_pooled_diagnostic", "ESFRPooled")):
                c = r[key]
                if c["value"] is not None:
                    M.add(p + nm, _f(c["value"], 3), f"{src}.{key}.value")
                    M.add(p + nm + "Lo", _f(c["ci"][0], 3), f"{src}.{key}.ci[0]")
                    M.add(p + nm + "Hi", _f(c["ci"][1], 3), f"{src}.{key}.ci[1]")
            pdg = r["esfr_pooled_diagnostic"]
            if pdg["value"] is not None:
                M.add(p + "PooledSubjID", _f(pdg["fm_subject_id_accuracy"], 3),
                      src + ".esfr_pooled_diagnostic.fm_subject_id_accuracy")
                M.add(p + "PooledSubjIDChance", _f(pdg["chance"], 3), src + ".esfr_pooled_diagnostic.chance")
                M.add(p + "PooledRefSubjID", _f(pdg["ref_subject_id_accuracy"], 3),
                      src + ".esfr_pooled_diagnostic.ref_subject_id_accuracy")

    # ---- D-A aggregates (the four above-chance FMs) and the guardrail facts the prose states
    da = [r for r in rows if r["dataset_id"] == "ds004504" and r["status"] == "AUDITED"]
    da_fm = [r for r in da if is_fm(r)]
    above = [r for r in da_fm if not near_chance(r, delta)]
    below = [r for r in da_fm if near_chance(r, delta)]
    need(len(above) == 4, "D-A has four above-chance FMs")
    need([model_key(r) for r in below] == ["signal-jepa"], "signal-jepa is the only near-chance FM on D-A")
    need(all(r["p3"]["state"] == "RED" for r in above), "P3 RED for the four above-chance D-A FMs")
    need(below[0]["p3"]["state"] == "N/A" and "near chance" in below[0]["probes"]["P3"]["reason"],
         "signal-jepa P3 N/A on D-A under the near-chance guard")
    da_cls = {r["label"]: r for r in da if not is_fm(r)}
    max_fm_tax = max(r["shortcut_tax_pp"]["value"] for r in above)
    need(all(c["shortcut_tax_pp"]["value"] > max_fm_tax for c in da_cls.values()),
         "both classical D-A taxes exceed every above-chance FM tax")
    max_fm_honest = max(r["honest"]["score"] for r in above)
    need(all(c["honest"]["score"] > max_fm_honest for c in da_cls.values()),
         "both classical D-A honest scores exceed every above-chance FM honest score")
    p2_red = sorted(model_key(r) for r in above if r["probes"]["P2"]["state"] == "RED")
    p2_amber = sorted(model_key(r) for r in above if r["probes"]["P2"]["state"] == "AMBER")
    need(p2_red == ["STEEGFormer-base", "eegpt-pretrained"] and p2_amber == ["cbramod-pretrained",
                                                                           "labram-pretrained"],
         "D-A P2: RED for eegpt and STEEGFormer, AMBER for cbramod and labram")

    def rng(name: str, vals: list[float], nd: int, src: str) -> None:
        M.add(name + "Min", tex_num(_f(min(vals), nd)), "min " + src)
        M.add(name + "Max", tex_num(_f(max(vals), nd)), "max " + src)

    M.add("ncDAFmAboveN", str(len(above)), "count D-A FM rows with headline - chance > near_chance_delta")
    rng("ncDAFmHeadline", [r["headline"]["score"] for r in above], 3, "D-A above-chance FM headline.score")
    rng("ncDAFmHonest", [r["honest"]["score"] for r in above], 3, "D-A above-chance FM honest.score")
    rng("ncDAFmTax", [r["shortcut_tax_pp"]["value"] for r in above], 1, "D-A above-chance FM shortcut_tax_pp")
    rng("ncDAFmSubjID", [r["p3"]["subject_id_accuracy"] for r in above], 3,
        "D-A above-chance FM p3.subject_id_accuracy")
    rng("ncDAFmLookup", [r["p3"]["lookup_accuracy"] for r in above], 3, "D-A above-chance FM p3.lookup_accuracy")
    rng("ncDAFmESFR", [r["esfr"]["value"] for r in above], 3, "D-A above-chance FM esfr.value")
    chances = {_f(r["p3"]["subject_id_chance"], 3) for r in above}
    need(len(chances) == 1, "one subject-ID chance on D-A")
    M.add("ncDASubjIDChance", chances.pop(), "D-A FM p3.subject_id_chance")

    # ---- D-B / D-C aggregates
    dbdc = [r for r in rows if r["dataset_id"] != "ds004504" and r["status"] == "AUDITED"]
    dbdc_fm = [r for r in dbdc if is_fm(r)]
    need(all(near_chance(r, delta) for r in dbdc_fm), "every D-B/D-C FM headline is near chance")
    need(all(r["probes"]["P5"]["state"] == "N/A" and r["probes"]["P6"]["state"] == "N/A" for r in dbdc_fm),
         "P5 and P6 are N/A for every D-B/D-C FM row")
    need(all(r["probes"]["P3"]["state"] == "N/A" and r["probes"]["P3"]["reason"] == "labels vary within subject"
             and r["p3"]["subject_id_accuracy"] is None for r in dbdc), "P3 N/A on D-B/D-C, no task subject-ID")
    need(len({r["headline"]["chance"] for r in dbdc}) == 1, "one task chance level on D-B and D-C")
    M.add("ncDBDCFmN", str(len({model_key(r) for r in dbdc_fm})), "distinct D-B/D-C FM labels")
    rng("ncDBDCFmHeadline", [r["headline"]["score"] for r in dbdc_fm], 3, "D-B/D-C FM headline.score")
    rng("ncDBDCFmTax", [r["shortcut_tax_pp"]["value"] for r in dbdc_fm], 1, "D-B/D-C FM shortcut_tax_pp")
    above_models = {model_key(r) for r in above}
    pooled4 = [r for r in dbdc_fm if model_key(r) in above_models]
    need(len(pooled4) == 8, "pooled ESFR for the four FMs on D-B and D-C")
    rng("ncPooledESFR", [r["esfr_pooled_diagnostic"]["value"] for r in pooled4], 3,
        "D-B/D-C esfr_pooled_diagnostic.value, the four D-A above-chance FMs")
    sj = [r for r in rows if r["status"] == "AUDITED" and model_key(r) == "signal-jepa"]
    sj_esfr = [r["esfr"]["value"] if r["dataset_id"] == "ds004504" else r["esfr_pooled_diagnostic"]["value"]
               for r in sj]
    need(len(sj_esfr) == 3, "signal-jepa ESFR on three datasets")
    need(max(sj_esfr) < min(r["esfr_pooled_diagnostic"]["value"] for r in pooled4)
         and max(sj_esfr) < min(r["esfr"]["value"] for r in above), "signal-jepa ESFR below every other FM")
    rng("ncSJESFR", sj_esfr, 3, "signal-jepa esfr (D-A task) / esfr_pooled_diagnostic (D-B, D-C)")
    for r in sj:
        acc = r["p3"]["subject_id_accuracy"] if r["dataset_id"] == "ds004504" else \
            r["esfr_pooled_diagnostic"]["fm_subject_id_accuracy"]
        ch = r["p3"]["subject_id_chance"] if r["dataset_id"] == "ds004504" else r["esfr_pooled_diagnostic"]["chance"]
        need(acc > ch, f"signal-jepa subject-ID accuracy above chance on {r['dataset_id']}")

    # ---- FH1 is not informative: D-A has no P7-RED FM; on D-B/D-C every compared FM is near chance
    fh = census["hypotheses"]
    need(isinstance(fh["FH1"]["ds004504"], dict) and "no P7-RED" in fh["FH1"]["ds004504"]["reason"],
         "FH1 D-A not evaluable")
    M.add("ncReporting", tex_escape(fh["reporting"]), "census.json hypotheses.reporting")
    M.add("ncFHOneNDB", str(len(fh["FH1"]["BNCI2014_001"])), "len(hypotheses.FH1.BNCI2014_001)")
    M.add("ncFHOneNDC", str(len(fh["FH1"]["Lee2019_MI"])), "len(hypotheses.FH1.Lee2019_MI)")
    M.add("ncFHTwoN", str(sum(len(v) for v in fh["FH2"].values())), "sum len(hypotheses.FH2.*)")
    M.add("ncFHThreeN", str(sum(len(v) for v in fh["FH3"].values())), "sum len(hypotheses.FH3.*)")
    M.add("ncFHFourN", str(sum(len(v) for v in fh["FH4"].values())), "sum len(hypotheses.FH4.*)")
    p7_red = sorted((r["tag"], model_key(r)) for r in rows if is_fm(r) and r["p7"]["state"] == "RED")
    need(p7_red == [("D-B", "STEEGFormer-base"), ("D-C", "mirepnet-pretrained"), ("D-C", "signal-jepa")],
         "P7 RED cells: STEEGFormer on D-B, signal-jepa and mirepnet on D-C")

    # ---- Rule 6 parity
    cons = census["consistency"]
    need(all(c["passed"] for c in cons), "Rule 6 passed for every classical unit")
    M.add("ncRuleSixValues", tex_int(sum(c["n_values_compared"] for c in cons)),
          "sum census.json consistency[].n_values_compared")
    M.add("ncRuleSixDiffs", str(sum(c["n_differences"] for c in cons)), "sum census.json consistency[].n_differences")
    M.add("ncRuleSixPassed", str(sum(bool(c["passed"]) for c in cons)), "count census.json consistency[].passed")
    M.add("ncRuleSixUnits", str(len(cons)), "len(census.json consistency)")

    # ---- pins: on-disk SHA-256 of the six v2.0.0 files, cross-checked with census.json/plan.json fields
    disk = {k: sha256(repo / p) for k, p in PINNED.items()}
    need(disk["Packet"] == census["packet_sha256"] == plan["pins"]["packet"]["sha256"], "packet SHA-256")
    need(disk["Plan"] == census["plan_sha256"], "plan SHA-256")
    need(disk["LockFile"] == census["oracle"]["lock_file_sha256"], "LOCK.sha256 SHA-256")
    need(sha256(repo / MANIFEST) == census["manifest_sha256"], "manifest SHA-256")
    for k, v in disk.items():
        M.add(f"ncSha{k}", v, f"sha256({PINNED[k]}) on disk")
        M.add(f"ncSha{k}Short", v[:12], f"sha256({PINNED[k]})[:12]")
    M.add("ncShaManifest", census["manifest_sha256"], "census.json manifest_sha256 (= disk)")
    M.add("ncShaLockedYaml", census["oracle"]["locked_yaml_sha256"], "census.json oracle.locked_yaml_sha256")
    M.add("ncShaOracle", census["oracle"]["oracle_sha256"], "census.json oracle.oracle_sha256")
    for m, c in census["p7_cards"].items():
        E = EST[m]
        M.add(f"ncCard{E}Commit", c["commit_sha"], f"census.json p7_cards.{m}.commit_sha")
        M.add(f"ncCard{E}Readme", c["readme_sha256"], f"census.json p7_cards.{m}.readme_sha256")
    fetched = sorted({c["fetched_utc"][:10] for c in census["p7_cards"].values()})
    need(len(fetched) == 1, "one P7 fetch date")
    M.add("ncCardFetchDate", fetched[0], "census.json p7_cards.*.fetched_utc (date)")

    # ---- versions: installed metadata, cross-checked against the unit reports' provenance
    moabb_v = importlib.metadata.version("moabb")
    rep = json.loads((repo / UNITS / "bnci2014_001/ts-lr/nullcheck-report.json").read_text())
    need(rep["provenance"]["moabb_version"] == moabb_v, "installed moabb equals census report provenance")
    M.add("ncMoabbVersion", moabb_v, "importlib.metadata.version('moabb') == unit report provenance.moabb_version")
    M.add("ncNullcheckVersion", release_version(repo),
          f"__version__ in git show {RELEASE_TAG}:src/eeg_nullcheck/__init__.py (release that ships the census)")
    mne_v = importlib.metadata.version("mne")
    need(rep["provenance"]["mne_version"] == mne_v, "installed mne equals census report provenance")
    M.add("ncMneVersion", mne_v, "importlib.metadata.version('mne') == unit report provenance.mne_version")
    for dist, name in (("scikit-learn", "ncSklearnVersion"), ("pyriemann", "ncPyriemannVersion"),
                       ("mne-bids", "ncMnebidsVersion")):
        M.add(name, importlib.metadata.version(dist), f"importlib.metadata.version('{dist}')")
    req = repo / FM_REQUIREMENTS
    need(sha256(req) == plan["pins"]["repo_files"][str(FM_REQUIREMENTS)], "fm_extract_requirements.txt pin")
    bd = re.search(r"^braindecode==(\S+)$", req.read_text(), re.M)
    need(bd is not None, "braindecode pin present")
    assert bd is not None
    M.add("ncBraindecodeVersion", bd.group(1), "scripts/fm_extract_requirements.txt (pinned in plan.json)")
    return M


# --------------------------------------------------------------------------------------------- tables
def _two(v: str, ci: str) -> str:
    return r"\makecell{" + v + r"\\{\scriptsize " + ci + "}}"


def _cell_ci(v: Any, ci: Any, nd: int) -> str:
    if v is None:
        return "N/A"
    s = _ci(v, ci, nd)
    head, _, rest = s.partition(" ")
    return _two(tex_num(head), "[" + ", ".join(tex_num(x) for x in rest.strip("[]").split(", ")) + "]")


def est_cell(r: dict[str, Any]) -> str:
    """Estimator label; FM repository IDs are split after the organisation so the column stays narrow."""
    if not is_fm(r):
        return tt(r["label"])
    org, name = r["label"].split("/", 1)
    return r"\makecell[l]{" + tt(org + "/") + r"\\" + r"\hspace{0.6em}" + tt(name) + "}"


def p7_cell(r: dict[str, Any]) -> str:
    if not is_fm(r):
        return r"\makecell{N/A\\{\scriptsize (classical)}}"
    p = r["p7"]
    return (r"\makecell{" + str(p["state"]) + r"\\{\scriptsize (" + ", ".join(p["rules"]) + ")}}") if p["rules"] \
        else str(p["state"])


def dataset_table(census: dict[str, Any], ds: str) -> str:
    rows = [r for r in census["rows"] if r["dataset_id"] == ds]
    a = next(r for r in rows if r["status"] == "AUDITED")
    tag = a["tag"]
    pooled = ds != "ds004504"
    notes: dict[str, str] = {}

    def note(text: str) -> str:
        if text not in notes:
            notes[text] = "abcdefghijklmnopqrstuvwxyz"[len(notes)]
        return r"\textsuperscript{" + notes[text] + "}"

    subj_head = r"\makecell{Subject-ID\\acc.\ (pooled)}" if pooled else r"\makecell{Subject-ID\\acc.}"
    esfr_head = r"\makecell{ESFR\\(pooled diag.)}" if pooled else "ESFR"
    L = [r"\begin{table}[p]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
         rf"\caption{{{tag} {tt(ds)}: claim {a['claim']}, fit scope {a['fit_scope']}, {a['n_subjects']} subjects, "
         rf"{tex_int(a['n_epochs'])} epochs. Values copied from \texttt{{census.json}} (95\% CIs in brackets; "
         r"tax = \texttt{shortcut\_tax\_pp}). "
         rf"Headline chance {_f(a['headline']['chance'], 3)}. FM rows are frozen embeddings read out by "
         r"\texttt{StandardScaler} + the locked logistic regression; P7 is written as a word for every FM. "
         + (r"Subject-ID accuracy and ESFR on this dataset come from the pooled P3-only identity runs "
            r"(pooled representation diagnostic, owner Q6); they are never the within-subject headline."
            if pooled else r"Subject-ID accuracy is the P3 subject-ID readout under the user split.") + "}",
         rf"\label{{tab:{tag.lower().replace('-', '')}}}",
         r"\begin{tabular}{@{}llccccc@{}}", r"\toprule",
         r"\multicolumn{7}{@{}l}{\textit{(a) Scores}}\\",
         rf"Estimator & P7 & Headline & Honest & \makecell{{tax, pp\\(P2 gap)}} & {subj_head} & "
         rf"{esfr_head}\\", r"\midrule"]
    for r in rows:
        L.append(f"% row: {r['unit']}")
        p7 = p7_cell(r)
        if r["status"] != "AUDITED":
            m = SKIP_RE.match(r["skip_reason"])
            assert m is not None
            L.append(rf"{est_cell(r)} & {p7} & \multicolumn{{5}}{{l}}{{{tex_escape(r['status'])}: "
                     rf"{m.group(1)} of {m.group(2)} template channels missing"
                     + note(f"Missing template channels: {m.group(3)}. No channel is interpolated (owner Q15).")
                     + r"}\\")
            continue
        g = r["shortcut_tax_pp"]
        if pooled:
            pdg = r["esfr_pooled_diagnostic"]
            subj = (rf"\makecell{{{_f(pdg['fm_subject_id_accuracy'], 3)}\\{{\scriptsize chance "
                    rf"{_f(pdg['chance'], 3)}}}}}" if pdg["value"] is not None else "N/A")
            esfr = _cell_ci(pdg["value"], pdg["ci"], 3) if pdg["value"] is not None else \
                "N/A" + note(r["esfr_pooled_diagnostic"]["reason"])
        else:
            p3 = r["p3"]
            subj = (rf"\makecell{{{_f(p3['subject_id_accuracy'], 3)}\\{{\scriptsize chance "
                    rf"{_f(p3['subject_id_chance'], 3)}}}}}")
            esfr = _cell_ci(r["esfr"]["value"], r["esfr"]["ci"], 3) if r["esfr"]["value"] is not None else \
                "N/A" + note(r["esfr"]["reason"])
        L.append(" & ".join([est_cell(r), p7, _cell_ci(r["headline"]["score"], r["headline"]["ci"], 3),
                             _cell_ci(r["honest"]["score"], r["honest"]["ci"], 3),
                             _cell_ci(g["value"], g["ci"], 1), subj, esfr]) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", "", r"\vspace{0.8em}", "",
          r"\begin{tabular}{@{}lccccccc@{}}", r"\toprule",
          r"\multicolumn{8}{@{}l}{\textit{(b) Locked P1--P6 states and summary\_state (P7 does not change it)}}\\",
          r"Estimator & P1 & P2 & P3 & P4 & P5 & P6 & \makecell{summary\_\\state}\\", r"\midrule"]
    for r in rows:
        L.append(f"% row: {r['unit']}")
        if r["status"] != "AUDITED":
            L.append(rf"{est_cell(r)} & \multicolumn{{7}}{{l}}{{{tex_escape(r['status'])}}}\\")
            continue
        cells = [est_cell(r)]
        for pr in ("P1", "P2", "P3", "P4", "P5", "P6"):
            st = r["probes"][pr]["state"]
            mark = note(f"{pr} {st}: {r['probes'][pr]['reason']}") if st in ("N/A", "SKIPPED") else ""
            if pr == "P3" and r["p3"]["lookup_accuracy"] is not None:
                cells.append(rf"\makecell{{{st}{mark}\\{{\scriptsize lookup {_f(r['p3']['lookup_accuracy'], 3)}}}}}")
            elif pr == "P6" and r["p6"]["families"]:
                fam = r"\\".join(rf"{{\scriptsize {tex_escape(k)} {v['state']}}}"
                                  for k, v in r["p6"]["families"].items())
                cells.append(rf"\makecell{{{st}{mark}\\{fam}}}")
            else:
                cells.append(st + mark)
        cells.append(r["summary_state"])
        L.append(" & ".join(cells) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    if notes:
        L += [r"\par\vspace{0.4em}", r"\begin{minipage}{\linewidth}\scriptsize"]
        L += [rf"\textsuperscript{{{k}}}\,{tex_escape(t)}\par" for t, k in notes.items()]
        L += [r"\end{minipage}"]
    L += [r"\end{table}", ""]
    return "\n".join(L)


def rule6_table(census: dict[str, Any]) -> str:
    cons = census["consistency"]
    L = [r"\begin{table}[tbp]", r"\centering", r"\footnotesize",
         r"\caption{Rule 6 (classical parity, packet \S6 rule 6): each census \texttt{ts-lr}/\texttt{psd-lr} unit "
         r"report compared field by field with its v1.0 demo report (\texttt{census.json} \texttt{consistency}).}",
         r"\label{tab:rule6}", r"\begin{tabular}{@{}lcrrl@{}}", r"\toprule",
         r"Unit & Passed & Values compared & Differences & v1.0 report SHA-256 (first 12)\\", r"\midrule"]
    for c in cons:
        L.append(f"% rule6: {c['unit']}")
        L.append(rf"{tt(c['unit'])} & {'yes' if c['passed'] else 'no'} & {tex_int(c['n_values_compared'])} & "
                 rf"{c['n_differences']} & \texttt{{{c['v1_sha256'][:12]}}}\\")
    L += [r"\midrule", "% rule6: total",
          rf"Total ({len(cons)} units) & {sum(bool(c['passed']) for c in cons)}/{len(cons)} & "
          rf"{tex_int(sum(c['n_values_compared'] for c in cons))} & {sum(c['n_differences'] for c in cons)} & \\",
          r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(L)


def _side(s: dict[str, Any]) -> tuple[str, str]:
    name = rf"{tt(s.get('label', ''))} {s.get('tag', '')}"
    val = (_cell_ci(s["value"], s["ci"], 1) if s["value"] is not None
           else "N/A (" + tex_escape(str(s["reason"])) + ")")
    return name, val


def _pair_row(p: dict[str, Any]) -> str:
    an, av = _side(p["a"])
    bn, bv = _side(p["b"])
    d = p["difference_of_point_estimates"]
    return f"{an} & {av} & {bn} & {bv} & {tex_num(_f(d, 1)) if d is not None else 'N/A'}" + r"\\"


def fh_tables(census: dict[str, Any]) -> str:
    h = census["hypotheses"]
    tags = {r["dataset_id"]: r["tag"] for r in census["rows"]}
    head = [r"\begin{tabular}{@{}lclcr@{}}", r"\toprule", r"A & A value [CI] & B & B value [CI] & A $-$ B (pp)\\",
            r"\midrule"]
    L = [r"\begin{table}[p]", r"\centering", r"\footnotesize",
         r"\caption{FH1 and FH3: \texttt{shortcut\_tax\_pp} (pp), values only (owner decision S2 = (a)). Each cell "
         r"is a point estimate with its own locked CI; the last column is the difference of point estimates. No "
         r"significance statement is made. FH3 is confounded by design (datasets differ in claim, paradigm and "
         r"size) and is descriptive only.}", r"\label{tab:fh13}",
         r"\textit{FH1: P7-RED vs P7-GREEN FMs on the same dataset (A = RED, B = GREEN)}\par\smallskip", *head]
    for ds, v in h["FH1"].items():
        L.append(f"% FH1: {ds}")
        if isinstance(v, dict):
            L.append(rf"\multicolumn{{5}}{{@{{}}l}}{{{tags[ds]}: {tex_escape(v['reason'])}}}\\")
        else:
            L += [_pair_row(p) for p in v]
    L += [r"\bottomrule", r"\end{tabular}", "", r"\vspace{1em}",
          r"\textit{FH3: one FM, its P7-RED dataset (A) vs its other datasets (B)}\par\smallskip", *head]
    for m, v in h["FH3"].items():
        L.append(f"% FH3: {m}")
        L += [_pair_row(p) for p in v]
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", "",
          r"\begin{table}[p]", r"\centering", r"\footnotesize",
          r"\caption{FH2: \texttt{shortcut\_tax\_pp} (pp) of each audited FM (A) vs the classical decoders (B) on "
          r"the same dataset, values only (owner decision S2 = (a)).}", r"\label{tab:fh2}", *head]
    for i, ds in enumerate(DATASET_ORDER):
        if i:
            L.append(r"\midrule")
        L.append(f"% FH2: {ds}")
        L += [_pair_row(p) for p in h["FH2"][ds]]
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", "",
          r"\begin{table}[tbp]", r"\centering", r"\footnotesize",
          r"\caption{FH4: ESFR [paired subject-bootstrap CI]. D-A from the task reports; D-B and D-C from the "
          r"pooled P3-only diagnostic (owner Q6), reported separately and never merged with D-A. Context only: no "
          r"threshold and no verdict (owner Q7).}", r"\label{tab:fh4}",
          r"\begin{tabular}{@{}lccc@{}}", r"\toprule", r"FM & D-A (task) & D-B (pooled diag.) & D-C (pooled diag.)\\",
          r"\midrule"]
    for m, cells in h["FH4"].items():
        L.append(f"% FH4: {m}")
        vals = [_cell_ci(c["value"], c["ci"], 3) if c["value"] is not None
                else "N/A (" + tex_escape(str(c["reason"])) + ")" for c in cells]
        L.append(" & ".join([tt("braindecode/" + m), *vals]) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(L)


def build_tables(census: dict[str, Any]) -> str:
    parts = ["% GENERATED by scripts/build_paper_assets.py from results/census/census.json. Do not edit by hand.",
             "% Each data row is preceded by a '% row: <unit>' (or '% rule6:', '% FHn:') comment that",
             "% scripts/verify_paper.py uses.", ""]
    parts += [dataset_table(census, ds) for ds in DATASET_ORDER]
    parts += [rule6_table(census), fh_tables(census)]
    return "\n".join(parts)


# --------------------------------------------------------------------------------------------- figures
def _short(label: str) -> str:
    return label.removeprefix("braindecode/")


def fig_shortcut_tax(census: dict[str, Any], path: Path) -> None:
    rows_all: list[dict[str, Any]] = census["rows"]
    with mpl.rc_context(FIG_STYLE):
        fig = Figure(figsize=(6.6, 8.4), layout="constrained")
        fig.get_layout_engine().set(h_pad=0.08, w_pad=0.08, hspace=0.06)  # type: ignore[call-arg, union-attr]
        axes = fig.subplots(3, 1, sharex=True)
        vals = [v for r in rows_all if r["status"] == "AUDITED" for v in r["shortcut_tax_pp"]["ci"]]
        lo, hi = min(vals), max(vals)
        pad = 0.06 * (hi - lo)
        for ax, ds in zip(axes, DATASET_ORDER, strict=True):
            rows = [r for r in rows_all if r["dataset_id"] == ds]
            a = next(r for r in rows if r["status"] == "AUDITED")
            ys = list(range(len(rows)))[::-1]
            ax.axvline(0, color=MUTED, lw=0.7, zorder=1)
            ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
            for y, r in zip(ys, rows, strict=True):
                p7 = p7_word(r)
                if r["status"] != "AUDITED":
                    m = SKIP_RE.match(r["skip_reason"])
                    assert m is not None
                    ax.text(lo - pad + 0.3, y, f"{r['status']}: {m.group(1)}/{m.group(2)} template\n"
                            "channels missing; not audited", va="center", ha="left", fontsize=6.5, color=MUTED,
                            style="italic", linespacing=1.1)
                    ax.text(1.01, y, p7, transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=6.8)
                    continue
                g = r["shortcut_tax_pp"]
                fm = is_fm(r)
                col = FM_C if fm else CLASSICAL_C
                mk = P7_MARKER[r["p7"]["state"]] if fm else "s"
                ax.plot(g["ci"], [y, y], color=col, lw=1.6, solid_capstyle="round", zorder=2)
                ax.plot([g["value"]], [y], mk, color=col, ms=6.5, mec="white", mew=0.9, zorder=3)
                ax.text(1.01, y, f"{p7}   |   P2 {g['state']}  {_f(g['value'], 1)} [{_f(g['ci'][0], 1)}, "
                        f"{_f(g['ci'][1], 1)}]", transform=ax.get_yaxis_transform(), va="center", ha="left",
                        fontsize=6.8)
            ax.set_yticks(ys, [r["label"] for r in rows])
            ax.set_ylim(-0.7, len(rows) - 0.3)
            ax.tick_params(axis="y", length=0)
            ax.set_title(f"{a['tag']}  {ds}  (claim {a['claim']}, {a['n_subjects']} subjects)", loc="left",
                         fontweight="bold")
        axes[-1].set_xlim(lo - pad, hi + pad)
        axes[-1].set_xlabel("shortcut_tax_pp = naive headline \N{MINUS SIGN} honest score (percentage points), "
                            "with paired 95% CI")
        handles = [Line2D([], [], marker="s", color=CLASSICAL_C, mec="white", ms=6.5, lw=1.6,
                          label="classical decoder (no pretraining)")]
        handles += [Line2D([], [], marker=P7_MARKER[s], color=FM_C, mec="white", ms=6.5, lw=1.6,
                           label=f"frozen FM, P7 {s}") for s in ("GREEN", "AMBER", "RED")]
        fig.legend(handles=handles, loc="outside upper center", ncol=4, frameon=False)
        fig.savefig(path, format="pdf", metadata=PDF_META, bbox_inches="tight", pad_inches=0.15)


def _spread(ys: list[float], gap: float, lo: float, hi: float) -> list[float]:
    """Label positions: the points' y values, pushed apart to at least `gap`, kept inside [lo, hi]."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    pos = [0.0] * len(ys)
    last = lo - gap
    for i in order:
        pos[i] = max(ys[i], last + gap)
        last = pos[i]
    over = last - hi
    if over > 0:
        for i in order:
            pos[i] -= over
    return pos


def fig_esfr_vs_task(census: dict[str, Any], plan: dict[str, Any], path: Path) -> None:
    delta = float(plan["pins"]["locked"]["near_chance_delta"])
    rows_all: list[dict[str, Any]] = census["rows"]
    with mpl.rc_context(FIG_STYLE):
        fig = Figure(figsize=(6.6, 8.0), layout="constrained")
        fig.get_layout_engine().set(h_pad=0.08, w_pad=0.08, hspace=0.07)  # type: ignore[call-arg, union-attr]
        axes = fig.subplots(3, 1, sharex=True, sharey=True)
        for ax, ds in zip(axes, DATASET_ORDER, strict=True):
            rows = [r for r in rows_all if r["dataset_id"] == ds and is_fm(r)]
            aud = [r for r in rows if r["status"] == "AUDITED"]
            key = "esfr" if ds == "ds004504" else "esfr_pooled_diagnostic"
            chance = aud[0]["headline"]["chance"]
            ax.axvspan(chance, chance + delta, color="#f0f0f0", zorder=0, lw=0)
            ax.axvline(chance, color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=1)
            for yref, txt in ((1.0, "log-PSD reference (ESFR = 1)"), (0.0, "subject-ID at chance (ESFR = 0)")):
                ax.axhline(yref, color=MUTED, lw=0.6, zorder=1)
                ax.text(0.995, yref + (0.015 if yref else -0.015), txt, transform=ax.get_yaxis_transform(),
                        ha="right", va="bottom" if yref else "top", fontsize=6.5, color=MUTED)
            guard = f"near-chance guard\n(headline \N{MINUS SIGN} chance \N{LESS-THAN OR EQUAL TO} {delta})"
            ax.text(chance + delta / 2, 1.07, guard, ha="center", va="bottom", fontsize=6.3, color=MUTED)
            xs = [r["headline"]["score"] for r in aud]
            ys = [r[key]["value"] for r in aud]
            labs = _spread(ys, 0.105, 0.04, 0.93)
            column = max(xs) - min(xs) < 0.1          # clustered points: one label column, so leaders never cross
            for r, x, y, ly in zip(aud, xs, ys, labs, strict=True):
                c = r[key]
                ax.plot([x, x], c["ci"], color=FM_C, lw=1.4, zorder=2)
                ax.plot([x], [y], P7_MARKER[r["p7"]["state"]], color=FM_C, ms=6.5, mec="white", mew=0.9, zorder=3)
                lx = max(xs) + 0.04 if column else x + 0.018
                ax.annotate(f"{_short(r['label'])}  ({p7_word(r)})  {_f(y, 3)}", xy=(x, y), xytext=(lx, ly),
                            fontsize=6.8, va="center", ha="left",
                            arrowprops={"arrowstyle": "-", "color": "#9a9a9a", "lw": 0.5, "shrinkA": 0,
                                        "shrinkB": 3, "relpos": (0.0, 0.5)})
            for r in rows:
                if r["status"] != "AUDITED":
                    m = SKIP_RE.match(r["skip_reason"])
                    assert m is not None
                    ax.text(0.995, 0.33, f"{_short(r['label'])} ({p7_word(r)}): {r['status']},\n"
                            f"{m.group(1)}/{m.group(2)} template channels missing; not plotted",
                            transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=6.5, color=MUTED,
                            style="italic", linespacing=1.1)
            src = "task P3 under the user split" if ds == "ds004504" else \
                "pooled P3-only identity run (diagnostic, owner Q6)"
            ax.set_title(f"{aud[0]['tag']}  {ds}: ESFR from the {src}", loc="left", fontweight="bold")
            ax.set_ylabel("ESFR [95% CI]")
            ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
        axes[0].set_ylim(-0.12, 1.22)
        axes[-1].set_xlim(0.46, 1.0)
        axes[-1].set_xlabel("task headline (balanced accuracy, naive user split); dashed line = chance")
        handles = [Line2D([], [], marker=P7_MARKER[s], color=FM_C, mec="white", ms=6.5, lw=0,
                          label=f"frozen FM, P7 {s}") for s in ("GREEN", "AMBER", "RED")]
        fig.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False)
        fig.savefig(path, format="pdf", metadata=PDF_META, bbox_inches="tight", pad_inches=0.15)


# --------------------------------------------------------------------------------------------- main
def build(out: Path, repo: Path = REPO) -> dict[str, Path]:
    census = json.loads((repo / CENSUS).read_text())
    plan = json.loads((repo / PLAN).read_text())
    out.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    steps: dict[str, Callable[[Path], object]] = {
        "macros.tex": lambda p: p.write_text(build_macros(census, plan, repo).render()),
        "tables.tex": lambda p: p.write_text(build_tables(census)),
        "fig1_shortcut_tax.pdf": lambda p: fig_shortcut_tax(census, p),
        "fig2_esfr_vs_task.pdf": lambda p: fig_esfr_vs_task(census, plan, p),
    }
    for name, step in steps.items():
        step(out / name)
        written[name] = out / name
    return written


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=REPO / "paper/generated")
    args = ap.parse_args()
    for name, p in build(args.out).items():
        print(f"{sha256(p)}  {p.relative_to(REPO) if p.is_relative_to(REPO) else p}  ({name})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
