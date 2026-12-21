"""Verify the NC-V2-001 preprint (paper/) against the committed census, independently of the build script.

    .venv/bin/python scripts/verify_paper.py                      # exit 0 only if every check passes
    .venv/bin/python scripts/verify_paper.py --tex-log main.log   # also audit a TeX log (undefined refs, overfull)

What is checked (nothing is computed beyond copying, counting, min/max and SHA-256):
1. Pins: the six v2.0.0 files (signed packet, eval/LOCK.sha256, plan.json, census.json, census.md, census.svg) are
   byte-identical to tag v2.0.0 (via `git show`), and census.json's own pin fields agree with the disk.
2. Sources: census.json rows agree with the committed unit reports (headline, honest, gap, P3 subject-ID, pooled
   identity runs, report SHA-256s), and each formatted row value appears in census.md.
3. Macros: every macro in paper/generated/macros.tex is re-derived here from census.json / plan.json / disk / package
   metadata with this script's own code; missing, extra or different values fail.
4. Tables: every data row of paper/generated/tables.tex carries the expected numbers and states, in order.
5. Reproducibility: scripts/build_paper_assets.py re-run into a temporary directory gives byte-identical files.
6. Text: main.tex uses only defined macros, types no census number or hash, carries the census non-claims and the
   AI-assistance disclosure verbatim, keeps the pre-registration guardrails, avoids promotional and significance
   wording, and has no "% VERIFY_CITE:" marker. Markers in references.bib are listed for manual lookup.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import re
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
PAPER = REPO / "paper"
GEN = PAPER / "generated"
CENSUS = REPO / "results/census/census.json"
PLAN = REPO / "results/census/plan.json"
UNITS = REPO / "results/census/units"
TAG = "v2.0.0"
PINNED = ["docs/V2_PREREG_PACKET.md", "eval/LOCK.sha256", "results/census/plan.json", "results/census/census.json",
          "results/census/census.md", "results/census/census.svg"]
DS_TAG = {"ds004504": "DA", "BNCI2014_001": "DB", "Lee2019_MI": "DC"}
DS_DIR = {"ds004504": "ds004504", "BNCI2014_001": "bnci2014_001", "Lee2019_MI": "lee2019_mi"}
MODEL_WORD = {"ts-lr": "Tslr", "psd-lr": "Psdlr", "cbramod-pretrained": "Cbramod", "eegpt-pretrained": "Eegpt",
              "labram-pretrained": "Labram", "STEEGFormer-base": "Steegformer", "signal-jepa": "Signaljepa",
              "mirepnet-pretrained": "Mirepnet"}
PROBE_WORD = {"P1": "One", "P2": "Two", "P3": "Three", "P4": "Four", "P5": "Five", "P6": "Six"}
STATE_RE = re.compile(r"\b(RED|AMBER|GREEN|N/A|SKIPPED)\b")
DEC_RE = re.compile(r"(?<![\w.])-?\d+\.\d+(?![\w.])")
BANNED = ["significan", "groundbreaking", "unprecedented", "remarkable", "breakthrough", "state-of-the-art",
          "state of the art", "novel ", "first to", "outperform", "dramatic", "striking", "revolution", "superior",
          "cutting-edge", "best-in-class", "game-chang"]
NEGATED = ["no significance statement", "test or significance wording is attached"]  # the S2 rule itself
REQUIRED_PHRASES = [
    r"\emph{values only}", "S2 = (a)", "FH1 is not informative", "does not show an absence of shortcuts",
    r"\input{generated/tables.tex}", "SKIPPED (channel map)", "No channel is interpolated",
    "far below the log-PSD reference", "is above chance on every dataset", "near-chance guard",
    "never the within-subject headline", "evaluates, names or scores no", "FH3 is confounded by design",
]


class Report:
    def __init__(self) -> None:
        self.failures: list[str] = []
        self.passed = 0

    def check(self, ok: bool, what: str) -> None:
        if ok:
            self.passed += 1
        else:
            self.failures.append(what)


# --------------------------------------------------------------------------------------------- helpers
def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fx(v: float, nd: int) -> str:
    return format(float(v), f".{nd}f")


def grp(n: int) -> str:
    return format(int(n), ",")


def key_of(label: str) -> str:
    return label.split("/", 1)[1] if "/" in label else label


def norm_tex(s: str) -> str:
    """LaTeX text as plain text: the inverse of the escapes the build script and main.tex use."""
    s = re.sub(r"\\ensuremath\{-\}", "-", s)
    s = s.replace("{,}", ",")
    for _ in range(3):
        s = re.sub(r"\\(?:texttt|nolinkurl|emph|textit|textbf)\{([^{}]*)\}", r"\1", s)
    s = s.replace(r"\_", "_").replace(r"\%", "%").replace(r"\&", "&").replace(r"\#", "#")
    s = s.replace(r"\S{}", "§").replace(r"\S", "§").replace("``", '"').replace("''", '"')
    s = s.replace("$>$", ">").replace(r"\ensuremath{>}", ">").replace(r"\ensuremath{<}", "<")
    s = s.replace("~", " ")
    return re.sub(r"\s+", " ", s).strip()


def strip_comments(tex: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in tex.splitlines())


def decimals(text: str) -> list[str]:
    return DEC_RE.findall(norm_tex(text))


# --------------------------------------------------------------------------------------------- 1. pins
def check_pins(R: Report, census: dict[str, Any], plan: dict[str, Any]) -> dict[str, str]:
    disk: dict[str, str] = {}
    for rel in PINNED:
        data = (REPO / rel).read_bytes()
        tagged = subprocess.run(["git", "-C", str(REPO), "show", f"{TAG}:{rel}"], capture_output=True, check=True)
        disk[rel] = sha(data)
        R.check(tagged.stdout == data, f"pin: {rel} differs from {TAG}")
    R.check(disk["docs/V2_PREREG_PACKET.md"] == census["packet_sha256"], "pin: packet vs census.json packet_sha256")
    R.check(disk["results/census/plan.json"] == census["plan_sha256"], "pin: plan vs census.json plan_sha256")
    R.check(disk["eval/LOCK.sha256"] == census["oracle"]["lock_file_sha256"], "pin: LOCK vs census.json oracle")
    R.check(sha((REPO / "docs/V2_PREREG_MANIFEST.json").read_bytes()) == census["manifest_sha256"], "pin: manifest")
    R.check(plan["pins"]["packet"]["sha256"] == census["packet_sha256"], "pin: plan packet sha")
    return disk


# --------------------------------------------------------------------------------------------- 2. sources
def check_sources(R: Report, census: dict[str, Any]) -> None:
    md = (REPO / "results/census/census.md").read_text()
    for r in census["rows"]:
        if r["status"] != "AUDITED":
            R.check(f"{r['status']}: {r['skip_reason']}" in md, f"census.md lacks skip row {r['unit']}")
            continue
        path = UNITS / r["unit"] / "nullcheck-report.json"
        raw = path.read_bytes()
        rep = json.loads(raw)
        R.check(sha(raw) == r["provenance"]["report_sha256"], f"report sha {r['unit']}")
        R.check(rep["headline"]["score"] == r["headline"]["score"], f"headline {r['unit']}")
        R.check(rep["honest"]["honest"] == r["honest"]["score"], f"honest {r['unit']}")
        R.check(rep["honest"]["gap_pp"] == r["shortcut_tax_pp"]["value"], f"gap_pp {r['unit']}")
        m3 = rep["probes"]["P3"]["metrics"]
        if r["p3"]["subject_id_accuracy"] is not None:
            R.check(m3.get("subject_id_accuracy") == r["p3"]["subject_id_accuracy"], f"P3 subject-ID {r['unit']}")
        h = r["headline"]
        R.check(f"{fx(h['score'], 3)} [{fx(h['ci'][0], 3)}, {fx(h['ci'][1], 3)}]" in md,
                f"census.md headline {r['unit']}")
        g = r["shortcut_tax_pp"]
        R.check(f"{fx(g['value'], 1)} [{fx(g['ci'][0], 1)}, {fx(g['ci'][1], 1)}] ({g['state']})" in md,
                f"census.md tax {r['unit']}")
    for p in census["pooled_identity_runs"]:
        raw = (UNITS / p["unit"] / "nullcheck-report.json").read_bytes()
        R.check(sha(raw) == p["report_sha256"], f"pooled report sha {p['unit']}")
        m3 = json.loads(raw)["probes"]["P3"]["metrics"]
        if p["estimator_id"].startswith("fm:"):
            row = next(r for r in census["rows"] if r["dataset_id"] == p["dataset_id"]
                       and r["estimator_id"] == p["estimator_id"])
            pd = row["esfr_pooled_diagnostic"]
            R.check(m3["subject_id_accuracy"] == pd["fm_subject_id_accuracy"], f"pooled subject-ID {p['unit']}")
            R.check(m3["subject_id_chance"] == pd["chance"], f"pooled chance {p['unit']}")
    total = sum(c["n_values_compared"] for c in census["consistency"])
    R.check(all(c["passed"] and c["n_differences"] == 0 for c in census["consistency"]), "Rule 6 all passed")
    R.check(total > 0, "Rule 6 compared values")


# --------------------------------------------------------------------------------------------- 3. macros
def expected_macros(census: dict[str, Any], plan: dict[str, Any], disk: dict[str, str]) -> dict[str, str]:
    E: dict[str, str] = {}
    lk = plan["pins"]["locked"]
    delta = lk["near_chance_delta"]
    E |= {"ncSeed": str(lk["seed"]), "ncNPermEstimator": str(lk["n_perm_estimator"]),
          "ncNPermCheap": grp(lk["n_perm_cheap"]), "ncBootstrapB": grp(lk["bootstrap_b"]),
          "ncCILo": str(lk["ci"][0]), "ncCIHi": str(lk["ci"][1]), "ncNearChanceDelta": str(delta),
          "ncOracleGate": census["oracle"]["gate"].rsplit(":", 1)[1].strip()}
    rows = census["rows"]
    aud = [r for r in rows if r["status"] == "AUDITED"]
    c = plan["counts"]
    E |= {"ncNRows": str(c["rows"]), "ncNAudited": str(c["audited"]), "ncNSkippedRows": str(c["p7_only"]),
          "ncNPooledRuns": str(c["pooled"]), "ncNUnits": str(c["units"]),
          "ncNAuditedRed": str(sum(r["summary_state"] == "RED" for r in aud)),
          "ncNFmAudited": str(len({r["label"] for r in aud if r["kind"] == "fm"})),
          "ncNFmRoster": str(len(census["p7_cards"])), "ncNDatasets": str(len({r["dataset_id"] for r in rows})),
          "ncNSurprising": str(len(census["surprising_cells"]))}
    for ds, T in DS_TAG.items():
        dr = [r for r in rows if r["dataset_id"] == ds]
        a = next(r for r in dr if r["status"] == "AUDITED")
        E |= {f"nc{T}Id": ds, f"nc{T}Claim": a["claim"], f"nc{T}FitScope": a["fit_scope"],
              f"nc{T}NSubjects": str(a["n_subjects"]), f"nc{T}NEpochs": grp(a["n_epochs"]),
              f"nc{T}Chance": fx(a["headline"]["chance"], 3)}
        for r in dr:
            p = f"nc{T}{MODEL_WORD[key_of(r['label'])]}"
            if r["label"].startswith("braindecode/"):
                rules = r["p7"]["rules"]
                E[p + "PSeven"] = r["p7"]["state"] + (f" ({', '.join(rules)})" if rules else "")
                E[p + "PSevenState"] = r["p7"]["state"]
            if r["status"] != "AUDITED":
                n_miss, n_tmpl = re.match(r"(\d+) of (\d+) ", r["skip_reason"]).groups()  # type: ignore[union-attr]
                E |= {p + "Status": r["status"], p + "Missing": n_miss, p + "Template": n_tmpl}
                continue
            for nm, blk, vkey, nd in (("Headline", "headline", "score", 3), ("Honest", "honest", "score", 3),
                                      ("Tax", "shortcut_tax_pp", "value", 1)):
                E[p + nm] = fx(r[blk][vkey], nd)
                E[p + nm + "Lo"] = fx(r[blk]["ci"][0], nd)
                E[p + nm + "Hi"] = fx(r[blk]["ci"][1], nd)
            E[p + "TaxState"] = r["shortcut_tax_pp"]["state"]
            for pr, w in PROBE_WORD.items():
                E[f"{p}P{w}State"] = r["probes"][pr]["state"]
            E[p + "Summary"] = r["summary_state"]
            if r["p3"]["subject_id_accuracy"] is not None:
                E[p + "SubjID"] = fx(r["p3"]["subject_id_accuracy"], 3)
                E[p + "SubjIDChance"] = fx(r["p3"]["subject_id_chance"], 3)
                E[p + "Lookup"] = fx(r["p3"]["lookup_accuracy"], 3)
            for k, nm in (("esfr", "ESFR"), ("esfr_pooled_diagnostic", "ESFRPooled")):
                if r[k]["value"] is not None:
                    E[p + nm] = fx(r[k]["value"], 3)
                    E[p + nm + "Lo"] = fx(r[k]["ci"][0], 3)
                    E[p + nm + "Hi"] = fx(r[k]["ci"][1], 3)
            pd = r["esfr_pooled_diagnostic"]
            if pd["value"] is not None:
                E[p + "PooledSubjID"] = fx(pd["fm_subject_id_accuracy"], 3)
                E[p + "PooledSubjIDChance"] = fx(pd["chance"], 3)
                E[p + "PooledRefSubjID"] = fx(pd["ref_subject_id_accuracy"], 3)

    def span(name: str, vals: Iterable[float], nd: int) -> None:
        v = list(vals)
        E[name + "Min"], E[name + "Max"] = fx(min(v), nd), fx(max(v), nd)

    da_fm = [r for r in aud if r["dataset_id"] == "ds004504" and r["kind"] == "fm"]
    up = [r for r in da_fm if r["headline"]["score"] - r["headline"]["chance"] > delta]
    E["ncDAFmAboveN"] = str(len(up))
    span("ncDAFmHeadline", (r["headline"]["score"] for r in up), 3)
    span("ncDAFmHonest", (r["honest"]["score"] for r in up), 3)
    span("ncDAFmTax", (r["shortcut_tax_pp"]["value"] for r in up), 1)
    span("ncDAFmSubjID", (r["p3"]["subject_id_accuracy"] for r in up), 3)
    span("ncDAFmLookup", (r["p3"]["lookup_accuracy"] for r in up), 3)
    span("ncDAFmESFR", (r["esfr"]["value"] for r in up), 3)
    E["ncDASubjIDChance"] = fx(up[0]["p3"]["subject_id_chance"], 3)
    bc = [r for r in aud if r["dataset_id"] != "ds004504" and r["kind"] == "fm"]
    E["ncDBDCFmN"] = str(len({r["label"] for r in bc}))
    span("ncDBDCFmHeadline", (r["headline"]["score"] for r in bc), 3)
    span("ncDBDCFmTax", (r["shortcut_tax_pp"]["value"] for r in bc), 1)
    up_labels = {r["label"] for r in up}
    span("ncPooledESFR", (r["esfr_pooled_diagnostic"]["value"] for r in bc if r["label"] in up_labels), 3)
    sj = [r for r in aud if r["label"] == "braindecode/signal-jepa"]
    span("ncSJESFR", ((r["esfr"] if r["dataset_id"] == "ds004504" else r["esfr_pooled_diagnostic"])["value"]
                      for r in sj), 3)
    h = census["hypotheses"]
    E |= {"ncReporting": h["reporting"], "ncFHOneNDB": str(len(h["FH1"]["BNCI2014_001"])),
          "ncFHOneNDC": str(len(h["FH1"]["Lee2019_MI"])),
          "ncFHTwoN": str(sum(map(len, h["FH2"].values()))), "ncFHThreeN": str(sum(map(len, h["FH3"].values()))),
          "ncFHFourN": str(sum(map(len, h["FH4"].values())))}
    cons = census["consistency"]
    E |= {"ncRuleSixValues": grp(sum(x["n_values_compared"] for x in cons)),
          "ncRuleSixDiffs": str(sum(x["n_differences"] for x in cons)),
          "ncRuleSixPassed": str(sum(1 for x in cons if x["passed"])), "ncRuleSixUnits": str(len(cons))}
    names = {"docs/V2_PREREG_PACKET.md": "Packet", "eval/LOCK.sha256": "LockFile", "results/census/plan.json": "Plan",
             "results/census/census.json": "CensusJson", "results/census/census.md": "CensusMd",
             "results/census/census.svg": "CensusSvg"}
    for rel, nm in names.items():
        E[f"ncSha{nm}"], E[f"ncSha{nm}Short"] = disk[rel], disk[rel][:12]
    E |= {"ncShaManifest": census["manifest_sha256"], "ncShaLockedYaml": census["oracle"]["locked_yaml_sha256"],
          "ncShaOracle": census["oracle"]["oracle_sha256"]}
    for m, card in census["p7_cards"].items():
        E[f"ncCard{MODEL_WORD[m]}Commit"] = card["commit_sha"]
        E[f"ncCard{MODEL_WORD[m]}Readme"] = card["readme_sha256"]
    E["ncCardFetchDate"] = next(iter(census["p7_cards"].values()))["fetched_utc"][:10]
    # release version from the tag's pyproject.toml (build_paper_assets reads the tag's __init__.py instead)
    tag_pyproject = subprocess.run(["git", "-C", str(REPO), "show", f"{TAG}:pyproject.toml"], capture_output=True,
                                   text=True, check=True).stdout
    E["ncNullcheckVersion"] = re.search(r'^version = "([^"]+)"$', tag_pyproject, re.M).group(1)  # type: ignore[union-attr]
    for dist, nm in (("moabb", "Moabb"), ("mne", "Mne"), ("scikit-learn", "Sklearn"), ("pyriemann", "Pyriemann"),
                     ("mne-bids", "Mnebids")):
        E[f"nc{nm}Version"] = importlib.metadata.version(dist)
    req = (REPO / "scripts/fm_extract_requirements.txt").read_text()
    E["ncBraindecodeVersion"] = re.search(r"^braindecode==(\S+)$", req, re.M).group(1)  # type: ignore[union-attr]
    return E


def parse_macros(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for ln in text.splitlines():
        m = re.match(r"^\\newcommand\{\\(nc[A-Za-z]+)\}\{(.*)\}% .*$", ln)
        if m:
            out[m.group(1)] = norm_tex(m.group(2))
    return out


def check_macros(R: Report, got: dict[str, str], want: dict[str, str]) -> None:
    for k in sorted(set(want) - set(got)):
        R.check(False, f"macro missing: {k}")
    for k in sorted(set(got) - set(want)):
        R.check(False, f"macro not derivable here (extra): {k}")
    for k in sorted(set(got) & set(want)):
        R.check(got[k] == want[k], f"macro {k}: file {got[k]!r} != expected {want[k]!r}")


# --------------------------------------------------------------------------------------------- 4. tables
def row_blocks(tex: str) -> dict[str, list[str]]:
    """'% row: unit' / '% FH..: key' marker -> the data lines that follow it (one list entry per occurrence)."""
    out: dict[str, list[str]] = {}
    lines = tex.splitlines()
    for i, ln in enumerate(lines):
        m = re.match(r"^% (row|rule6|FH\d): (.+)$", ln)
        if not m:
            continue
        body = []
        for nxt in lines[i + 1:]:
            if nxt.startswith("%") or not nxt.rstrip().endswith("\\\\"):
                break
            body.append(nxt)
        out.setdefault(f"{m.group(1)}:{m.group(2)}", []).append("\n".join(body))
    return out


def ci3(v: float, ci: list[float], nd: int) -> list[str]:
    return [fx(v, nd), fx(ci[0], nd), fx(ci[1], nd)]


def check_tables(R: Report, tex: str, census: dict[str, Any]) -> None:
    B = row_blocks(tex)
    R.check("et al" not in tex and r"\cite" not in tex, "tables name or cite a paper")
    for r in census["rows"]:
        blocks = B.get(f"row:{r['unit']}", [])
        R.check(len(blocks) == 2, f"table: {r['unit']} expected in panels (a) and (b), found {len(blocks)}")
        if len(blocks) != 2:
            continue
        a, b = blocks
        if r["status"] != "AUDITED":
            n_miss, n_tmpl = re.match(r"(\d+) of (\d+) ", r["skip_reason"]).groups()  # type: ignore[union-attr]
            R.check(f"{n_miss} of {n_tmpl} template channels missing" in a and r["status"] in a,
                    f"table skip row {r['unit']}")
            R.check(r["status"] in b, f"table skip row (b) {r['unit']}")
            continue
        want = ci3(r["headline"]["score"], r["headline"]["ci"], 3) + ci3(r["honest"]["score"], r["honest"]["ci"], 3)
        want += ci3(r["shortcut_tax_pp"]["value"], r["shortcut_tax_pp"]["ci"], 1)
        if r["dataset_id"] == "ds004504":
            want += [fx(r["p3"]["subject_id_accuracy"], 3), fx(r["p3"]["subject_id_chance"], 3)]
            e = r["esfr"]
        else:
            e = r["esfr_pooled_diagnostic"]
            if e["value"] is not None:
                want += [fx(e["fm_subject_id_accuracy"], 3), fx(e["chance"], 3)]
        if e["value"] is not None:
            want += ci3(e["value"], e["ci"], 3)
        R.check(decimals(a) == want, f"table (a) {r['unit']}: {decimals(a)} != {want}")
        states = [r["probes"][p]["state"] for p in ("P1", "P2", "P3", "P4", "P5")]
        states += [r["probes"]["P6"]["state"], *[f["state"] for f in r["p6"]["families"].values()]]
        states.append(r["summary_state"])
        R.check(STATE_RE.findall(norm_tex(b)) == states, f"table (b) states {r['unit']}")
        lk = [fx(r["p3"]["lookup_accuracy"], 3)] if r["p3"]["lookup_accuracy"] is not None else []
        R.check(decimals(b) == lk, f"table (b) lookup {r['unit']}")
    for c in census["consistency"]:
        blk = B.get(f"rule6:{c['unit']}", [""])[0]
        R.check(grp(c["n_values_compared"]) in norm_tex(blk) and c["v1_sha256"][:12] in blk, f"rule6 {c['unit']}")
    tot = B.get("rule6:total", [""])[0]
    R.check(grp(sum(c["n_values_compared"] for c in census["consistency"])) in norm_tex(tot), "rule6 total")
    h = census["hypotheses"]

    def pair(p: dict[str, Any]) -> list[str]:
        return ci3(p["a"]["value"], p["a"]["ci"], 1) + ci3(p["b"]["value"], p["b"]["ci"], 1) + \
            [fx(p["difference_of_point_estimates"], 1)]

    for fh, groups in (("FH1", h["FH1"]), ("FH2", h["FH2"]), ("FH3", h["FH3"])):
        for k, v in groups.items():
            blk = B.get(f"{fh}:{k}", [""])[0]
            if isinstance(v, dict):
                R.check(v["reason"] in blk, f"{fh} {k} reason")
                continue
            lines = blk.splitlines()
            R.check(len(lines) == len(v), f"{fh} {k}: {len(lines)} rows != {len(v)}")
            for ln, p in zip(lines, v, strict=False):
                R.check(decimals(ln) == pair(p), f"{fh} {k}: {decimals(ln)} != {pair(p)}")
    for m, cells in h["FH4"].items():
        blk = B.get(f"FH4:{m}", [""])[0]
        want = [x for c in cells if c["value"] is not None for x in ci3(c["value"], c["ci"], 3)]
        R.check(decimals(blk) == want, f"FH4 {m}: {decimals(blk)} != {want}")


# --------------------------------------------------------------------------------------------- 5. rebuild
def check_rebuild(R: Report) -> None:
    with tempfile.TemporaryDirectory() as td:
        subprocess.run([sys.executable, str(REPO / "scripts/build_paper_assets.py"), "--out", td], check=True,
                       capture_output=True, cwd=REPO)
        for f in ("macros.tex", "tables.tex", "fig1_shortcut_tax.pdf", "fig2_esfr_vs_task.pdf"):
            committed, fresh = GEN / f, Path(td) / f
            R.check(committed.exists() and committed.read_bytes() == fresh.read_bytes(),
                    f"rebuild: generated/{f} is stale or not byte-reproducible")
            if f.endswith(".pdf"):
                R.check(fresh.read_bytes()[:5] == b"%PDF-", f"rebuild: {f} is not a PDF")


# --------------------------------------------------------------------------------------------- 6. text
def check_text(R: Report, main: str, bib: str, macros: dict[str, str], census: dict[str, Any]) -> list[str]:
    body = strip_comments(main)
    used = set(re.findall(r"\\(nc[A-Za-z]+)", body + bib)) - {"nchash"}
    for u in sorted(used - set(macros)):
        R.check(False, f"undefined macro used: \\{u}")
    bare = re.sub(r"\\nc[A-Za-z]+(\{\})?", " ", body)
    bare = re.sub(r"\\(label|ref|cite|citep|citet|input|includegraphics|url|bibliography\w*)(\[[^]]*\])?\{[^}]*\}",
                  " ", bare)
    census_dec = {v for v in macros.values() if re.fullmatch(r"-?\d+\.\d+", v)}
    census_int = {v for v in macros.values() if re.fullmatch(r"\d{1,3}(,\d{3})+|\d{3,}", v)}
    typed_dec = set(DEC_RE.findall(norm_tex(bare))) & census_dec
    typed_int = {t for t in re.findall(r"(?<![\w.,])\d{1,3}(?:,\d{3})+(?![\d])|(?<![\w.,])\d{3,}(?![\w])",
                                       norm_tex(bare))} & census_int
    R.check(not typed_dec, f"main.tex types census decimals by hand: {sorted(typed_dec)}")
    R.check(not typed_int, f"main.tex types census integers by hand: {sorted(typed_int)}")
    R.check(not re.search(r"\b[0-9a-f]{12,}\b", body), "main.tex types a hash by hand")
    R.check(not re.search(r"\b[0-9a-f]{12,}\b", strip_comments(bib)), "references.bib types a hash by hand")
    flat = norm_tex(body)
    for nc in census["non_claims"]:
        R.check(norm_tex(nc.replace("`", "")) in flat, f"non-claim not verbatim: {nc[:60]}...")  # md code ticks
    R.check(norm_tex(census["ai_disclosure"]) in flat, "AI-assistance disclosure not verbatim")
    for ph in REQUIRED_PHRASES:
        R.check(norm_tex(ph) in flat, f"guardrail phrase missing: {ph}")
    low = flat.lower()
    for allowed in NEGATED:
        low = low.replace(allowed, "")
    for w in BANNED:
        R.check(w not in low, f"promotional or significance wording: {w!r}")
    R.check("VERIFY_CITE" not in main, "main.tex contains a VERIFY_CITE marker")
    keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    cited = {k.strip() for grp_ in re.findall(r"\\cite[pt]?\{([^}]*)\}", body) for k in grp_.split(",")}
    for k in sorted(cited - keys):
        R.check(False, f"citation key not in references.bib: {k}")
    for k in sorted(keys - cited):
        R.check(False, f"references.bib entry never cited: {k}")
    flags = []
    lines = bib.splitlines()
    for i, ln in enumerate(lines):
        if ln.startswith("% VERIFY_CITE:"):
            entry = next((m.group(1) for nxt in lines[i + 1:] if (m := re.match(r"@\w+\{([^,]+),", nxt))), "?")
            flags.append(f"{entry}: {ln.removeprefix('% VERIFY_CITE:').strip()}")
    return flags


def check_log(R: Report, log: str) -> list[str]:
    R.check(not re.search(r"undefined", log, re.I), "TeX log reports undefined references/citations/control sequences")
    R.check("! " not in log, "TeX log reports an error")
    over = [float(x) for x in re.findall(r"Overfull \\hbox \(([\d.]+)pt too wide\)", log)]
    R.check(all(x <= 5 for x in over), f"overfull hbox > 5pt: {[x for x in over if x > 5]}")
    return [f"overfull {x}pt" for x in over]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tex-log", type=Path, help="TeX log of a compile of paper/main.tex")
    args = ap.parse_args()
    R = Report()
    census = json.loads(CENSUS.read_text())
    plan = json.loads(PLAN.read_text())
    disk = check_pins(R, census, plan)
    check_sources(R, census)
    got = parse_macros((GEN / "macros.tex").read_text())
    check_macros(R, got, expected_macros(census, plan, disk))
    check_tables(R, (GEN / "tables.tex").read_text(), census)
    check_rebuild(R)
    flags = check_text(R, (PAPER / "main.tex").read_text(), (PAPER / "references.bib").read_text(), got, census)
    notes = check_log(R, args.tex_log.read_text(errors="replace")) if args.tex_log else []
    print(f"verify_paper: {R.passed} checks passed, {len(R.failures)} failed; {len(got)} macros verified")
    for f in R.failures:
        print(f"  FAIL {f}")
    for n in notes:
        print(f"  note {n}")
    print(f"VERIFY_CITE markers in references.bib (manual citation lookup required): {len(flags)}")
    for f in flags:
        print(f"  - {f}")
    return 1 if R.failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
