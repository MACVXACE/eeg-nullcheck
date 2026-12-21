"""Re-check every factual claim of the two upstream RFC drafts (docs/rfc/) against local evidence only.

    .venv/bin/python scripts/audit_rfcs.py        # exit 0 only if every claim checks out

Evidence: the committed model-card fixtures (tests/fixtures/hf_cards/, verified against SHA256SUMS first), the P7
source (src/eeg_nullcheck/fm/), and the installed moabb package (source and class attributes). No network access.
Counts printed here are the ones the RFCs and docs/rfc/SUBMISSION_CHECKLIST.md cite.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CARDS = REPO / "tests/fixtures/hf_cards"
P7 = REPO / "src/eeg_nullcheck/fm/contamination.py"
ALIASES = REPO / "src/eeg_nullcheck/fm/aliases.yaml"
ERRORS = REPO / "src/eeg_nullcheck/errors.py"
RFC_BD = REPO / "docs/rfc/braindecode_training_data.md"
RFC_MOABB = REPO / "docs/rfc/moabb_evaluation_hook.md"

results: list[tuple[bool, str]] = []


def claim(ok: bool, what: str) -> None:
    results.append((bool(ok), what))


def card(prefix: str) -> str:
    (d,) = [p for p in CARDS.iterdir() if p.is_dir() and p.name.startswith(prefix + "@")]
    return (d / "README.md").read_text()


def api(prefix: str) -> dict:  # type: ignore[type-arg]
    (d,) = [p for p in CARDS.iterdir() if p.is_dir() and p.name.startswith(prefix + "@")]
    return json.loads((d / "api.json").read_text())  # type: ignore[no-any-return]


def braindecode_rfc() -> None:
    sums: dict[str, str] = {}
    for ln in (CARDS / "SHA256SUMS").read_text().splitlines():
        if ln:
            digest, rel = ln.split("  ", 1)
            sums[rel] = digest
    for rel, want in sums.items():
        claim(hashlib.sha256((CARDS / rel).read_bytes()).hexdigest() == want, f"fixture bytes match SHA256SUMS: {rel}")
    dirs = sorted(p.name for p in CARDS.iterdir() if p.is_dir())
    claim(len(dirs) == 15, f"15 committed card fixtures (found {len(dirs)})")
    sj, st, mi = card("signal-jepa"), card("STEEGFormer-base"), card("mirepnet-pretrained")
    claim("Lee2019 subjects 1-40" in sj and "subjects 41-47 = SSL validation" in sj and "subjects 48-54 not used" in sj,
          "signal-jepa note: subjects 1-40 train, 41-47 SSL validation, 48-54 unused")
    claim("BNCI2014_001 (official training session only; the official test session was the validation split" in st,
          "STEEGFormer note: BNCI2014_001 official training session only, test session = validation")
    claim("Downstream datasets (BNCI2014_001, BNCI2015_001, BNCI2014_004, AlexMI) were NOT used" in mi,
          "MIRepNet note: four downstream datasets NOT used")
    def readme(d: str) -> str:
        return (CARDS / d / "README.md").read_text()

    priv = sorted(d.split("@")[0] for d in dirs if re.search(r"^\| `private:", readme(d), re.M))
    claim(priv == ["STEEGFormer-base", "labram-pretrained", "neurorvq-eeg-pretrained"],
          f"private:<name> table rows only in LaBraM, STEEGFormer, NeuroRVQ ({priv})")
    for c in ("labram-pretrained", "STEEGFormer-base", "neurorvq-eeg-pretrained"):
        cd = api(c).get("cardData") or {}
        claim(not any(str(x).startswith("private:") for x in cd.get("datasets", [])),
              f"{c}: private ids not in datasets:")
    biot_s, biot_6 = card("biot-pretrained-shhs-prest-18chs"), card("biot-pretrained-six-datasets-18chs")
    claim(re.search(r"^\| `PREST` \| \[PREST: private", biot_s, re.M) is not None,
          "BIOT PREST row description says private")
    claim(re.search(r"^\| `IIIC` \|.*obtained on request", biot_6, re.M) is not None,
          "BIOT IIIC row: obtained on request")
    inc = sorted(d.split("@")[0] for d in dirs if "**Incomplete list.**" in readme(d))
    claim(inc == ["ZUNA", "labram-pretrained"], f"Incomplete-list bullet only in LaBraM, ZUNA ({inc})")
    sub = sorted(d.split("@")[0] for d in dirs if "holds a subset of it" in readme(d))
    claim(sub == ["STEEGFormer-base", "eegpt-pretrained"], f"'holds a subset' only in EEGPT, STEEGFormer ({sub})")
    marker = "<!-- braindecode:training-data -->"
    for c in ("EEGX", "samba-2s-pretrained"):
        claim(marker not in card(c) and bool((api(c).get("cardData") or {}).get("datasets")),
              f"{c}: datasets: present, no training-data section")
    pre = "`private:` are data the authors did not release"
    with_marker = [d for d in dirs if marker in readme(d)]
    no_pre = sorted(d.split("@")[0] for d in with_marker if pre not in readme(d))
    claim(no_pre == ["ZUNA"], f"ZUNA is the only card with a training-data section but no preamble ({no_pre})")
    for c, base in (("ZUNA", "Zyphra/ZUNA1.1"), ("samba-2s-pretrained", "Dcode-AI/SAMBA-2s")):
        claim(f"base_model: {base}" in card(c), f"{c} base_model -> {base}")
    for c in ("Labram", "REVE"):
        sib = [s["rfilename"] for s in api(c).get("siblings", [])]
        claim(not any(f.endswith((".safetensors", ".pth", ".pt", ".bin", ".ckpt")) for f in sib), f"{c}: no weights")
    src = P7.read_text()
    n_raise = src.count("raise CardFormatChanged")
    claim(n_raise == 9, f"CardFormatChanged raise sites: {n_raise}")
    for name in ("def parse_card", "def load_offline", "def fetch_live", "def _training_section", "NONRELEASE_TERMS",
                 "subset_ids"):
        claim(name in src, f"P7 source has {name}")
    err = ERRORS.read_text()
    claim(re.search(r"class CardFormatChanged[\s\S]{0,200}NC-E015", err) is not None, "CardFormatChanged is NC-E015")
    claim(re.search(r"class CardRevisionMismatch[\s\S]{0,200}NC-E014", err) is not None,
          "CardRevisionMismatch is NC-E014")
    claim((REPO / "tests/unit/test_p7_cards.py").exists(), "tests/unit/test_p7_cards.py exists")
    claim(re.search(r"if sorted\(datasets\) != sorted\(api_datasets\):\s*raise CardRevisionMismatch", src) is not None,
          "P7 raises CardRevisionMismatch when README datasets: != Hub cardData.datasets")
    claim(importlib.util.find_spec("braindecode") is None, "braindecode is not installed in the audit environment")
    sjd = (api("signal-jepa").get("cardData") or {}).get("datasets")
    claim(sjd == ["nm000338", "nm000323", "nm000273"], f"RFC example datasets: = signal-jepa card ({sjd})")


def moabb_rfc() -> None:
    import moabb.datasets as mds
    from moabb.datasets.base import BaseDataset
    from moabb.evaluations import evaluations as ev

    claim(importlib.metadata.version("moabb") == "1.7.2", "installed moabb is 1.7.2")
    s = inspect.getsource(ev)
    for cls, splitter in (("WithinSessionEvaluation", "WithinSessionSplitter"),
                          ("CrossSessionEvaluation", "CrossSessionSplitter"),
                          ("CrossSubjectEvaluation", "CrossSubjectSplitter"),
                          ("WithinSubjectEvaluation", "WithinSubjectSplitter")):
        src = inspect.getsource(getattr(ev, cls))
        claim(f"return {splitter}(cv_class=cv_class" in src, f"{cls} wraps cv_class in {splitter}")
    claim("metadata[ix].reset_index(drop=True)" in s and "self.cv.split(y_, meta_)" in s,
          "within-session: split on per-session slice with reset index")
    claim("self.cv.split(y, metadata)" in s, "cross-session: self.cv.split(y, metadata)")
    wse = inspect.getsource(ev.WithinSessionEvaluation)
    claim("_average_scores(acc)" in wse and "if not per_split:" in wse,
          "within-session default records one fold-averaged result per session (per fold only with get_metadata)")
    from moabb.evaluations import base as evb
    res_dicts = re.findall(r"res = \{[^}]*\}", inspect.getsource(evb))
    res_keys = {k for d in res_dicts for k in re.findall(r"[\"'](\w+)[\"']\s*:", d)}
    claim(bool(res_keys) and not any("idx" in k or "ind" in k for k in res_keys),
          "result records hold counts (n_samples), never train/test indices")

    # "concrete dataset classes" = the public, non-abstract BaseDataset subclasses exported by moabb.datasets
    seen = {n: c for n in dir(mds) if not n.startswith("_") and inspect.isclass(c := getattr(mds, n))
            and issubclass(c, BaseDataset) and c is not BaseDataset and not inspect.isabstract(c)}
    without = sorted(c.__name__ for c in seen.values() if not getattr(c, "nemar_id", None))
    print(f"moabb {importlib.metadata.version('moabb')}: {len(seen)} public concrete BaseDataset subclasses, "
          f"{len(seen) - len(without)} set nemar_id; without: {without}")
    claim((len(seen), len(seen) - len(without)) == (161, 156), f"156 of 161 set nemar_id ({len(seen) - len(without)}"
          f" of {len(seen)})")
    claim(without == sorted(["FakeDataset", "FakeVirtualRealityDataset", "Lenaig2026", "Schrag2026Pediatric",
                             "Wang2026"]), f"the five without nemar_id: {without}")
    acc = sorted({a for c in seen.values() for a in dir(c) if re.search(r"openneuro|accession", a, re.I)})
    claim(not acc, f"no OpenNeuro accession attribute on any dataset class ({acc})")
    claim(getattr(mds.Lee2019_MI, "nemar_id", None) == "nm000338", "Lee2019_MI.nemar_id == 'nm000338'")
    lee_src = inspect.getsource(sys.modules[mds.Lee2019_MI.__module__])
    claim("Lee2019_URL" in lee_src and "gigadb" in lee_src.lower(), "Lee2019 downloads via Lee2019_URL (GigaDB)")
    al = ALIASES.read_text()
    claim("same: [BNCI2014_001, nm000139]" in al and "same: [Lee2019_MI, nm000338]" in al,
          "aliases.yaml: BNCI2014_001 <-> nm000139, Lee2019_MI <-> nm000338")


def links() -> None:
    for rfc in (RFC_BD, RFC_MOABB):
        t = rfc.read_text()
        claim("draft outline" in t and "not yet submitted upstream" in t, f"{rfc.name}: labelled draft, not submitted")
        rel = re.findall(r"\]\((?!https://)([^)]+)\)", t)
        claim(not rel, f"{rfc.name}: relative links {rel}")
        pinned = re.findall(r"https://github\.com/MACVXACE/eeg-nullcheck/(?:blob|tree)/v2\.0\.0/([^)#\s]+)", t)
        claim(bool(pinned), f"{rfc.name}: has v2.0.0-pinned repository links")
        for path in sorted(set(pinned)):
            ok = subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", f"v2.0.0:{path.rstrip('/')}"],
                                capture_output=True).returncode == 0
            claim(ok, f"{rfc.name}: link target exists at tag v2.0.0: {path}")
        bare = re.findall(r"github\.com/MACVXACE/eeg-nullcheck/(?:blob|tree)/(?!v2\.0\.0/)", t)
        claim(not bare, f"{rfc.name}: repository links not pinned to v2.0.0")


def main() -> int:
    braindecode_rfc()
    moabb_rfc()
    links()
    for ok, what in results:
        print(f"{'PASS' if ok else 'FAIL'}  {what}")
    n_fail = sum(not ok for ok, _ in results)
    print(f"audit_rfcs: {len(results) - n_fail} passed, {n_fail} failed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
