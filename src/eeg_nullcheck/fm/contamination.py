"""P7 — pretraining-contamination auditor for braindecode Hugging Face model cards (NC-V2-001).

Design: docs/V2_FM_PLAN.md §2. P7 reads two things from a card and nothing else:
  * the YAML frontmatter `datasets:` list (cross-checked against the Hub API `cardData.datasets`), and
  * the curated table under `<!-- braindecode:training-data -->` with its bullet notes.
Free-text notes (subject, session, validation details) are reported verbatim and never change the verdict
(owner Q4). P7 is a separate panel: it is not part of the locked P1-P6 summary (owner Q5).

Network: only the NC-V2-001 read-only allowlist (CLAUDE.md §9), checked before any request. A README is
bound to a commit SHA by reading the Hub metadata before and after it (the "SHA sandwich"); pinned
`/raw/<sha>/` URLs are deliberately not used (owner Q1).
"""

from __future__ import annotations

import datetime as dt
import glob
import hashlib
import json
import re
import time
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from eeg_nullcheck.core.verdicts import State, Verdict
from eeg_nullcheck.errors import CardFormatChanged, CardNotAllowlisted, CardRevisionMismatch, MissingDataError
from eeg_nullcheck.probes.result import ProbeResult

ALIASES = Path(__file__).resolve().parent / "aliases.yaml"
REPO_RE = re.compile(r"^braindecode/[A-Za-z0-9._-]+$")
URL_RE = re.compile(r"^https://huggingface\.co/(?:braindecode/[A-Za-z0-9._-]+/raw/main/README\.md"
                    r"|api/models/braindecode/[A-Za-z0-9._-]+)$")
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
MARKER = "<!-- braindecode:training-data -->"
SECTION_HEADING = "## Training data"
TABLE_HEADER = "| `datasets:` id | Dataset | Stage | Modality |"
SEPARATOR_RE = re.compile(r"^\|(\s*:?-+:?\s*\|){4}$")
LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")
SUBSET_RE = re.compile(r"NEMAR \[`?((?:nm|on)\d{6})`?\]\([^)]*\) holds a subset")
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt")
NONRELEASE_TERMS = ("private", "not released", "proprietary", "in-house", "on request", "self-collected")
INCOMPLETE_PREFIX = "**Incomplete list.**"
MAX_BASE_DEPTH = 3
TIMEOUT_S = 30.0

NON_CLAIMS_P7 = [
    "P7 GREEN means the target dataset is not in this model card's declared training data. It does not mean "
    "these weights never saw it: a dataset missing from a card is not proof of absence.",
    "P7 RED means the card declares the target dataset, or a corpus containing it, in the data that shaped "
    "these weights. It does not show that a downstream score is invalid, and it does not name or score any paper.",
    "P7 reads only the card's `datasets:` list and its braindecode training-data table. Subject-, session- and "
    "validation-level notes are printed verbatim and never change the verdict.",
]

Getter = Callable[[str], bytes]


# --------------------------------------------------------------------------------------------- fetching
def check_url(url: str) -> None:
    """Refuse any URL outside the NC-V2-001 allowlist (before a socket is opened)."""
    if not URL_RE.match(url):
        raise CardNotAllowlisted(f"{url!r} is not on the NC-V2-001 read-only allowlist (CLAUDE.md §9)")


def check_repo(repo: str) -> None:
    if not REPO_RE.match(repo):
        raise CardNotAllowlisted(f"{repo!r} is not a braindecode/<name> repo (CLAUDE.md §9)")


def http_get(url: str) -> bytes:
    """Read-only HTTPS GET of an allowlisted URL (stdlib only)."""
    check_url(url)
    req = urllib.request.Request(url, headers={"User-Agent": "eeg-nullcheck-p7"}, method="GET")
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:  # URL checked against the allowlist above
        return bytes(resp.read())


def card_urls(repo: str) -> tuple[str, str]:
    check_repo(repo)
    return f"https://huggingface.co/api/models/{repo}", f"https://huggingface.co/{repo}/raw/main/README.md"


# --------------------------------------------------------------------------------------------- parsing
@dataclass(frozen=True)
class Row:
    id: str
    description: str
    stage: str
    modality: str
    is_private: bool
    subset_ids: tuple[str, ...]


@dataclass(frozen=True)
class CardFacts:
    repo: str
    commit_sha: str
    readme_sha256: str
    source: str                          # "live" | "offline"
    fetched_utc: str | None
    frontmatter_keys: tuple[str, ...]
    datasets: tuple[str, ...]
    base_model: tuple[str, ...]
    base_chain: tuple[CardFacts, ...]
    unresolved_base: tuple[str, ...]
    weights: tuple[str, ...]
    tags: tuple[str, ...]
    training_section: bool
    rows: tuple[Row, ...]
    notes: tuple[str, ...]
    incomplete_list: bool
    nonrelease_terms: tuple[tuple[str, str], ...]
    outside_lines: tuple[tuple[int, str], ...] = field(repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {k: v for k, v in asdict(self).items() if k not in ("outside_lines", "base_chain")}
        d["base_chain"] = [b.to_dict() for b in self.base_chain]
        return d


def _as_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    if isinstance(value, list):
        return tuple(str(v) for v in value)
    raise CardFormatChanged(f"expected a string or list, got {type(value).__name__}")


def _frontmatter(lines: list[str]) -> tuple[dict[str, Any], int]:
    """Return (frontmatter dict, index of its closing '---' line), or ({}, -1) if the card has none."""
    if not lines or lines[0].strip() != "---":
        return {}, -1
    for j in range(1, len(lines)):
        if lines[j].strip() == "---":
            fm = yaml.safe_load("\n".join(lines[1:j])) or {}
            if not isinstance(fm, dict):
                raise CardFormatChanged("frontmatter is not a mapping")
            return fm, j
    raise CardFormatChanged("frontmatter has no closing '---'")


def _parse_row(line: str) -> Row:
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    if len(cells) != 4:
        raise CardFormatChanged(f"training-data row does not have 4 cells: {line!r}")
    m = re.search(r"`([^`]+)`", cells[0])
    if m is None:
        raise CardFormatChanged(f"training-data row has no backticked id: {line!r}")
    rid = m.group(1)
    return Row(id=rid, description=LINK_RE.sub(r"\1", cells[1]), stage=cells[2], modality=cells[3],
               is_private=rid.startswith("private:"), subset_ids=tuple(SUBSET_RE.findall(cells[1])))


def _training_section(lines: list[str]) -> tuple[tuple[Row, ...], tuple[str, ...], range] | None:
    """Rows, notes and the line range of the curated training-data section (None if the card has none)."""
    if MARKER not in (ln.strip() for ln in lines):
        return None
    m = next(i for i, ln in enumerate(lines) if ln.strip() == MARKER)
    h = next((i for i in range(m + 1, len(lines)) if lines[i].strip()), None)
    if h is None or lines[h].strip() != SECTION_HEADING:
        raise CardFormatChanged(f"'{MARKER}' is not followed by '{SECTION_HEADING}'")
    end = next((i for i in range(h + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    t = next((i for i in range(h + 1, end) if lines[i].startswith("|")), None)
    if t is None:
        raise CardFormatChanged("training-data section has no table")
    if lines[t].rstrip() != TABLE_HEADER:
        raise CardFormatChanged(f"training-data table header changed: {lines[t]!r}")
    if t + 1 >= end or not SEPARATOR_RE.match(lines[t + 1].strip()):
        raise CardFormatChanged("training-data table has no separator line")
    i = t + 2
    rows = []
    while i < end and lines[i].startswith("|"):
        rows.append(_parse_row(lines[i]))
        i += 1
    notes: list[str] = []
    current: list[str] | None = None
    for ln in lines[i:end]:
        if ln.startswith("- "):
            if current is not None:
                notes.append(" ".join(current))
            current = [ln[2:].strip()]
        elif current is not None and ln.startswith(" ") and ln.strip():
            current.append(ln.strip())
        else:
            if current is not None:
                notes.append(" ".join(current))
            current = None
    if current is not None:
        notes.append(" ".join(current))
    return tuple(rows), tuple(notes), range(m, end)


def parse_card(repo: str, readme: bytes, api: dict[str, Any], base_chain: tuple[CardFacts, ...] = (),
               unresolved_base: tuple[str, ...] = (), source: str = "offline",
               fetched_utc: str | None = None) -> CardFacts:
    """Parse one card. Raises CardRevisionMismatch if the frontmatter and the Hub metadata disagree."""
    sha = str(api.get("sha", ""))
    if not SHA_RE.match(sha):
        raise CardRevisionMismatch(f"{repo}: Hub metadata has no valid commit sha ({sha!r})")
    if api.get("id") not in (None, repo):
        raise CardRevisionMismatch(f"{repo}: Hub metadata is for {api.get('id')!r}")
    lines = readme.decode("utf-8").split("\n")
    fm, fm_end = _frontmatter(lines)
    datasets = _as_tuple(fm.get("datasets"))
    api_datasets = _as_tuple((api.get("cardData") or {}).get("datasets"))
    if sorted(datasets) != sorted(api_datasets):
        raise CardRevisionMismatch(f"{repo}@{sha[:12]}: README datasets {sorted(datasets)} != Hub cardData "
                                   f"datasets {sorted(api_datasets)}")
    section = _training_section(lines)
    rows, notes, span = section if section is not None else ((), (), range(0))
    inside = set(range(fm_end + 1)) | set(span)
    weights = tuple(s["rfilename"] for s in api.get("siblings", [])
                    if str(s.get("rfilename", "")).endswith(WEIGHT_SUFFIXES))
    return CardFacts(
        repo=repo, commit_sha=sha, readme_sha256=hashlib.sha256(readme).hexdigest(), source=source,
        fetched_utc=fetched_utc, frontmatter_keys=tuple(str(k) for k in fm), datasets=datasets,
        base_model=_as_tuple(fm.get("base_model")), base_chain=base_chain, unresolved_base=unresolved_base,
        weights=weights, tags=_as_tuple(fm.get("tags")), training_section=section is not None, rows=rows,
        notes=notes, incomplete_list=any(n.startswith(INCOMPLETE_PREFIX) for n in notes),
        nonrelease_terms=tuple((r.id, term) for r in rows for term in NONRELEASE_TERMS
                               if term in r.description.casefold()),
        outside_lines=tuple((i + 1, ln) for i, ln in enumerate(lines) if i not in inside),
    )


def _bases(readme: bytes) -> tuple[str, ...]:
    fm, _ = _frontmatter(readme.decode("utf-8").split("\n"))
    return _as_tuple(fm.get("base_model"))


def _resolve(bases: tuple[str, ...], depth: int, load: Callable[[str, int], CardFacts]
             ) -> tuple[tuple[CardFacts, ...], tuple[str, ...]]:
    """Follow base_model only inside braindecode/ and only MAX_BASE_DEPTH levels deep."""
    chain, unresolved = [], []
    for b in bases:
        if REPO_RE.match(b) and depth < MAX_BASE_DEPTH:
            chain.append(load(b, depth + 1))
        else:
            unresolved.append(b)
    return tuple(chain), tuple(unresolved)


def load_offline(repo: str, fixtures_dir: Path, depth: int = 0) -> CardFacts:
    """Read a committed card snapshot `<fixtures_dir>/<name>@<sha12>/{README.md,api.json}`."""
    check_repo(repo)
    name = repo.split("/", 1)[1]
    dirs = sorted(Path(fixtures_dir).glob(f"{glob.escape(name)}@*"))
    if len(dirs) != 1:
        raise MissingDataError(f"expected exactly one snapshot of {repo} in {fixtures_dir}, found {len(dirs)}")
    d = dirs[0]
    readme = (d / "README.md").read_bytes()
    api = json.loads((d / "api.json").read_text())
    if d.name.split("@", 1)[1] != str(api.get("sha", ""))[:12]:
        raise CardRevisionMismatch(f"snapshot folder {d.name} does not match its api.json sha {api.get('sha')}")
    chain, unresolved = _resolve(_bases(readme), depth, lambda r, k: load_offline(r, fixtures_dir, k))
    return parse_card(repo, readme, api, chain, unresolved, source="offline")


def fetch_live(repo: str, get: Getter = http_get, depth: int = 0) -> CardFacts:
    """Fetch metadata, README, metadata again; the two commit SHAs must agree (SHA sandwich)."""
    api_url, raw_url = card_urls(repo)
    for url in (api_url, raw_url):
        check_url(url)
    before = json.loads(get(api_url))
    readme = get(raw_url)
    after = json.loads(get(api_url))
    if before.get("sha") != after.get("sha"):
        raise CardRevisionMismatch(f"{repo} changed during the fetch: {before.get('sha')} -> {after.get('sha')}")
    stamp = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    chain, unresolved = _resolve(_bases(readme), depth, lambda r, k: fetch_live(r, get, k))
    return parse_card(repo, readme, after, chain, unresolved, source="live", fetched_utc=stamp)


# --------------------------------------------------------------------------------------------- verdict
@dataclass(frozen=True)
class Target:
    canonical: str
    same: frozenset[str]
    same_cohort: frozenset[str]


@dataclass(frozen=True)
class Trigger:
    rule: str      # R1 R2 (RED); A1..A7 (AMBER)
    detail: str


@lru_cache(maxsize=1)
def _alias_doc() -> dict[str, Any]:
    with ALIASES.open() as f:
        doc: dict[str, Any] = yaml.safe_load(f)
    return doc


def canonical_ids() -> list[str]:
    """The canonical dataset ids of aliases.yaml (the datasets P7 and Module B know)."""
    return sorted(_alias_doc()["datasets"])


def target(canonical: str) -> Target:
    """Alias set of a dataset (aliases.yaml). An unmapped dataset matches only its own id."""
    entry = _alias_doc()["datasets"].get(canonical, {})
    same = {canonical, *entry.get("same", [])}
    return Target(canonical, frozenset(s.casefold() for s in same),
                  frozenset(s.casefold() for s in entry.get("same_cohort", [])))


def _contains() -> dict[str, frozenset[str]]:
    return {k.casefold(): frozenset(v.casefold() for v in vs) for k, vs in _alias_doc()["contains"].items()}


def triggers(card: CardFacts, tgt: Target) -> list[Trigger]:
    """Every RED/AMBER trigger of `card` (and its resolved base chain) for target `tgt` (plan §2.4)."""
    evidence: dict[str, list[str]] = {}
    for d in card.datasets:
        evidence.setdefault(d, []).append("datasets:")
    for r in card.rows:
        if not r.is_private:
            evidence.setdefault(r.id, []).append(f"table row, stage {r.stage}")
        for s in r.subset_ids:
            evidence.setdefault(s, []).append(f"holds a subset of table row {r.id}")
    contains = _contains()
    out: list[Trigger] = []
    for eid, where in evidence.items():
        e = eid.casefold()
        src = f"`{eid}` ({'; '.join(where)})"
        if e in tgt.same:
            out.append(Trigger("R1", src))
        elif contains.get(e, frozenset()) & tgt.same:
            out.append(Trigger("R2", f"{src} contains {tgt.canonical}"))
        elif e in tgt.same_cohort:
            out.append(Trigger("A1", f"{src}: same subject cohort as {tgt.canonical}"))
    out += [Trigger("A2", f"private row `{r.id}`") for r in card.rows if r.is_private]
    out += [Trigger("A3", f"row `{rid}` description says '{term}'") for rid, term in card.nonrelease_terms]
    if card.incomplete_list:
        out.append(Trigger("A4", "card note: Incomplete list"))
    if not card.training_section or not card.rows or not card.datasets:
        out.append(Trigger("A5", "no curated training-data section, no table rows, or empty `datasets:`"))
    out += [Trigger("A6", f"base_model `{b}` not resolvable inside braindecode/") for b in card.unresolved_base]
    for base in card.base_chain:
        for t in triggers(base, tgt):
            if t.rule.startswith("R"):
                out.append(Trigger(t.rule, f"via base {base.repo}@{base.commit_sha[:12]}: {t.detail}"))
            else:
                out.append(Trigger("A7", f"base {base.repo}@{base.commit_sha[:12]}: {t.rule} {t.detail}"))
    return out


def verdict(card: CardFacts, tgt: Target, trig: list[Trigger]) -> Verdict:
    if not card.weights:
        return Verdict(State.NA, "no pretrained weights in this repo")
    red = [t for t in trig if t.rule.startswith("R")]
    if red:
        return Verdict(State.RED, f"{tgt.canonical} is declared in this model's training data: "
                                  + "; ".join(t.detail for t in red))
    if trig:
        rules = sorted({t.rule for t in trig})
        return Verdict(State.AMBER, "the declared training data is incomplete or unverifiable: " + ", ".join(rules))
    return Verdict(State.GREEN, f"{tgt.canonical} is not in this card's declared training data")


def outside_mentions(card: CardFacts, tgt: Target) -> list[tuple[str, int]]:
    """Target ids named outside the frontmatter and the training-data section (information only)."""
    found = []
    for alias in sorted(tgt.same | tgt.same_cohort):
        pat = re.compile(r"(?<![A-Za-z0-9_-])" + re.escape(alias) + r"(?![A-Za-z0-9_-])", re.IGNORECASE)
        found += [(alias, n) for n, ln in card.outside_lines if pat.search(ln)]
    return found


def audit_card(card: CardFacts, canonical: str) -> ProbeResult:
    """P7 for one (model card, target dataset) pair."""
    t0 = time.perf_counter()
    tgt = target(canonical)
    trig = triggers(card, tgt)
    v = verdict(card, tgt, trig)
    notes = [f"{card.repo}: {n}" for n in card.notes]
    notes += [f"{b.repo}: {n}" for b in card.base_chain for n in b.notes]
    metrics = {
        "schema": "nullcheck-p7/1", "target": canonical, "target_ids": sorted(tgt.same),
        "target_same_cohort_ids": sorted(tgt.same_cohort), "triggers": [asdict(t) for t in trig],
        "outside_mentions": outside_mentions(card, tgt), "card": card.to_dict(), "non_claims": NON_CLAIMS_P7,
    }
    return ProbeResult("P7", v, metrics=metrics, notes=notes, runtime_s=time.perf_counter() - t0)
