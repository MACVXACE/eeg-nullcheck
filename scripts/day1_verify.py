"""Day-1 verification for NullCheck (SPEC §2.3, §6, appendix NC-06).

Subcommands (paste every output into docs/RUNLOG.md):
  names     PyPI availability for candidate package names + GitHub prior-art search
  ds004504  OpenNeuro snapshot size, participants.tsv label counts, one-subject mne-bids read check
  cues      Subject-1 raw check for BNCI2014_001 and Lee2019_MI: aux channels (EOG/EMG), cue offsets,
            pre-cue window [-1.5, -0.2] s availability, line frequency from PSD, MOABB paradigm channel drop

Usage:
  python scripts/day1_verify.py names
  python scripts/day1_verify.py ds004504 --target-dir ~/data/ds004504
  python scripts/day1_verify.py cues --subject 1
"""
from __future__ import annotations

import argparse
import json
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

PYPI_CANDIDATES = ["eeg-nullcheck", "bci-nullcheck", "nullcheck", "eegnullcheck"]
GITHUB_QUERIES = ["eeg leakage", "eeg shortcut", "eeg data leakage", "eeg confound decoding", "nullcheck"]
PYPI_SEARCH_URLS = [f"https://pypi.org/search/?q={urllib.parse.quote_plus(q)}" for q in ("eeg leakage", "eeg shortcut")]
PRE_WINDOW = (-1.5, -0.2)
TASK_WINDOW = (0.5, 2.5)
UA = {"User-Agent": "eeg-nullcheck-day1-verify"}


def _get_json(url: str, data: bytes | None = None, headers: dict[str, str] | None = None) -> tuple[int, object]:
    req = urllib.request.Request(url, data=data, headers={**UA, **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, None


# ----------------------------------------------------------------------------- names
def cmd_names(_: argparse.Namespace) -> None:
    print("== PyPI name availability (404 = free) ==")
    for name in PYPI_CANDIDATES:
        status, body = _get_json(f"https://pypi.org/pypi/{name}/json")
        if status == 404:
            print(f"  {name:<16} FREE")
        else:
            info = body["info"] if isinstance(body, dict) else {}
            print(f"  {name:<16} TAKEN  v{info.get('version')}  {info.get('summary')!r}")
    print("\n== GitHub repository search (unauthenticated: 10 req/min) ==")
    for q in GITHUB_QUERIES:
        url = "https://api.github.com/search/repositories?" + urllib.parse.urlencode(
            {"q": q, "sort": "stars", "order": "desc", "per_page": 10})
        status, body = _get_json(url, headers={"Accept": "application/vnd.github+json"})
        print(f"\n-- '{q}'  (HTTP {status}, total={body.get('total_count') if isinstance(body, dict) else '?'})")
        for it in (body or {}).get("items", []) if isinstance(body, dict) else []:
            print(f"  ★{it['stargazers_count']:<5} {it['full_name']:<45} pushed {it['pushed_at'][:10]}  "
                  f"{(it.get('description') or '')[:80]}")
    print("\nPyPI has no keyword-search API. Open these in a browser and paste what you find:")
    for u in PYPI_SEARCH_URLS:
        print("  ", u)


# ----------------------------------------------------------------------------- ds004504
def cmd_ds004504(args: argparse.Namespace) -> None:
    query = """query { dataset(id: "ds004504") { latestSnapshot { id files(recursive: true) { filename size } } } }"""
    status, body = _get_json("https://openneuro.org/crn/graphql", data=json.dumps({"query": query}).encode(),
                             headers={"Content-Type": "application/json"})
    if status != 200 or not isinstance(body, dict) or body.get("errors"):
        raise SystemExit(f"OpenNeuro GraphQL failed: HTTP {status} {body}")
    snap = body["data"]["dataset"]["latestSnapshot"]
    files = snap["files"]
    total = sum(f["size"] or 0 for f in files)
    deriv = sum(f["size"] or 0 for f in files if f["filename"].startswith("derivatives/"))
    print(f"snapshot id: {snap['id']}   files: {len(files)}   total: {total/1e9:.2f} GB   "
          f"(raw ≈ {(total-deriv)/1e9:.2f} GB, derivatives ≈ {deriv/1e9:.2f} GB)")
    eeg = sorted({f["filename"].split("_task-")[1].split("_")[0] for f in files
                  if "_task-" in f["filename"] and f["filename"].endswith("_eeg.set")})
    print("task names in *_eeg.set files:", eeg)

    tgt = Path(args.target_dir).expanduser()
    tag = snap["id"].split(":")[-1]
    cmd = ["openneuro-py", "download", "--dataset", "ds004504", "--tag", tag, "--target-dir", str(tgt),
           "--include", "participants.tsv", "--include", "dataset_description.json",
           "--include", "participants.json", "--include", "sub-001"]
    print("\n$", " ".join(cmd))
    subprocess.run(cmd, check=True)

    import pandas as pd
    part = pd.read_csv(tgt / "participants.tsv", sep="\t")
    print("\nparticipants.tsv columns:", list(part.columns))
    print(part.head().to_string())
    if "Group" in part.columns:
        print("\nGroup counts:\n" + part["Group"].value_counts().to_string())
    print("\ndataset_description.json:", (tgt / "dataset_description.json").read_text()[:600])

    import mne_bids
    task = eeg[0] if eeg else "eyesclosed"
    bp = mne_bids.BIDSPath(root=tgt, subject="001", task=task, datatype="eeg", suffix="eeg", extension=".set")
    raw = mne_bids.read_raw_bids(bp, verbose="WARNING")
    print(f"\nmne-bids read OK: sub-001 task={task} sfreq={raw.info['sfreq']} n_ch={len(raw.ch_names)} "
          f"types={sorted(set(raw.get_channel_types()))} line_freq={raw.info['line_freq']} "
          f"duration={raw.times[-1]:.0f}s annotations={len(raw.annotations)}")
    print("channels:", raw.ch_names)


# ----------------------------------------------------------------------------- cues
def _line_freq_from_psd(raw) -> dict[str, float]:
    import mne
    import numpy as np
    from scipy.signal import welch
    picks = mne.pick_types(raw.info, eeg=True)
    sf = raw.info["sfreq"]
    seg = raw.get_data(picks=picks, start=0, stop=int(min(raw.n_times, 120 * sf)))
    f, p = welch(seg, fs=sf, nperseg=int(4 * sf), axis=-1)
    p = np.median(p, axis=0)
    out = {}
    for f0 in (50.0, 60.0):
        if f0 >= sf / 2:
            out[f"{int(f0)}Hz_peak_ratio"] = float("nan")
            continue
        peak = p[np.argmin(np.abs(f - f0))]
        side = p[(np.abs(f - f0) > 2) & (np.abs(f - f0) < 6)]
        out[f"{int(f0)}Hz_peak_ratio"] = float(peak / np.median(side))
    return out


def cmd_cues(args: argparse.Namespace) -> None:
    import mne
    import numpy as np
    from moabb.datasets import BNCI2014_001, Lee2019_MI
    from moabb.paradigms import MotorImagery

    makers = {"BNCI2014_001": lambda: BNCI2014_001(),
              "Lee2019_MI": lambda: Lee2019_MI(train_run=True, test_run=True)}
    s = args.subject
    for name, make in makers.items():
        ds = make()
        print(f"\n==================== {name} subject {s} ====================")
        print("interval:", ds.interval, "event_id:", ds.event_id)
        tree = ds.get_data([s])[s]
        for sess in sorted(tree):
            for run in sorted(tree[sess]):
                raw = tree[sess][run]
                sf = raw.info["sfreq"]
                types = raw.get_channel_types()
                counts = {t: types.count(t) for t in sorted(set(types))}
                aux = [c for c, t in zip(raw.ch_names, types, strict=True) if t in ("eog", "emg")]
                if len(mne.pick_types(raw.info, stim=True)):
                    ev = mne.find_events(raw, shortest_event=0, verbose=False)
                else:
                    ev, _ = mne.events_from_annotations(raw, verbose=False)
                ev = ev[np.isin(ev[:, 2], list(ds.event_id.values()))]
                cue = ev[:, 0] - raw.first_samp + round(ds.interval[0] * sf)
                task_end = cue + round(TASK_WINDOW[1] * sf)
                pre_start = cue + round(PRE_WINDOW[0] * sf)
                pre_end = cue + round(PRE_WINDOW[1] * sf)
                prev_task_end = np.concatenate([[-1], task_end[:-1]])
                valid = (pre_start >= 0) & (pre_start > prev_task_end)
                gaps = np.diff(cue) / sf if len(cue) > 1 else np.array([np.nan])
                guard_ok = bool(np.all(pre_end <= cue - round(0.2 * sf)))
                print(f"  sess {sess!r} run {run!r}: sfreq={sf} channels={counts} aux={aux}")
                print(f"     line_freq(info)={raw.info['line_freq']}  PSD={_line_freq_from_psd(raw)}")
                print(f"     n_cues={len(cue)}  inter-cue s: min={np.nanmin(gaps):.2f} "
                      f"median={np.nanmedian(gaps):.2f}  "
                      f"first cue at {cue[0]/sf if len(cue) else float('nan'):.2f}s")
                print(f"     pre-window {PRE_WINDOW} valid for {int(valid.sum())}/{len(cue)} trials "
                      f"({100*valid.mean() if len(cue) else 0:.1f}%)   guard index check: {guard_ok}")

        para = MotorImagery(fmin=1.0, fmax=40.0, tmin=0.5, tmax=2.5, resample=250)
        ep = para.get_data(ds, subjects=[s], return_epochs=True)[0]
        print(f"  MOABB paradigm channel types: {sorted(set(ep.get_channel_types()))}  "
              f"(EEG-only => builders must use dataset.get_data())")
        try:
            para_neg = MotorImagery(fmin=1.0, fmax=40.0, tmin=-1.5, tmax=-0.2, resample=250)
            ep_neg = para_neg.get_data(ds, subjects=[s], return_epochs=True)[0]
            print(f"  MOABB negative tmin: accepted, epochs tmin={ep_neg.tmin:.2f}s rel. to event "
                  f"(informational only; NullCheck slices pre-windows from raw itself)")
        except (ValueError, RuntimeError) as exc:
            print(f"  MOABB negative tmin: rejected -> {exc!r} (informational only)")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("names").set_defaults(fn=cmd_names)
    p = sub.add_parser("ds004504")
    p.add_argument("--target-dir", default="~/data/ds004504")
    p.set_defaults(fn=cmd_ds004504)
    c = sub.add_parser("cues")
    c.add_argument("--subject", type=int, default=1)
    c.set_defaults(fn=cmd_cues)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
