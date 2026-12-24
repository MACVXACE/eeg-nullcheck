"""README.md against the committed results and the installed package (NC-V3-001 M5). Needs only the core dependencies.

Every number outside code must come from results/v3/ or from a constant of the package: each cited fragment is rebuilt
from its source, and no number may be left over."""

import json
import re
import subprocess
import sys
from pathlib import Path

from eeg_nullcheck import evaluate, reliance

REPO = Path(__file__).resolve().parents[2]
README = (REPO / "README.md").read_text()
RESULTS = REPO / "results" / "v3"
STAGE_A, FACTS, EXPLORATORY, RELIANCE = (
    json.loads((RESULTS / f"{name}.json").read_text())
    for name in ("stage_a", "openeegbench_windows", "exploratory", "reliance"))
CONTROLS = [json.loads(p.read_text())["controls"] for p in sorted((RESULTS / "stage0").glob("*.json"))]
DATASETS = STAGE_A["datasets"]
BLOCK = re.compile(r"```(\w+)\n(.*?)```", re.S)


def number(value, sign=""):
    return f"{value:{sign}.3f}".replace("-", "\u2212")  # a minus sign


def interval(v, key, sign=""):
    text = number(v[key], sign)
    return text if v["lo"] is None else f"{text} [{number(v['lo'])}, {number(v['hi'])}]"


def small(value):
    return f"{value:.1f}" if round(value, 1) >= 1 else f"{value:.2f}"


def fragments():
    """Every cited number with enough text around it to say what it is."""
    for name in DATASETS:
        d, f = DATASETS[name], FACTS[name]
        p = d["resolution"]["smallest_sign_flip_p"]
        usable = f"{f['test_windows_in_recordings_with_several_labels']:,} of {f['test_windows']:,}"
        yield (f"| `{name}` | {d['test_subjects']} | {'< 0.001' if p < 0.001 else f'{p:.3g}'} | "
               f"{small(d['resolution']['detectable_effect_sd'])} | {usable} |")
    for key, row in STAGE_A["registered"]["predictions"].items():
        d = DATASETS[row["dataset"]]
        floors = [d["floors"][f] for f in row["floors"]]
        assert len({(f["score"], f["lo"], f["hi"]) for f in floors}) == 1  # V1 has one row for three equal floors
        margin = "0.000" if abs(floors[0]["margin"]) < 1e-9 else number(floors[0]["margin"], "+")
        label = ", ".join(row["floors"]) + (" (each)" if len(floors) > 1 else "")
        yield (f"| {key} | `{row['dataset']}` ({d['test_subjects']}) | {label} | {interval(floors[0], 'score')} | "
               f"{d['chance']:.3f} | {margin} | {'above' if row['predicted_above_chance'] else 'not above'} | "
               f"{'right' if row['prediction_correct'] else '**wrong**'} |")
    yield f"(`open-eeg-bench` {STAGE_A['provenance']['open-eeg-bench']})"
    for name in ("bcic2a", "arithmetic_zyma2019", "chbmit"):
        d = DATASETS[name]
        each = "for each of the" if name == "arithmetic_zyma2019" else "and"
        yield (f"`{name}`, {d['floors']['position']['score']:.3f} with chance at {d['chance']:.3f} {each} "
               f"{d['test_subjects']} test subjects")
    assert len(set(DATASETS["arithmetic_zyma2019"]["floors"]["position"]["per_subject"].values())) == 1
    order = DATASETS["bcic2a"]["repeated_label_order"]
    yield f"{order['also_in_train']} of its {order['test_recordings']} test recordings repeat"

    faced = DATASETS["faced"]
    [missing] = set(range(9)) - set(faced["labels_present"])
    yield (f"configured with {faced['classes_configured']} classes. The hosted files have "
           f"{len(faced['labels_present'])}: label {missing} does not occur in any of the "
           f"{FACTS['faced']['windows']:,} windows")
    lows = [DATASETS[n]["floors"]["position"]["lo"] for n in ("faced", "mdd_mumtaz2016")]
    assert lows[0] > faced["chance"] and lows[1] > 0.5
    yield f"lower ends {lows[0]:.4f} and {lows[1]:.4f}"
    yield f"a margin of at least {STAGE_A['margin']}"

    speech = EXPLORATORY["bcic2020_3"]
    last = speech["last_window_start_s"]
    yield (f"last test window starts {last['test']:.0f} s into the recording and the last training window at "
           f"{last['train']:.0f} s")
    yield f"it reached {speech['position_floor_fitted_on_the_test_period']['score']:.3f}"
    seconds = {task: [g[task]["seconds"] for g in
                      EXPLORATORY["arithmetic_zyma2019"]["recording_length_by_task"].values()]
               for task in ("mentalArithmetic", "rest")}
    assert seconds["mentalArithmetic"] == [[60, 60]] * 2 and all(170 <= x <= 185 for r in seconds["rest"] for x in r)
    yield "Mental arithmetic recordings last 1 minute and rest recordings about 3 minutes"

    a, b = ({f["values"].get("component", f["code"]): f["values"] for r in RELIANCE[example]["reports"]
             for f in r["findings"]} for example in ("braindecode", "openeegbench"))
    yield f"braindecode example, {len(a['E1']['per_subject'])} test subjects"
    yield f"OpenEEGBench example, {len(b['E1']['per_subject'])} test subjects"
    yield f"| Balanced accuracy (chance 0.250) | {interval(a['E1'], 'score')} | {interval(b['E1'], 'score')} |"
    yield f"| Position floor | {a['F2']['floor']:.3f} | {b['F2']['floor']:.3f} |"
    yield f"| Drop, whole window swapped | {interval(a['W1'], 'drop')} | {interval(b['W1'], 'drop')} |"
    yield f"| Drop, 8\u201330 Hz swapped | {interval(a['8-30 Hz'], 'drop')} | {interval(b['8-30 Hz'], 'drop')} |"
    assert a["55-95 Hz"]["detected"] is False
    yield (f"| Drop, 55\u201395 Hz swapped | {interval(a['55-95 Hz'], 'drop')}: no drop detected | "
           f"{interval(b['55-95 Hz'], 'drop')} |")

    own_band = [c[model]["bands"][band]["share"] for c in CONTROLS for model, band in
                (("8-30 Hz decoder", "8-30 Hz"), ("50-95 Hz decoder", "45-100 Hz")) if c[model]["bands"]]
    yield f"lost {min(own_band):.0%} to {max(own_band):.0%} of their whole-window drop"
    [high] = [c["50-95 Hz decoder"]["whole"]["score"] for c in CONTROLS if c["50-95 Hz decoder"]["bands"]]
    yield f"a decoder at {high:.3f} balanced accuracy, with chance at 0.500"
    yield f"The limit is {reliance.MIN_BAND_DROP}, because"
    assert evaluate.MIN_SUBJECTS == 6
    yield "no interval or p-value below six test subjects"
    assert sum(d["resolution"]["smallest_sign_flip_p"] > 0.05 for d in DATASETS.values()) == 3 and len(DATASETS) == 8
    yield ("Three of the eight test sets have too few people to compare two models.** An exact sign-flip test over "
           "subjects cannot reach 0.05")
    yield "80% power at 0.05"
    yield "Bands need windows of about 2 s or longer"
    assert not any(f["level"] == "error" for d in DATASETS.values() for f in d["check_split"]["findings"])
    yield "`check_split` found no errors"


def test_every_number_in_the_text_comes_from_a_committed_result():
    text = " ".join(BLOCK.sub("", README).split())
    for fragment in fragments():
        assert fragment in text, f"README.md does not say: {fragment}"
        text = text.replace(fragment, "")
    text = re.sub(r"\]\([^)]*\)|\[10\.5281/[^\]]*|`[^`]*`", "", text)
    text = re.sub(r"\b(P1|V1|v2\.0\.1|v2|BNCI2014_001|95% interval|BSD-3-Clause)", "", text)
    text = text.replace("Python 3.12 or newer", "").replace("is above 0.5 here", "")
    assert re.findall(r"\S*\d\S*", text) == []


def test_outcome_wording_follows_the_registration():
    """docs/V3_PREREG.md §8: no unseen floor above chance, so floors are not the headline."""
    registered = STAGE_A["registered"]
    assert registered["floors_found_information_outside_eeg"] is False
    text = " ".join(README.split())
    assert "No floor on these unseen splits was above chance, except the positive control P1" in text
    assert "floor" not in text[:text.index("| Call |")]
    for needed in ("observed before registration", "exploratory, not predicted", "V1 was a weak test",
                   "`faced` and `mdd_mumtaz2016` are not at chance",
                   "does not show that any model uses recording duration"):
        assert needed in text


def test_quickstart_runs_as_printed_with_the_core_dependencies_only(tmp_path):
    code = next(body for language, body in BLOCK.findall(README) if language == "python")
    output = next(body for language, body in BLOCK.findall(README) if language == "text")
    extra = ("mne", "mne_bids", "moabb", "pyriemann", "matplotlib", "torch", "braindecode", "skorch")
    check = f"\nimport sys\nassert not set({extra!r}) & {{m.split('.')[0] for m in sys.modules}}\n"
    p = subprocess.run([sys.executable, "-W", "error", "-c", code + check], capture_output=True, text=True,
                       cwd=tmp_path)
    assert p.returncode == 0, p.stderr
    assert p.stdout == output


def test_links_work_on_pypi_and_point_to_files_that_exist():
    links = re.findall(r"\]\(([^)]+)\)", README)
    assert links and all(link.startswith("https://") for link in links)  # PyPI does not resolve relative links
    ours = [re.sub(r".*/(?:blob|tree)/v3\.0\.0/", "", link) for link in links if "/v3.0.0/" in link]
    assert len(ours) >= 7 and [path for path in ours if not (REPO / path).exists()] == []
    assert "dev0" not in README
