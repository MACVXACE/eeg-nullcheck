"""The core works without the [v2] extra (NC-V3-001 M1). Each case runs in a fresh interpreter in which the extra's
packages cannot be imported. The gate also installs the wheel in a clean environment (docs/RUNLOG.md)."""

import ast
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
BLOCK = "import sys\nfor m in ('mne', 'mne_bids', 'moabb', 'pyriemann', 'matplotlib'): sys.modules[m] = None\n"
HINT = 'pip install "eeg-nullcheck[v2]"'


def run(code, cwd):
    return subprocess.run([sys.executable, "-c", BLOCK + code], capture_output=True, text=True, cwd=cwd)


def test_core_imports_and_checks_a_split_without_the_extra(tmp_path):
    p = run("import eeg_nullcheck as nc\n"
            "w = nc.Windows.from_columns(y=[0, 1], subject=[1, 2], recording=['a', 'b'], start=[0, 0], stop=[9, 9])\n"
            "nc.check_split(w, {'train': [0], 'test': [1]}, claim='cross-subject').raise_for_errors()\n"
            "nc.check_predictions(w, [1], train=[0], test=[1], claim='cross-subject')\n"
            "nc.compare(w, [1], [0], test=[1], claim='cross-subject')\n"
            "import numpy as np\n"
            "nc.check_reliance(lambda x: x[:, 0, 0], np.zeros((1, 2, 9)), w, test=[1], sfreq=9,"
            " nuisances=[nc.Band(1, 3)])\n"
            "print(nc.__version__)", tmp_path)
    assert p.returncode == 0, p.stderr


def test_plain_import_loads_no_v2_or_torch_package():
    p = subprocess.run([sys.executable, "-c", "import sys, eeg_nullcheck as nc; nc.compare\n"
                        "print(*{m.split('.')[0] for m in sys.modules})"], capture_output=True, text=True, check=True)
    assert not {"mne", "mne_bids", "moabb", "pyriemann", "matplotlib", "torch", "braindecode"} & set(p.stdout.split())


def test_v2_name_without_the_extra_names_the_install_command(tmp_path):
    p = run("import eeg_nullcheck as nc\ntry:\n    nc.audit\nexcept ImportError as e:\n    print(e)", tmp_path)
    assert p.returncode == 0 and HINT in p.stdout and "eeg_nullcheck.audit" in p.stdout, p.stderr


@pytest.mark.parametrize("argv", [
    ["run", "--moabb", "BNCI2014_001", "--classes", "left_hand,right_hand", "--out", "out"],
    ["demo"],
    ["report", "nullcheck-report.json", "--out", "out"],
])
def test_v2_commands_without_the_extra_name_the_install_command(argv, tmp_path):
    p = run(f"from eeg_nullcheck.cli import main\nmain({argv!r})", tmp_path)
    assert p.returncode != 0
    assert HINT in p.stderr and f"eeg-nullcheck {argv[0]}" in p.stderr
    assert "Traceback" not in p.stderr
    assert list(tmp_path.iterdir()) == []


def test_cli_help_works_without_the_extra(tmp_path):
    p = run("from eeg_nullcheck.cli import main\nmain(['--help'])", tmp_path)
    assert p.returncode == 0, p.stderr
    assert HINT in " ".join(p.stdout.split()) and "check_split" in p.stdout  # says what needs the extra and what not


def test_cli_version_works_without_the_extra(tmp_path):
    import eeg_nullcheck as nc
    p = run("from eeg_nullcheck.cli import main\nmain(['--version'])", tmp_path)
    assert p.returncode == 0 and p.stdout.strip() == f"eeg-nullcheck {nc.__version__}", p.stderr


def test_package_version_has_one_value():
    import eeg_nullcheck as nc
    assert tomllib.loads((REPO / "pyproject.toml").read_text())["project"]["version"] == nc.__version__


def test_unknown_attribute_is_an_attribute_error():
    import eeg_nullcheck as nc
    with pytest.raises(AttributeError, match="no_such_name"):
        nc.no_such_name  # noqa: B018


def test_every_public_name_resolves():
    import eeg_nullcheck as nc
    assert all(getattr(nc, name) is not None for name in nc.__all__)


def test_declared_dependencies_match_the_split():
    project = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]
    core = {d.split(">")[0].split("=")[0] for d in project["dependencies"]}
    assert core == {"numpy", "scipy", "pandas", "scikit-learn", "pyyaml"}
    assert {"mne", "mne-bids", "moabb", "pyriemann", "matplotlib"} <= {
        d.split(">")[0].split("=")[0] for d in project["optional-dependencies"]["v2"]}


def test_new_modules_import_only_core_dependencies():
    allowed = {"numpy", "scipy", "pandas", "sklearn", "eeg_nullcheck", *sys.stdlib_module_names}
    for name in ("windows", "split", "findings", "floor", "evaluate", "reliance"):
        for node in ast.walk(ast.parse((REPO / "src" / "eeg_nullcheck" / f"{name}.py").read_text())):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            assert {n.split(".")[0] for n in names} <= allowed, (name, names)
