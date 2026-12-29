"""``dir(package)`` lists the lazily imported command line names without importing them."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

import geodesic_vtp as package

ROOT = Path(__file__).resolve().parents[1]
CLI = "geodesic_vtp.geodesic_cli"
LAZY = {"geodesic_cli", "OutputFormat", "run_geodesic_cli"}
FRESH_DIR = (
    "import sys, geodesic_vtp as p; names = dir(p); "
    "assert set(p.__all__) <= set(names); "
    f"assert {CLI!r} not in sys.modules; "
    "assert names == sorted(set(names)); print(len(names))"
)
COMMANDS = {"dir": ("-c", FRESH_DIR), "help": ("-W", "default", "-m", CLI, "--help")}


@pytest.fixture(scope="module")
def fresh():
    """Both fresh interpreters, started together so the pair costs one start-up."""
    env = {**os.environ, "PYTHONPATH": "src", "OMP_NUM_THREADS": "2"}
    pipes = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE, "text": True}
    running = {
        key: subprocess.Popen([sys.executable, "-B", *args], cwd=ROOT, env=env, **pipes)
        for key, args in COMMANDS.items()
    }
    return {key: (*run.communicate(timeout=10), run.returncode) for key, run in running.items()}


def test_dir_lists_every_public_name():
    names = dir(package)
    assert set(package.__all__) <= set(names) and LAZY <= set(names)
    assert names == sorted(set(names)) and package.__version__ == "0.1.0"
    assert {"__getattr__", "__dir__", "__all__", "__name__"} <= set(names)
    assert package.__dir__() == names and len(package.__all__) == len(set(package.__all__))
    assert all(hasattr(package, name) for name in package.__all__)


def test_dir_in_a_fresh_interpreter_leaves_the_command_line_unimported(fresh):
    stdout, stderr, code = fresh["dir"]
    assert code == 0, stderr
    assert int(stdout) >= len(package.__all__)


def test_running_the_command_line_module_emits_no_runtime_warning(fresh):
    stdout, stderr, code = fresh["help"]
    assert code == 0, stderr
    assert "usage" in stdout.lower() and "RuntimeWarning" not in stderr


def test_module_getattr_resolves_lazy_names_and_rejects_unknown_ones():
    module = package.__getattr__("geodesic_cli")
    assert module.__name__ == CLI and module is package.geodesic_cli
    assert package.__getattr__("OutputFormat") is module.OutputFormat
    assert package.__getattr__("run_geodesic_cli") is module.run_geodesic_cli
    assert callable(module.run_geodesic_cli) and LAZY <= set(dir(package))
    for name in ("missing_name", "geodesic_cli_", "__wrapped__"):
        with pytest.raises(AttributeError, match=name):
            package.__getattr__(name)
        assert not hasattr(package, name)
