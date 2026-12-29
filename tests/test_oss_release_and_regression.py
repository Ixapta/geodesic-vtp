"""Offline release gate, replay witnesses, and installed-package surface."""

import ast
import importlib.util
import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

import pytest

import geodesic_vtp as package

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def library():
    return package.build_v5_library()


def _subprocess(*args):
    return subprocess.run(
        [sys.executable, "-B", *map(str, args)],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": "src", "OMP_NUM_THREADS": "2"},
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )


def test_offline_release_and_activation_witness(library, tmp_path):
    assert threading.current_thread() is threading.main_thread()
    regression = package.verify_package_regression(package.RegressionMode.OFFLINE_TIER1, library)
    repro = package.run_repro_benchmark(package.ReproMode.OFFLINE_SMOKE, library_path=library)
    markdown = package.render_repro_markdown(repro)

    assert regression.status is package.RegressionStatus.PASS, regression.to_json()
    assert regression.saddle_apex_max_rel_err <= 1e-13
    assert regression.oracle_max_rel_err <= 1e-12
    assert regression.max_turning_angle < 1e-10
    assert len(regression.thread_digests) == 4
    assert len(set(regression.thread_digests)) == 1
    assert regression.trig_symbols == ()
    assert regression.performance_faces == 5120
    assert regression.speedup_vs_scalar >= 1.0

    assert repro.status is package.RegressionStatus.PASS
    assert repro.provenance is package.ComparatorProvenance.OFFLINE_REFERENCE_ONLY
    assert json.loads(repro.to_json())["replay_sha256"] == repro.replay_sha256
    assert "| Mesh |" in markdown and repro.provenance in markdown
    assert {row.replay.faces for row in repro.rows} == {320, 5120}

    cli_gate = _subprocess(
        "benchmarks/verify_package_regression.py", "--mode", "offline-tier1", "--library-path", library,
    )
    cli_regression = json.loads(cli_gate.stdout)
    assert cli_regression["status"] == "pass"
    assert cli_regression["replay_sha256"] == regression.replay_sha256

    output = tmp_path / "repro.json"
    cli_repro = _subprocess(
        "benchmarks/repro_vs_vtp_libigl.py", "--mode", "offline-smoke", "--threads", "4",
        "--library-path", library, "--json-out", output,
    )
    assert "| Mesh |" in cli_repro.stdout
    assert json.loads(output.read_text())["replay_sha256"] == repro.replay_sha256
    witness = {
        "verify_package_regression": regression.replay_sha256,
        "run_repro_benchmark": repro.replay_sha256,
        "render_repro_markdown": markdown.splitlines()[:4],
    }
    (tmp_path / "activation.json").write_text(json.dumps(witness, sort_keys=True) + "\n")


def test_live_comparator_detection(library):
    repro = package.run_repro_benchmark(package.ReproMode.LIVE_COMPARATORS, library_path=library)
    regression = package.verify_package_regression(package.RegressionMode.LIVE_COMPARATORS, library)
    if importlib.util.find_spec("igl") is None:
        assert repro.status is regression.status is package.RegressionStatus.COMPARATOR_UNAVAILABLE
        assert repro.rows == ()
        assert repro.provenance is None
        assert regression.timings_seconds == ()
    else:
        assert repro.provenance is package.ComparatorProvenance.RECORDED_LIVE
        assert regression.status is package.RegressionStatus.PASS
        for row in repro.rows:
            assert "libigl" in dict(row.timings_seconds)


def test_package_and_readme():
    assert package.__version__ == "0.1.0"
    names = (
        "v5_engine", "libigl_compat", "mesh_adapters", "geodesic_cli", "release_verify",
        "exact_geodesic", "exact_geodesic_path", "geodesic_distance_from_mesh",
        "verify_package_regression", "run_repro_benchmark", "render_repro_markdown", "RECORDED_BASELINES",
    )
    for name in names:
        assert name in package.__all__
        assert getattr(package, name) is not None

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for label in (
        "SIGGRAPH 2016", "1.74%", "kLoApex", "kHiApex", "AMD EPYC Zen 3", "870.8k",
        "libigl", "trimesh", "PyVista", "Open3D", "Blender", "geodesic_cli",
        "cmake -S native", "repro_vs_vtp_libigl.py", "verify_package_regression.py", "Caveats",
    ):
        assert label in readme
    quickstart, adapter = re.findall(r"```python\n(.*?)```", readme, flags=re.DOTALL)
    ast.parse(quickstart)
    ast.parse(adapter)
    assert _subprocess("-c", quickstart).stdout.strip()
