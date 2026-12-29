"""Native wheel bundling, the lazy command line export, and the window-count gate."""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

import geodesic_vtp as package
from geodesic_vtp import native_build
from geodesic_vtp.mesh_io import icosphere_mesh

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "geodesic_vtp"


@pytest.fixture(scope="module")
def packaging():
    spec = importlib.util.spec_from_file_location("packaging_under_test", ROOT / "setup.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def installed_module(packaging, tmp_path_factory):
    """Where ``native_build.py`` would sit in site-packages, with ``_native`` beside it."""
    module = tmp_path_factory.mktemp("install") / "lib" / PACKAGE / "native_build.py"
    packaging.copy_native_tree(ROOT, module.parent / "_native")
    return module


@pytest.fixture(scope="module")
def libraries(installed_module):
    """The checkout and packaged builds. Compiling together keeps a cold run short."""
    packaged = installed_module.parent / "_native"
    with ThreadPoolExecutor() as pool:
        pool.submit(package.build_native, package.NativeBuildMode.release)  # warms the cache
        installed = pool.submit(package.build_v5_library, opt_level=0, native_root=packaged)
        return package.build_v5_library(), installed.result()


@pytest.fixture(scope="module")
def library(libraries):
    return libraries[0]


def _python(*args):
    return subprocess.run(
        [sys.executable, "-B", *map(str, args)], cwd=ROOT, capture_output=True, text=True, timeout=10,
        env={**os.environ, "PYTHONPATH": "src", "OMP_NUM_THREADS": "2"},
    )


def test_window_ceilings_pass_and_fail_closed(library):
    passed = package.verify_package_regression(library_path=library)
    assert passed.status is package.RegressionStatus.PASS, passed.to_json()
    assert 0 < passed.torus_windows_1t <= passed.max_torus_windows_1t == 115_000
    assert 0 < passed.torus_windows_4t <= passed.max_torus_windows_4t == 135_000

    failed = package.verify_package_regression(library_path=library, max_torus_windows_1t=1000)
    assert failed.status is package.RegressionStatus.FAIL
    assert [failure for failure in failed.failures if "windows" in failure] == [
        f"torus 1T propagated {failed.torus_windows_1t} windows, limit 1000"
    ]
    assert failed.replay_sha256 == passed.replay_sha256


def test_benchmark_forwards_the_4t_ceiling(library):
    script = "benchmarks/verify_package_regression.py"
    done = _python(script, "--library-path", library, "--max-torus-windows-4t", 1000)
    report = json.loads(done.stdout)
    assert (done.returncode, report["status"], report["max_torus_windows_4t"]) == (1, "fail", 1000)
    assert any("torus 4T" in failure for failure in report["failures"])


@pytest.mark.parametrize("name", ["max_torus_windows_1t", "max_torus_windows_4t"])
@pytest.mark.parametrize("ceiling", [0, -1, True, 1e5, None])
def test_invalid_ceilings_are_rejected(library, name, ceiling):
    with pytest.raises(ValueError, match="positive integers"):
        package.verify_package_regression(library_path=library, **{name: ceiling})


def test_module_cli_is_silent_and_exports_stay_available(library):
    done = _python("-m", f"{PACKAGE}.geodesic_cli", "info", "--library-path", library)
    assert (done.returncode, done.stderr) == (0, "")
    assert json.loads(done.stdout)["library"]["path"] == str(library)

    assert {"geodesic_cli", "OutputFormat", "run_geodesic_cli"} <= set(package.__all__)
    assert package.OutputFormat is package.geodesic_cli.OutputFormat
    assert package.run_geodesic_cli is package.geodesic_cli.run_geodesic_cli
    with pytest.raises(AttributeError, match="no_such_name"):
        package.no_such_name


def test_build_py_bundles_the_native_tree(packaging, tmp_path):
    class FakeBuildPy:
        build_lib = str(tmp_path / "lib")
        runs = 0

        def run(self):
            self.runs += 1

        def get_outputs(self, include_bytecode=1):
            return [f"base-{include_bytecode}"]

    command = packaging.make_build_py_class(FakeBuildPy)()
    command.run()
    assert command.runs == 1
    bundle, native = tmp_path / "lib" / PACKAGE / "_native", ROOT / "native"
    copied = {p.relative_to(bundle): p.read_bytes() for p in bundle.rglob("*") if p.is_file()}
    assert copied == {p.relative_to(native): p.read_bytes() for p in native.rglob("*") if p.is_file()}
    parents = {str(path.parent) for path in copied}
    assert {".", "include", "src/v5", "src/engine", "src/baseline", "src/driver"} <= parents

    base, *outputs = command.get_outputs(include_bytecode=0)
    assert base == "base-0"
    assert sorted(outputs) == sorted(str(bundle / path) for path in copied)
    with pytest.raises(FileNotFoundError):
        packaging.collect_native_files(tmp_path)


def test_native_root_prefers_checkout_then_packaged(packaging, installed_module, libraries, tmp_path):
    assert native_build.native_root_path() == native_build._resolve_native_root() == ROOT / "native"
    neither = tmp_path / "lib" / PACKAGE / "native_build.py"
    assert native_build._resolve_native_root(neither) == tmp_path / "native"
    packaged = installed_module.parent / "_native"
    assert native_build._resolve_native_root(installed_module) == packaged

    built, mesh = libraries[1], icosphere_mesh(1)
    expected = package.solve_reference_geodesics(mesh, [0]).distances
    actual = package.solve_v5_geodesics(mesh, [0], library_path=built).distances
    np.testing.assert_allclose(actual, expected, rtol=1e-12)
    shutil.rmtree(built.parent)

    checkout = installed_module.parents[2] / "native"
    packaging.copy_native_tree(ROOT, checkout)
    assert native_build._resolve_native_root(installed_module) == checkout


def test_kernels_header_only_forwards():
    header = ROOT / "native/src/v5/geo_v5_kernels.hpp"
    assert header.stat().st_size < 256
    assert '#include "geo_v5_propagate.hpp"' in header.read_text()
