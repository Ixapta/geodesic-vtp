"""Exercise the sanitized v5 ABI, an offline release and reproducible API cases."""

import base64
import csv
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import tomllib
import zipfile
from collections import Counter
from contextlib import contextmanager
from email.message import EmailMessage
from email.parser import BytesParser
from pathlib import Path

import numpy as np
import pytest

from geodesic_vtp.libigl_compat import exact_geodesic
from geodesic_vtp.mesh_io import (
    MeshValidationError, ViolationKind, build_half_edge_mesh,
)
from geodesic_vtp.v5_engine import solve_v5_geodesics

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "geodesic_vtp"
RELEASE = f"{PACKAGE}-0.1.0"
SEED = 8008


def _run(tmp_path, argv, timeout=10):
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env.update(
        HOME=str(tmp_path), TMPDIR=str(tmp_path), CUDA_VISIBLE_DEVICES="",
        PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1",
        PIP_NO_INDEX="1", PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_CONFIG_FILE=os.devnull,
        ASAN_OPTIONS="detect_leaks=0:halt_on_error=1",
        UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1",
    )
    done = subprocess.run(argv, cwd=tmp_path, env=env, timeout=timeout,
                          capture_output=True, text=True)
    output = done.stdout + done.stderr
    for diagnostic in ("AddressSanitizer", "UndefinedBehaviorSanitizer", "ASan", "UBSan",
                       "runtime error"):
        assert diagnostic not in output, output
    try:
        done.check_returncode()
    except subprocess.CalledProcessError as error:
        error.add_note(output)
        raise
    return done.stdout.strip()


DRIVER = r"""
#include "geo_v5_abi.h"
#include <cmath>
#include <cstdio>
#include <vector>

bool correct(const double* d) {
    const double expected[] = {1, 0, 1, std::sqrt(2.0)};
    for (int i = 0; i < 4; ++i)
        if (!std::isfinite(d[i]) || std::abs(d[i] - expected[i]) > 1e-12)
            return false;
    return true;
}

int main() {
    const int isa = geo_v5_isa_available();
    if (!isa) return 1;
    // Unit square in the xy plane, split along 0--2.
    const int next[] = {1,2,0,4,5,3}, twin[] = {-1,-1,3,2,-1,-1};
    const int origin[] = {0,1,2,0,2,3};
    const double diagonal = std::sqrt(2.0), lengths[] = {1,1,diagonal,diagonal,1,1};
    const uint8_t bends[] = {1,1,1,1};
    const geo_mesh square{4, 6, next, twin, origin, lengths, bends};
    const int source = 1, invalid = 4;
    int64_t stats[GEO_V5_STATS_COUNT]{};
    double direct[] = {NAN,NAN,NAN,NAN}, prepared[] = {NAN,NAN,NAN,NAN}, unused[4];
    geo_v5_run* run = nullptr;
    int first = geo_v5_solve(&square, &source, 1, 1, 1, 0, direct, stats, &run);
    if (run) {
        geo_v5_run_finish(run, nullptr, nullptr);
        return 2;
    }
    if (first != GEO_V5_OK || !correct(direct)) return 2;

    geo_v5_mesh* mesh = nullptr;
    int created = geo_v5_mesh_create(&square, &mesh);
    if (created != GEO_V5_OK || !mesh) {
        if (mesh) geo_v5_mesh_destroy(mesh);
        return 3;
    }
    int second = geo_v5_mesh_solve(mesh, &source, 1, 1, 1, 1, prepared, stats, &run);
    if (second != GEO_V5_OK || !run || !correct(prepared)) {
        if (run) geo_v5_run_finish(run, nullptr, nullptr);
        geo_v5_mesh_destroy(mesh);
        return 4;
    }
    int links[4];
    std::vector<int> records(2 * stats[GEO_V5_PATH_RECORDS]);
    // A non-null initial value distinguishes clearing the output from ignoring it.
    geo_v5_run* rejected = run;
    int bad = geo_v5_mesh_solve(mesh, &invalid, 1, 1, 1, 1, unused, stats, &rejected);
    const bool cleared = rejected == nullptr;
    if (rejected && rejected != run) geo_v5_run_finish(rejected, nullptr, nullptr);
    geo_v5_run_finish(run, links, records.data());
    geo_v5_mesh_destroy(mesh);
    if (bad != GEO_V5_BAD_ARG || !cleared) return 5;

    std::printf("%d %d %d %d %d\n", isa, first, created, second, bad);
    for (const double* d : {direct, prepared})
        std::printf("%.17g %.17g %.17g %.17g\n", d[0], d[1], d[2], d[3]);
    std::puts("V5_OK");
}
"""


def _instrumented_abi(tmp_path):
    compiler = shutil.which("g++")
    assert compiler
    source, binary = tmp_path / "abi.cpp", tmp_path / "abi"
    source.write_text(DRIVER, encoding="utf-8")
    _run(tmp_path, [
        compiler, "-std=c++20", "-O2", "-fsanitize=address,undefined",
        "-fno-omit-frame-pointer", "-fno-sanitize-recover=all", "-fno-pie", "-no-pie",
        "-pthread", "-I", ROOT / "native/include", ROOT / "native/src/v5/geo_v5_solver.cpp",
        source, "-o", binary,
    ], timeout=30)
    statuses, direct, prepared, marker = _run(tmp_path, [binary]).splitlines()
    assert marker == "V5_OK"
    keys = ("isa", "solve", "create", "mesh_solve", "bad_source")
    return {
        **dict(zip(keys, map(int, statuses.split()), strict=True)),
        "direct": list(map(float, direct.split())),
        "prepared": list(map(float, prepared.split())),
        "marker": marker,
    }


BUILDER = """
import runpy
import shutil
import sys
import tomllib
from pathlib import Path
from pip._vendor.distlib.wheel import Wheel

unpacked_root, purelib, dist_dir = map(Path, sys.argv[1:])
project = tomllib.loads((unpacked_root / "pyproject.toml").read_text())["project"]
package = project["name"].replace("-", "_")
release = package + "-" + project["version"]
assert unpacked_root.resolve() == Path.cwd() / "sdist_unpack" / release
setup = runpy.run_path(str(unpacked_root / "setup.py"), run_name="packaging_helpers")
dest = purelib / package
dest.mkdir(parents=True)
for source in (unpacked_root / "src" / package).glob("*.py"):
    shutil.copyfile(source, dest / source.name)
setup["copy_native_tree"](unpacked_root, dest / "_native")
info = purelib / (release + ".dist-info")
info.mkdir()
shutil.copyfile(unpacked_root / "PKG-INFO", info / "METADATA")
shutil.copyfile(unpacked_root / "LICENSE", info / "LICENSE")
wheel = Wheel(release)
wheel.dirname = str(dist_dir)
wheel.build({"purelib": str(purelib)},
            tags={"pyver": ["py3"], "abi": ["none"], "arch": ["any"]},
            wheel_version=(1, 0))
"""


def _copy(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, dest)


def _stage(tmp_path):
    stage = tmp_path / "stage"
    python_files = list(ROOT.glob(f"src/{PACKAGE}/*.py"))
    native_files = [ROOT / "native/CMakeLists.txt"]
    native_files += [p for folder in ("include", "src")
                     for p in (ROOT / "native" / folder).rglob("*")
                     if p.suffix in {".h", ".hpp", ".inc", ".cpp"}]
    assert (len(python_files), len(native_files)) == (11, 18)
    files = ["pyproject.toml", "setup.py", "MANIFEST.in", "LICENSE", "README.md",
             "blender_addon/ixapta_geodesic_vtp.py"]
    files += [str(p.relative_to(ROOT)) for p in python_files + native_files]
    for name in files:
        _copy(ROOT / name, stage / name)

    project = tomllib.loads((stage / "pyproject.toml").read_text())["project"]
    headers = EmailMessage()
    headers["Metadata-Version"] = "2.1"
    headers["Name"] = project["name"]
    headers["Version"] = project["version"]
    headers["Summary"] = project["description"]
    headers["Author"] = ", ".join(author["name"] for author in project["authors"])
    headers["License"] = project["license"]
    headers["Requires-Python"] = project["requires-python"]
    for dependency in project["dependencies"]:
        headers["Requires-Dist"] = dependency
    (stage / "PKG-INFO").write_bytes(headers.as_bytes())

    payload = {str(p.relative_to(ROOT / "src")): p for p in python_files}
    payload.update({f"{PACKAGE}/_native/{p.relative_to(ROOT / 'native')}": p
                    for p in native_files})
    return stage, files, payload


def _distributions(tmp_path, tools_python):
    stage, files, payload = _stage(tmp_path)
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    sdist = dist_dir / f"{RELEASE}.tar.gz"
    unpack = tmp_path / "sdist_unpack"
    with tarfile.open(sdist, "w:gz") as archive:
        archive.add(stage, arcname=RELEASE)
    with tarfile.open(sdist, "r:gz") as archive:
        assert all(m.name.split("/")[0] == RELEASE and (m.isfile() or m.isdir()) for m in archive)
        assert sorted(m.name for m in archive if m.isfile()) == sorted(
            f"{RELEASE}/{name}" for name in [*files, "PKG-INFO"]
        )
        for name in files:
            data = archive.extractfile(f"{RELEASE}/{name}").read()
            assert data == (ROOT / name).read_bytes(), name
        pkg_info = BytesParser().parse(archive.extractfile(f"{RELEASE}/PKG-INFO"))
        archive.extractall(unpack, filter="data")

    _run(tmp_path, [str(tools_python), "-I", "-B", "-c", BUILDER, str(unpack / RELEASE),
                    str(tmp_path / "purelib"), str(dist_dir)])
    wheel = dist_dir / f"{RELEASE}-py3-none-any.whl"
    assert set(dist_dir.iterdir()) == {sdist, wheel}
    info = f"{RELEASE}.dist-info"
    with zipfile.ZipFile(wheel) as archive:
        names = sorted(archive.namelist())
        assert names == sorted([*payload, f"{info}/METADATA", f"{info}/LICENSE",
                                f"{info}/WHEEL", f"{info}/RECORD"])
        manifest_info = BytesParser().parsebytes(archive.read(f"{info}/METADATA"))
        for headers in (pkg_info, manifest_info):
            assert headers.get_all("Metadata-Version") == ["2.1"]
            assert headers.get_all("License") == ["MIT"]
            assert headers.get_all("Name") == ["geodesic-vtp"]
            assert headers.get_all("Version") == ["0.1.0"]
            assert headers.get_all("Requires-Python") == [">=3.12"]
            assert headers.get_all("Requires-Dist") == ["numpy>=2.0"]
        assert archive.read(f"{info}/LICENSE") == (ROOT / "LICENSE").read_bytes()
        tags = BytesParser().parsebytes(archive.read(f"{info}/WHEEL"))
        assert tags["Wheel-Version"] == "1.0" and tags["Root-Is-Purelib"] == "true"
        assert tags.get_all("Tag") == ["py3-none-any"]
        wheel_record = list(csv.reader(archive.read(f"{info}/RECORD").decode().splitlines()))
        assert sorted(row[0] for row in wheel_record) == names
        for name, digest, size in wheel_record:
            if name == f"{info}/RECORD":
                assert (digest, size) == ("", "")
            else:
                data = archive.read(name)
                if name in payload:
                    assert data == payload[name].read_bytes(), name
                encoded = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode()
                assert digest == "sha256=" + encoded.rstrip("=") and size == str(len(data)), name
    return wheel, {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (sdist, wheel)}


SMOKE = """
import json
import math
import sysconfig
from pathlib import Path

import numpy as np
import geodesic_vtp as package
from geodesic_vtp import native_build, v5_engine, libigl_compat

purelib = Path(sysconfig.get_path("purelib")).resolve()
assert purelib.is_relative_to(Path.cwd() / "env")
assert Path(np.__file__).resolve().is_relative_to(purelib)
assert package.__version__ == "0.1.0"
package_dir = purelib / package.__name__
modules = package, native_build, v5_engine, libigl_compat
paths = {m.__name__: Path(m.__file__).resolve(strict=True) for m in modules}
assert all(p.parent == package_dir for p in paths.values()), paths
native = native_build.native_root_path().resolve(strict=True)
assert native == v5_engine.native_root_path() == package_dir / "_native"
library = v5_engine.build_v5_library(opt_level=1).resolve(strict=True)
assert library.is_relative_to(Path.cwd()) and library.name == "libgeodesic_vtp_v5.so"
paths.update(native_root=native, library=library)
vertices = np.array([(0,0,0), (1,0,0), (1,1,0), (0,1,0)], dtype=np.float64)
faces = np.array([(0,1,2), (0,2,3)], dtype=np.int32)
distances = libigl_compat.exact_geodesic(vertices, faces, vs=[1], vt=None,
                                         threads=1, library_path=library)
assert distances.shape == (4,) and distances.dtype == np.float64
assert np.isfinite(distances).all()
assert np.max(np.abs(distances - [1, 0, 1, math.sqrt(2)])) <= 1e-12, distances
print(json.dumps({
    "paths": {k: str(p.relative_to(Path.cwd())) for k, p in paths.items()},
    "version": package.__version__, "dtype": str(distances.dtype),
    "distances": distances.tolist(),
}, allow_nan=False))
"""


def _install_and_solve(tmp_path, tools_python, wheel):
    env = tmp_path / "env"
    _run(tmp_path, [sys.executable, "-I", "-B", "-m", "venv", "--without-pip", str(env)])
    child = [str(env / "bin/python"), "-I", "-B", "-c"]
    query = "import sysconfig; print(sysconfig.get_path('purelib'))"
    env_purelib = Path(_run(tmp_path, [*child, query])).resolve(strict=True)
    assert env_purelib.is_relative_to(env)
    host = Path(sysconfig.get_path("purelib"))
    numpy_info, = host.glob("numpy-*.dist-info")
    for folder in (host / "numpy", host / "numpy.libs", numpy_info):
        assert folder.is_dir()
        for source in folder.rglob("*"):
            if source.is_file() and "__pycache__" not in source.parts:
                _copy(source, env_purelib / source.relative_to(host))

    probe = f"""
try:
    import {PACKAGE}
except ModuleNotFoundError as error:
    print(error.name)
    raise
"""
    with pytest.raises(subprocess.CalledProcessError) as missing:
        _run(tmp_path, [*child, probe])
    assert missing.value.returncode == 1
    assert missing.value.stdout.strip() == PACKAGE
    reason = missing.value.stderr.splitlines()[-1]
    assert reason == f"ModuleNotFoundError: No module named '{PACKAGE}'"

    _run(tmp_path, [
        str(tools_python), "-I", "-B", "-m", "pip", "--isolated",
        "--disable-pip-version-check", "--no-cache-dir", "install", "--no-index",
        "--no-deps", "--no-build-isolation", "--no-compile", "--target",
        str(env_purelib), str(wheel),
    ])
    assert not list(env_purelib.glob("*.pth"))
    origin = json.loads((env_purelib / f"{RELEASE}.dist-info/direct_url.json").read_text())
    assert "dir_info" not in origin and origin["url"] == wheel.as_uri()
    with zipfile.ZipFile(wheel) as archive:
        for name in archive.namelist():
            if name.startswith(PACKAGE + "/"):
                installed = env_purelib / name
                assert installed.resolve() == installed
                assert installed.read_bytes() == archive.read(name), name
    smoke = json.loads(_run(tmp_path, [*child, SMOKE], timeout=20))
    smoke["before_install"] = reason
    smoke["wheel_sha256"] = origin["archive_info"]["hashes"]["sha256"]
    return smoke


TOPOLOGY = {
    "repeated_corner": ViolationKind.zero_area_triangle,
    "collinear": ViolationKind.zero_area_triangle,
    "three_face_edge": ViolationKind.edge_with_over_two_faces,
    "face_negative": ViolationKind.index_out_of_range,
    "face_n": ViolationKind.index_out_of_range,
}
CATEGORIES = (*TOPOLOGY, "source_negative", "source_n", "disconnected")


def _cases():
    rng = random.Random(SEED)
    for round_number in range(1, 9):
        for category in CATEGORIES:
            a, b = rng.randint(1, 8), rng.randint(1, 8)
            points = [(0, 0, 0), (a, 0, 0), (0, b, 0)]
            triangles = [(0, 1, 2)]
            if category == "repeated_corner":
                triangles[0] = (0, 1, 1)
            elif category == "collinear":
                points[2] = (a + b, 0, 0)
            elif category == "three_face_edge":
                points.extend([(0, -b, 0), (0, 0, b)])
                triangles.extend([(1, 0, 3), (0, 1, 4)])
            elif category == "disconnected":
                points.extend([(0, 0, 10), (b, 0, 10), (0, a, 10)])
                triangles.append((3, 4, 5))
            elif round_number % 2:
                # Vary n in both face and source range checks.
                points.append((a, b, 0))
                triangles.append((2, 1, 3))

            n = len(points)
            offset = [rng.randint(-50, 50) for _ in range(3)]
            remap = np.array(rng.sample(range(n), n), dtype=np.int32)
            vertices = np.empty((n, 3), dtype=np.float64)
            vertices[remap] = np.array(points) + offset
            faces = remap[triangles]
            # Set out-of-range indices after permutation to avoid negative indexing.
            if category.startswith("face_"):
                faces[0, 2] = -1 if category == "face_negative" else n
            sources = np.empty(0, dtype=np.int32)
            if category.startswith("source_"):
                sources = np.array([-1 if category == "source_negative" else n], dtype=np.int32)
            elif category == "disconnected":
                sources = np.array([remap[rng.randrange(3)]], dtype=np.int32)
            yield round_number, category, vertices, faces, sources


@contextmanager
def _case_context(label):
    """Keep the failing input identifiable even when pytest.raises sees no exception."""
    try:
        yield
    except (Exception, pytest.fail.Exception) as error:
        error.add_note(label)
        raise


def _check_distances(distances, vertices, faces, source):
    reachable, unreachable = faces
    expected = [math.dist(vertices[source], vertices[i]) for i in reachable]
    assert distances.shape == (len(vertices),) and distances.dtype == np.float64
    assert distances[source] == 0 and not np.isnan(distances).any()
    assert np.isfinite(distances[reachable]).all()
    assert np.max(np.abs(distances[reachable] - expected)) <= 1e-12
    assert np.isposinf(distances[unreachable]).all()


def test_activation_witness(tmp_path):
    abi = _instrumented_abi(tmp_path)
    _run(tmp_path, [sys.executable, "-I", "-B", "-m", "venv", str(tmp_path / "tools")])
    tools_python = tmp_path / "tools/bin/python"
    wheel, hashes = _distributions(tmp_path, tools_python)
    smoke = _install_and_solve(tmp_path, tools_python, wheel)
    assert smoke["wheel_sha256"] == hashes[wheel.name]
    library = tmp_path / smoke["paths"]["library"]

    passes = []
    for _ in range(2):
        counts = Counter()
        digest = hashlib.sha256()
        for round_number, category, vertices, faces, sources in _cases():
            label = f"seed={SEED} round={round_number} category={category}"
            digest.update(label.encode())
            for array in (vertices, faces, sources):
                digest.update(array.tobytes())
            with _case_context(label):
                if category in TOPOLOGY:
                    with pytest.raises(MeshValidationError) as invalid:
                        build_half_edge_mesh(vertices, faces)
                    kinds = [violation.kind for violation in invalid.value.violations]
                    assert TOPOLOGY[category] in kinds
                    digest.update(json.dumps(kinds).encode())
                elif category.startswith("source_"):
                    with pytest.raises(ValueError) as invalid:
                        exact_geodesic(vertices, faces, vs=sources, library_path=library)
                    message = str(invalid.value)
                    assert invalid.type is ValueError
                    assert message == f"vs must be in [0, {len(vertices)})"
                    digest.update(message.encode())
                else:
                    mesh = build_half_edge_mesh(vertices, faces)
                    assert mesh.component_count == 2
                    result = solve_v5_geodesics(mesh, sources, library_path=library)
                    assert result.library_path == library
                    wrapped = exact_geodesic(vertices, faces, vs=sources, library_path=library)
                    for distances in (result.distances, wrapped):
                        _check_distances(distances, vertices, faces, sources.item())
                        digest.update(distances.tobytes())
                    assert np.array_equal(result.distances, wrapped)
            counts[category] += 1
        assert counts.total() == 64 and counts == dict.fromkeys(CATEGORIES, 8)
        passes.append({
            "counts": dict(counts), "cases": counts.total(), "sha256": digest.hexdigest(),
        })
    assert passes[0] == passes[1]

    witness = {
        "abi": abi, "distributions": hashes, "installation": smoke,
        "seed": SEED, "passes": passes,
    }
    path = tmp_path / "packaging_release_witness.json"
    assert not path.exists()
    (tmp_path / "packaging_release_witness.json").write_text(
        json.dumps(witness, sort_keys=True, allow_nan=False), encoding="utf-8"
    )
    assert json.loads(path.read_text(encoding="utf-8")) == witness
