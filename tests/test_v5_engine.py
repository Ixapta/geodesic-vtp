"""v5 engine."""

import hashlib
import json
import threading
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

import geodesic_vtp as package
from geodesic_vtp import mesh_io, native_build, oracle_vtp, v5_engine
from geodesic_vtp.simd_engine import EngineInputError

audit, build = package.audit_v5_sources, package.build_v5_library
solve, Config = package.solve_v5_geodesics, package.V5EngineConfig
STRICT, PATHS = package.Case56Mode.STRICT_NO_CASE56, package.PathRetention.WITH_PATHS

ANCHORS = [(mesh_io.box_mesh(1, 1, 1), 5.0), (mesh_io.box_mesh(1, 1, 2), 8.0)]
ANCHORS += [(mesh_io.octahedron_mesh(), 3.0), (mesh_io.tetrahedron_mesh(), 1.0)]
BALL = mesh_io.icosphere_mesh(2)
MESHES = [BALL, mesh_io.without_faces(BALL, range(16)), mesh_io.torus_mesh(16, 8, 2.0, 0.7)]
MESHES += [mesh_io.saddle_mesh(2), mesh_io.genus_two_mesh()]
# Has near-ties.
TIED = MESHES[-1].vertices + np.random.default_rng(8).normal(scale=1e-5, size=(48, 3))
TIED = mesh_io.build_half_edge_mesh(TIED, MESHES[-1].triangles)
QUERIES = [(m, s) for m in MESHES for s in ([0], [1, len(m.vertices) // 3, len(m.vertices) - 1])]


@pytest.fixture(scope="module")
def library():
    return build()


def digest(result):
    return hashlib.sha256(result.distances.tobytes()).hexdigest()


def worst_error(expected, found):
    reached = np.isfinite(expected) & (expected > 0.0)
    assert np.array_equal(expected[~reached], found[~reached])
    return np.max(np.abs(found - expected)[reached] / expected[reached])


def test_analytic_anchors(library):
    for mesh, squared in ANCHORS:
        corner = int(np.argmin(mesh.vertices.sum(axis=1)))
        far = np.argmax(np.linalg.norm(mesh.vertices - mesh.vertices[corner], axis=1))
        found = solve(mesh, [corner], library_path=library).distances[far]
        assert found == pytest.approx(np.sqrt(squared), rel=1e-12)


def test_oracle_and_strict_mode_parity(library):
    crossings = 0
    for mesh, sources in QUERIES:
        expected = oracle_vtp.solve_reference_geodesics(mesh, sources).distances
        for threads in (1, 4):
            found = solve(mesh, sources, Config(threads), library)
            plain = solve(mesh, sources, Config(threads, STRICT), library)
            assert worst_error(expected, found.distances) < 1e-12
            assert worst_error(plain.distances, found.distances) < 1e-13
            created, *fates = list(found.stats.values())[:5]
            assert created == sum(fates)
            crossings += found.stats["pruned_by_pairs"] != plain.stats["pruned_by_pairs"]
    assert crossings > 0


def test_paths_unfold_straight(library):
    for mesh, sources in QUERIES:
        for threads in (1, 4):
            found = solve(mesh, sources, Config(threads, retention=PATHS), library).geodesics
            for vertex in np.flatnonzero(np.isfinite(found.distances))[::7]:
                path = oracle_vtp.trace_path(found, int(vertex))
                report = oracle_vtp.verify_path_unfolding(mesh, path)
                assert report.passed and report.max_turning_angle < 1e-10
                assert report.relative_length_error < 1e-10


def test_thread_counts_agree(library):
    for mesh, sources in [*QUERIES, (TIED, [0]), (mesh_io.icosphere_mesh(4), [0, 99])]:
        runs = [solve(mesh, sources, Config(threads), library) for threads in (4, 8, 4, 8)]
        assert len(set(map(digest, runs))) == 1
        single = solve(mesh, sources, library_path=library)
        assert worst_error(runs[0].distances, single.distances) < 1e-13
    assert runs[0].stats["parallel_substeps"] > 0


def test_invalid_input_never_reaches_native_code():
    for fields in [(0,), (17,), (2.0,), (1, "strict_no_case56"), (1, STRICT, 1)]:
        with pytest.raises(EngineInputError):
            Config(*fields)
    with pytest.raises(EngineInputError):
        build("cmake")
    broken = replace(BALL, vertices=np.where(BALL.vertices > 0.9, np.nan, BALL.vertices))
    queries = [(BALL, s) for s in ([], [-1], [len(BALL.vertices)], [0.5])]
    with patch.object(v5_engine, "_load", side_effect=AssertionError("native code reached")):
        for query in [*queries, (broken, [0]), (BALL, [0], "fast")]:
            with pytest.raises(EngineInputError):
                solve(*query)


def test_audits(library, tmp_path):
    assert audit() == native_build.audit_engine_sources() == ()
    assert native_build.undefined_trig_symbols(library) == ()
    (tmp_path / "include").mkdir()
    (tmp_path / "src/v5").mkdir(parents=True)
    (tmp_path / "include/geo_v5_abi.h").write_text("// tan(x)\nstd::list<int> a;\n")
    (tmp_path / "src/v5/a.cpp").write_text("std::cos(1);")
    assert audit(tmp_path) == ("include/geo_v5_abi.h:2: std::list", "src/v5/a.cpp:1: cos")


def test_cmake_builds_out_of_tree(tmp_path):
    def files():
        return {p: p.stat().st_mtime_ns for p in native_build.NATIVE_ROOT.rglob("*")}

    before = files()
    with patch("tempfile.tempdir", str(tmp_path)):
        built = build(package.V5BuildSystem.CMAKE, 1)
    assert files() == before and built.is_relative_to(tmp_path)
    assert "warning" not in (built.parent / "build.log").read_text().lower()
    assert solve(BALL, [0], library_path=built).library_path == built


def test_activation_witness(tmp_path):
    assert threading.current_thread() is threading.main_thread()
    assert package.__version__ == "0.1.0"
    for name in ("first.json", "second.json"):
        witness = {"build_v5_library": (built := build()).name, "audit_v5_sources": audit()}
        witness["solve_v5_geodesics"] = digest(solve(BALL, [0], Config(4), built))
        (tmp_path / name).write_text(json.dumps(witness, sort_keys=True))
    assert (tmp_path / "first.json").read_bytes() == (tmp_path / "second.json").read_bytes()
