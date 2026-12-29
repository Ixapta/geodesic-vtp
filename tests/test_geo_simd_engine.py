import json
import math
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product
from unittest.mock import patch

import numpy as np
import pytest

from geodesic_vtp import mesh_io, oracle_vtp, bench_contract
from geodesic_vtp import native_build as nb
from geodesic_vtp import simd_engine as se
from geodesic_vtp.simd_engine import EngineConfig, solve_exact_geodesics_simd

TOLERANCE = 1e-10
MESHES = {
    "icosphere": mesh_io.icosphere_mesh(2),
    "torus": mesh_io.torus_mesh(16, 8, 2.0, 0.7),
    "saddle": mesh_io.saddle_mesh(2),
    "genus_two": mesh_io.genus_two_mesh(),
    "boundary": mesh_io.without_faces(mesh_io.icosphere_mesh(2), range(16)),
}
WITH_PATHS = EngineConfig(retention=se.RetentionMode.with_paths)
TARGET, ANCHOR = "src/engine/propagation.cpp", "self.movers.clear();"
MODES = nb.NativeBuildMode


def assert_close(expected, found):
    parity = bench_contract.verify_distance_parity(expected, found)
    assert parity.passed and parity.max_relative_error < TOLERANCE, parity.faults


def plant(root, code):
    # copyfile drops the modes: the checkout may be read-only.
    shutil.copytree(nb.NATIVE_ROOT, root, copy_function=shutil.copyfile)
    text = (root / TARGET).read_text()
    assert text.count(ANCHOR) == 1
    (root / TARGET).write_text(text.replace(ANCHOR, f"{ANCHOR}\n{code}"))
    return root


@pytest.fixture(scope="session")
def builds(tmp_path_factory):
    root = plant(tmp_path_factory.mktemp("x") / "native", "::operator delete(::operator new(1));")
    with ThreadPoolExecutor(4) as pool:
        planted = pool.submit(nb.build_native, MODES.alloc_audit, root)
        return {**dict(zip(MODES, pool.map(nb.build_native, MODES))), "planted": planted.result()}


def test_builds_are_silent_and_cached_under_tmpdir(builds):
    for build in builds.values():
        assert build.diagnostics == ""
        assert {"-std=c++20", "-Wall"} <= {*build.flags}
        assert build.directory.is_relative_to(tempfile.gettempdir())
    assert nb.build_native(MODES.release) == builds[MODES.release]
    assert builds[MODES.alloc_audit].directory != builds["planted"].directory
    with patch.object(nb.shutil, "which", return_value=None), pytest.raises(nb.MissingToolError):
        nb.build_native(MODES.release)


@pytest.mark.parametrize("mesh", MESHES.values(), ids=MESHES)
def test_engine_paths_and_baseline_match_the_reference(builds, mesh):
    last = len(mesh.vertices) - 1
    for sources in ([0], [last // 2, 0, last]):
        expected = oracle_vtp.solve_reference_geodesics(mesh, sources).distances
        result = solve_exact_geodesics_simd(mesh, sources, WITH_PATHS)
        assert_close(expected, result.distances)
        assert_close(expected, se.solve_scalar_baseline(mesh, sources))
        assert (result.distances[sources] == 0.0).all()
        for vertex in np.flatnonzero(np.isfinite(expected)).tolist():
            path = oracle_vtp.trace_path(result.geodesics, vertex)
            check = oracle_vtp.verify_path_unfolding(mesh, path)
            assert check.passed and check.max_turning_angle < TOLERANCE
            assert check.relative_length_error < TOLERANCE
            assert path.length == pytest.approx(result.distances[vertex], rel=TOLERANCE, abs=0.0)


def test_analytic_anchors(builds):
    for mesh, square in (
        (mesh_io.box_mesh(1, 1, 1), 5),
        (mesh_io.box_mesh(1, 1, 2), 8),
        (mesh_io.octahedron_mesh(), 3),
        (mesh_io.tetrahedron_mesh(), 1),
    ):
        corner = mesh.vertices.sum(axis=1).argmin()  # (0, 0, 0) on the boxes
        target = np.linalg.norm(mesh.vertices - mesh.vertices[corner], axis=1).argmax()
        found = solve_exact_geodesics_simd(mesh, [corner]).distances[target]
        assert found == pytest.approx(math.sqrt(square), rel=TOLERANCE, abs=0.0)


def test_every_configuration_agrees(builds):
    mesh, large = MESHES["genus_two"], mesh_io.icosphere_mesh(4)
    assert len(large.triangles) >= 5000
    reference = {
        mesh: oracle_vtp.solve_reference_geodesics(mesh, [0]).distances,
        large: se.solve_scalar_baseline(large, [0]),
    }
    ends = [*se.CONFIG_RANGES.values()][:3]  # width, slab, batch
    shapes = [*product([mesh], *ends), (large, 0.5, 256, 8)]
    seen = {}
    for (surface, *shape), threads, isa, backend in product(
        shapes, (1, 2, 4, 8), se.executable_isas(), se.ThreadBackend
    ):
        config = EngineConfig(*shape, threads, isa, backend=backend)
        result = solve_exact_geodesics_simd(surface, [0], config)
        assert_close(reference[surface], result.distances)
        data = result.distances.tobytes()
        assert seen.setdefault((surface, shape[0]), data) == data
        record, n = result.record, result.record.counters
        assert (record.isa, record.threads, record.config) == (isa, threads, config)
        assert n["duplicate_owner_writes"] == 0 < n["slab_growths"]
        assert n["windows_created"] == n["windows_clipped"] + n["windows_committed"]
        assert 0 < n["windows_committed"] == n["windows_propagated"] <= n["lane_slots"]
        assert len(record.slab_addresses) == 8 * n["slabs"] > 0
        assert all(address % 64 == 0 for address in record.slab_addresses)
    with pytest.raises(se.EngineCapacityError):
        solve_exact_geodesics_simd(mesh, [0], EngineConfig(window_limit=512))


def test_audits_detect_planted_constructs(builds, tmp_path):
    libraries = builds[MODES.release].directory
    assert nb.audit_engine_sources() == ()
    assert nb.undefined_trig_symbols(libraries / "engine") == ()
    assert nb.undefined_trig_symbols(libraries / "in_repo_scalar_vtp") != ()
    for name, code in (("sin", "std::sin(1.0); // cos(1)"), ("std::list", "std::list<int> x;")):
        (finding,) = nb.audit_engine_sources(plant(tmp_path / name, code))
        assert finding.startswith(f"{TARGET}:") and finding.endswith(f": {name}")


def test_audit_drivers(builds):
    with ThreadPoolExecutor(3) as pool:
        sanitized, counted, planted = pool.map(nb.run_driver, [*builds.values()][1:])
    assert (sanitized.exit_code, sanitized.diagnostics) == (0, ""), sanitized.output
    assert sanitized.leak_check in nb.LeakCheck
    assert (counted.exit_code, counted.propagation_allocations) == (0, 0), counted.output
    assert planted.propagation_allocations > 0


def test_unavailable_isa_is_refused_and_reported(builds):
    mesh, available = mesh_io.tetrahedron_mesh(), se.executable_isas()
    status = solve_exact_geodesics_simd(mesh, [0]).record.isa_status
    assert [isa for isa in status if status[isa] == "executed"] == [available[0]]
    missing = status.keys() - {*available}
    assert missing and se.IsaMode.scalar in available
    for isa in missing:
        assert status[isa] in ("compiled_not_executed", "not_compiled")
        with pytest.raises(se.IsaUnavailableError):
            solve_exact_geodesics_simd(mesh, [0], EngineConfig(isa=isa))


def test_invalid_input_never_reaches_native_code():
    mesh = mesh_io.tetrahedron_mesh()
    points, faces = mesh.vertices, mesh.triangles
    calls = [
        *((mesh, sources) for sources in ([-1], [4], [], [0.5], [True], [[0]])),
        (replace(mesh, vertices=np.where(points == points.max(), np.nan, points)), [0]),
        (replace(mesh, vertices=points.astype(np.float32)), [0]),
        (replace(mesh, triangles=faces.astype(np.int64)), [0]),
        (points, [0]),
        (mesh, [0], "fast"),
    ]
    with patch.object(se, "_libraries", side_effect=AssertionError):
        for call in calls:
            with pytest.raises(se.EngineInputError):
                solve_exact_geodesics_simd(*call)
    wrong = [(name, v) for name, (a, b) in se.CONFIG_RANGES.items() for v in (a - 1, b + 1)]
    wrong += [("bucket_width_factor", math.nan), ("slab_capacity", 24), ("clip_batch_width", 6)]
    for name, value in [*wrong, ("threads", 2.0), ("threads", True), ("isa", "avx2")]:
        with pytest.raises(se.EngineInputError):
            EngineConfig(**{name: value})


def test_activation_witness_is_deterministic(builds, tmp_path):
    def witness(name):
        record = {}
        for case, mesh in MESHES.items():
            result = solve_exact_geodesics_simd(mesh, [0], replace(WITH_PATHS, threads=4))
            record[case] = {
                "distances": result.distances.tobytes().hex(),
                "crossings": sum(len(p.half_edges) for p in result.geodesics.parents if p),
                "run": [result.record.isa, result.record.counters],
            }
        (tmp_path / name).write_text(json.dumps(record, sort_keys=True))
        return (tmp_path / name).read_bytes()

    with (
        patch.object(oracle_vtp, "solve_reference_geodesics", side_effect=AssertionError),
        patch.object(se, "solve_scalar_baseline", side_effect=AssertionError),
    ):
        assert witness("first.json") == witness("second.json")
