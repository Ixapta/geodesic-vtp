"""Live v5 work budgets and prepared mesh ABI parity."""

import ctypes
import hashlib
import json

import numpy as np
import pytest

import geodesic_vtp as package
from geodesic_vtp import mesh_io, native_build, oracle_vtp, v5_engine
from geodesic_vtp.simd_engine import _native_mesh


@pytest.fixture(scope="module")
def library():
    return package.build_v5_library()


def digest(result):
    return hashlib.sha256(result.distances.tobytes()).hexdigest()


def relative_error(expected, actual):
    positive = np.isfinite(expected) & (expected > 0)
    np.testing.assert_array_equal(expected[~positive], actual[~positive])
    return np.max(np.abs(actual[positive] - expected[positive]) / expected[positive])


@pytest.mark.parametrize("shape,limits", [("torus", (115_000, 135_000)),
                                         ("sphere", (70_000, 74_000))])
def test_live_work_budget(library, tmp_path, shape, limits):
    mesh = (mesh_io.torus_mesh(64, 40, 2.0, 0.7) if shape == "torus"
            else mesh_io.icosphere_mesh(4))

    def solve(threads, **options):
        return package.solve_v5_geodesics(mesh, [0], package.V5EngineConfig(threads, **options),
                                          library)

    single, four, eight = (solve(threads) for threads in (1, 4, 8))
    for result, limit in zip((single, four), limits):
        assert result.stats["windows_propagated"] <= limit
    assert four.stats["parallel_substeps"] > 0
    assert digest(four) == digest(eight)
    assert relative_error(single.distances, four.distances) <= 1e-13

    if shape == "torus":
        strict = solve(4, case56_mode=package.Case56Mode.STRICT_NO_CASE56)
        assert relative_error(strict.distances, four.distances) <= 1e-13
        assert four.stats["pruned_by_pairs"] > 0
        assert four.stats["pruned_by_pairs"] != strict.stats["pruned_by_pairs"]
        retained = solve(4, retention=package.PathRetention.WITH_PATHS)
        assert retained.stats["parallel_substeps"] > 0
        reachable = np.flatnonzero(np.isfinite(retained.distances) & (retained.distances > 0))
        for index in np.linspace(0, len(reachable) - 1, 5, dtype=int):
            path = oracle_vtp.trace_path(retained.geodesics, int(reachable[index]))
            report = oracle_vtp.verify_path_unfolding(mesh, path)
            assert report.passed
            assert report.max_turning_angle < 1e-10
            assert report.relative_length_error < 1e-10

    audit = package.audit_v5_sources()
    assert audit == native_build.undefined_trig_symbols(library) == ()
    assert "warning" not in library.with_name("build.log").read_text().lower()
    witness = {
        "build_v5_library": library.name,
        "audit_v5_sources": audit,
        "solve_v5_geodesics": {str(run.threads): digest(run) for run in (single, four, eight)},
    }
    (tmp_path / "v5_witness.json").write_text(json.dumps(witness, sort_keys=True))


def test_small_mesh_fast_path_and_cache(library):
    mesh = mesh_io.box_mesh(1, 1, 1)
    cache = v5_engine._prepared_mesh
    cache.cache_clear()
    runs = [package.solve_v5_geodesics(mesh, [0], package.V5EngineConfig(threads), library)
            for threads in (1, 4, 8)]
    assert len({digest(run) for run in runs}) == 1
    for run in runs:
        assert run.stats["parallel_substeps"] == run.stats["supersteps"] == 0
    assert cache.cache_info().misses == 1
    assert cache.cache_info().hits == 2


def test_reusable_mesh_abi(library):
    mesh = mesh_io.icosphere_mesh(2)
    header, checked, bends = _native_mesh(mesh)
    abi = ctypes.CDLL(str(library))
    handle = ctypes.c_void_p()
    assert abi.geo_v5_mesh_create(header, ctypes.byref(handle)) == 0
    try:
        for roots in ([0], [2, 7]):
            sources = np.array(roots, dtype=np.int32)

            def call(solver, native_mesh):
                distances = np.empty(len(checked.vertices))
                stats = np.empty(len(v5_engine._STATS), dtype=np.int64)
                run = ctypes.c_void_p()
                assert solver(native_mesh, sources.ctypes, len(sources), 4, 1, 0,
                              distances.ctypes, stats.ctypes, ctypes.byref(run)) == 0
                assert not run
                return distances.tobytes(), stats.tobytes()

            assert call(abi.geo_v5_mesh_solve, handle) == call(abi.geo_v5_solve, header)
    finally:
        abi.geo_v5_mesh_destroy(handle)
