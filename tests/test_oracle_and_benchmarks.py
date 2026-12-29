from __future__ import annotations

import json
import math
import re
import sys
import threading
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pytest

import geodesic_vtp as package
import geodesic_vtp.mesh_io as mesh_io
import geodesic_vtp.oracle_vtp as oracle
import geodesic_vtp.bench_contract as bench

LIMIT = 1e-10
box, parity = mesh_io.box_mesh, bench.verify_distance_parity
MeshFormat, ViolationKind = mesh_io.MeshFormat, mesh_io.ViolationKind
ComparatorKind, ComparatorStatus = bench.ComparatorKind, bench.ComparatorStatus
ParityFault = bench.ParityFault


def at(mesh, *point):
    (found,) = np.flatnonzero((mesh.vertices == point).all(axis=1))
    return int(found)


def solve(mesh, source):
    return oracle.solve_reference_geodesics(mesh, (source,)).distances


def close(value):
    return pytest.approx(value, rel=LIMIT, abs=0.0)


def test_analytic_anchors():
    cube, tall, octahedron = box(1, 1, 1), box(1, 1, 2), mesh_io.octahedron_mesh()
    assert solve(cube, at(cube, 0, 0, 0))[at(cube, 1, 1, 1)] == close(math.sqrt(5))
    assert solve(tall, at(tall, 0, 0, 0))[at(tall, 1, 1, 2)] == close(math.sqrt(8))
    antipode = np.argmin(octahedron.vertices @ octahedron.vertices[0])
    assert solve(octahedron, 0)[antipode] == close(math.sqrt(3))
    for source in range(4):
        assert solve(mesh_io.tetrahedron_mesh(), source) == close(1.0 - np.eye(4)[source])


def test_planar_faces_are_euclidean():
    mesh = box(4, 3, 2)
    points = mesh.vertices
    for source, p in enumerate(points):
        coplanar = ((points == p) & ((p == 0) | (p == (4, 3, 2)))).any(axis=1)
        chord = np.linalg.norm(points[coplanar] - p, axis=1)
        assert solve(mesh, source)[coplanar] == close(chord)


def test_reference_matches_bruteforce_on_perturbed_meshes():
    solids, saddles = (mesh_io.icosahedron_mesh(), box(1, 1, 2), mesh_io.octahedron_mesh()), 0
    for seed in range(12):
        rng, solid = np.random.default_rng(seed), solids[seed % 3]
        moved = solid.vertices + rng.normal(scale=0.3, size=solid.vertices.shape)
        mesh = mesh_io.build_half_edge_mesh(moved, solid.triangles)
        saddles += oracle.cone_angles(mesh).max() > 2 * math.pi + 1e-3
        for source in range(len(moved)):
            result = oracle.solve_reference_geodesics(mesh, (source,))
            assert parity(oracle.solve_bruteforce_unfolding(mesh, source), result.distances).passed
            paths = [oracle.trace_path(result, v) for v in range(len(moved))]
            assert all(oracle.verify_path_unfolding(mesh, path).passed for path in paths)
    assert saddles >= 3


def test_suite_runs_on_main_thread_with_identical_witnesses(tmp_path):
    assert package.__version__ == "0.1.0" and set(package.__all__) <= set(dir(package))
    assert threading.current_thread() is threading.main_thread()
    first = bench.run_oracle_sota_suite(bench.default_suite(), tmp_path / "a")
    second = bench.run_oracle_sota_suite(bench.default_suite(), tmp_path / "b")
    assert first.witness_path.read_bytes() == second.witness_path.read_bytes()
    witness = json.loads(first.witness_path.read_text(encoding="utf-8"))
    assert first.passed and witness == first.witness
    rows = {row["label"]: row for row in witness["cases"]}
    for row in rows.values():
        assert row["passed"] and row["paths"] > 0 and row["merged_short_legs"] >= 0
        assert row["triangles"] <= 1280 and row["provenance"] == "synthetic_generated"
        assert max(row["symmetry_error"], row["max_turning_angle"], row["max_length_error"]) < LIMIT
    expected = {"torus": 0, "genus_two": -2, "open_saddle": 1}
    euler = {label: row["euler_characteristic"] for label, row in rows.items()}
    assert len(rows) == 9 and euler == dict.fromkeys(rows, 2) | expected
    assert rows["saddle"]["paths_through_pseudo_sources"] > 0
    assert rows["open_saddle"]["boundary_loops"] == 1
    absent = {"status": "not_installed", "parity": None}
    assert witness["comparators"] == {kind.value: absent for kind in ComparatorKind}
    assert set(witness["datasets"].values()) == {"absent"}


def test_distances_follow_similarity_and_relabelling():
    mesh, rng = mesh_io.saddle_mesh(1), np.random.default_rng(5)
    turn, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    label = rng.permutation(len(mesh.vertices))
    moved = mesh.vertices[np.argsort(label)] @ (3.7 * np.linalg.det(turn) * turn.T) + (1, -2, 0.5)
    image = mesh_io.build_half_edge_mesh(moved, label[mesh.triangles])
    for source in range(0, len(label), 5):
        assert parity(3.7 * solve(mesh, source), solve(image, label[source])[label]).passed


def test_unreachable_and_multiple_sources():
    solid = mesh_io.octahedron_mesh()
    points = np.concatenate((solid.vertices, solid.vertices + 9))
    pair = mesh_io.build_half_edge_mesh(points, np.vstack((solid.triangles, solid.triangles + 6)))
    assert pair.component_count == 2 and np.isinf(solve(pair, 0)[6:]).all()
    both = oracle.solve_reference_geodesics(pair, (0, 7)).distances
    assert both == close(np.concatenate((solve(solid, 0), solve(solid, 1))))


def test_moved_crossing_is_rejected():
    mesh = mesh_io.icosphere_mesh(2)
    path = oracle.trace_path(oracle.solve_reference_geodesics(mesh, (0,)), 100)
    (strip,) = path.strips
    assert len(strip) >= 3 and oracle.verify_path_unfolding(mesh, path).passed
    for i, crossing in enumerate(strip):
        bent = (*strip[:i], crossing._replace(fraction=crossing.fraction + 1e-3), *strip[i + 1 :])
        report = oracle.verify_path_unfolding(mesh, replace(path, strips=(bent,)))
        assert not report.passed and oracle.PathFault.turning_angle in report.faults


def test_straight_but_longer_path_is_rejected_by_parity():
    # The straight route over the sides y = 0 and z = 2 has length sqrt(10), not sqrt(8).
    mesh = box(1, 1, 2)
    corners = mesh.vertices[mesh.triangles]
    on_route = (corners[..., 1] == 0).all(axis=1) | (corners[..., 2] == 2).all(axis=1)
    strip, kept = mesh_io.without_faces(mesh, np.flatnonzero(~on_route)), np.flatnonzero(on_route)
    start, end = at(mesh, 0, 0, 0), at(mesh, 1, 1, 2)
    detour = oracle.trace_path(oracle.solve_reference_geodesics(strip, (start,)), end)
    crossings = [c._replace(half_edge=3 * kept[c[0] // 3] + c[0] % 3) for c in detour.strips[0]]
    lifted = replace(detour, strips=(tuple(crossings),))
    assert lifted.length == close(math.sqrt(10))
    assert oracle.verify_path_unfolding(mesh, lifted).passed
    candidate = solve(mesh, start).copy()
    candidate[end] = lifted.length
    assert parity(solve(mesh, start), candidate).faults == (ParityFault.relative_error,)


@pytest.mark.parametrize(
    ("candidate", "fault"),
    [
        ([0, 1, 2 * (1 + 1e-9), np.inf], ParityFault.relative_error),
        ([1e-300, 1, 2, np.inf], ParityFault.nonzero_source),
        ([0, np.nan, 2, np.inf], ParityFault.nan_distance),
        ([0, 1, 2], ParityFault.wrong_shape),
        ([0, 1, np.inf, np.inf], ParityFault.unreachable_mismatch),
        ([0, 1, 2, 7], ParityFault.unreachable_mismatch),
    ],
)
def test_parity_rejects(candidate, fault):
    reference = np.array([0, 1, 2, np.inf])
    assert parity(reference, reference).passed
    report = parity(reference, candidate)
    assert not report.passed and fault in report.faults


@pytest.mark.parametrize("mesh_format", list(MeshFormat))
def test_round_trip(mesh_format, tmp_path):
    mesh = mesh_io.saddle_mesh(1)
    (tmp_path / "mesh").write_bytes(mesh_io.serialize_mesh(mesh, mesh_format))
    loaded = mesh_io.load_mesh(tmp_path / "mesh", mesh_format)
    assert np.array_equal(loaded.triangles, mesh.triangles)
    assert np.array_equal(loaded.vertices, mesh.vertices)


OFF, PLY, BINARY = (
    mesh_io.serialize_mesh(mesh_io.tetrahedron_mesh(), mesh_format)
    for mesh_format in (MeshFormat.off, MeshFormat.ply_ascii, MeshFormat.ply_binary_big_endian)
)


@pytest.mark.parametrize(
    ("data", "mesh_format"),
    [
        (OFF.replace(b"4 4 0", b"5 4 0"), MeshFormat.off),
        (PLY.replace(b"face 4", b"face 5"), MeshFormat.ply_ascii),
        (BINARY[:-1], MeshFormat.ply_binary_big_endian),
        (BINARY, MeshFormat.ply_binary_little_endian),
        (b"v 0 0 0\nv 1 0\nf 1 2 2\n", MeshFormat.obj),
    ],
)
def test_malformed_files_raise(data, mesh_format):
    with pytest.raises(mesh_io.MeshFormatError):
        mesh_io.read_triangle_arrays(data, mesh_format)


def test_ply_extra_properties_are_skipped():
    data = PLY.replace(b"double z", b"double z\nproperty float confidence")
    data = re.sub(rb"(?m)^(-?0.*)$", rb"\1 0.5", data)
    points, _ = mesh_io.read_triangle_arrays(data, MeshFormat.ply_ascii)
    assert np.array_equal(points, mesh_io.tetrahedron_mesh().vertices)


@pytest.mark.parametrize(
    ("faces", "kind"),
    [
        ([(0, 1, 9)], ViolationKind.index_out_of_range),
        ([(0, 1, 2), (1, 0, 3), (0, 1, 4)], ViolationKind.edge_with_over_two_faces),
        ([(0, 1, 2), (0, 3, 4)], ViolationKind.vertex_with_multiple_fans),
        ([(0, 1, 2), (0, 1, 3)], ViolationKind.inconsistent_orientation),
        ([(0, 1, 5)], ViolationKind.zero_area_triangle),
    ],
)
def test_invalid_connectivity_raises(faces, kind):
    points = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0, -1, -1), (2, 0, 0)])
    with pytest.raises(mesh_io.MeshValidationError) as caught:
        mesh_io.build_half_edge_mesh(points, np.array(faces))
    assert {violation.kind for violation in caught.value.violations} == {kind}


def test_benchmarks_are_local_and_never_substituted(tmp_path):
    scans = mesh_io.BENCHMARK_DESCRIPTORS
    titles = {scan.title.split()[0] for scan in scans}
    assert titles == {"Bunny", "Armadillo", "Dragon", "Lucy", "fsaverage", "Thingi10K"}
    found = [mesh_io.resolve_benchmark(scan, tmp_path) for scan in scans]
    assert all((r.status, r.mesh) == (mesh_io.DatasetStatus.absent, None) for r in found)
    (tmp_path / "scan").write_bytes(PLY)
    pinned = replace(scans[0], file_name="scan", vertex_count=4)
    with pytest.raises(mesh_io.DatasetCountError):
        mesh_io.resolve_benchmark(pinned, tmp_path)
    present = mesh_io.resolve_benchmark(replace(pinned, triangle_count=4), tmp_path)
    assert present.mesh.provenance == mesh_io.MeshProvenance.local_dataset_file


DRIVER = """#!{python} -IB
import sys
mesh, sources, out = sys.argv[1:]
count, near = int(open(mesh).read().split()[1]), int(open(sources).read())
rows = "".join(f"{{float(v != near)}}\\n" for v in range(count))
open(out, "w").write(f"version stub 1.2\\nthreads 1\\ndistances {{count}}\\n{{rows}}")
"""


def test_comparator_statuses(tmp_path):
    mesh = mesh_io.tetrahedron_mesh()
    run = partial(bench.run_comparator, mesh=mesh, sources=(2,), work_dir=tmp_path)
    for kind in ComparatorKind:
        for result in (run(kind, None), run(kind, tmp_path / "missing")):
            assert result.status == ComparatorStatus.not_installed
            assert result.distances is result.elapsed_ns is result.version is None
    driver = tmp_path / "driver"
    driver.write_text(DRIVER.format(python=sys.executable), encoding="utf-8")
    driver.chmod(0o755)
    measured = run(ComparatorKind.in_repo_engine, driver)
    assert (measured.status, measured.version) == (ComparatorStatus.measured, "stub 1.2")
    assert measured.thread_count == 1 and measured.elapsed_ns > 0
    assert parity(solve(mesh, 2), measured.distances).passed
    failed = run(ComparatorKind.vtp, Path(sys.executable))
    assert failed.status == ComparatorStatus.failed
    assert failed.distances is failed.elapsed_ns is None
    with pytest.raises(ValueError, match="evidence"):
        bench.ComparatorResult(ComparatorKind.vtp, ComparatorStatus.not_installed, elapsed_ns=1)


def test_malformed_comparator_text_raises():
    good = "version 6.0\nthreads 2\ndistances 3\n0\n1.5\ninf\n"
    assert bench.parse_distance_text(good, 3)[2].tolist() == [0.0, 1.5, math.inf]
    for bad in ("", good[:-4], good.replace("1.5", "x"), good.replace("threads 2\n", "")):
        with pytest.raises(ValueError):
            bench.parse_distance_text(bad, 3)
