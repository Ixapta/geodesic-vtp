"""Distance parity contract, external comparator adapters and the offline oracle suite.

A comparator executable is a small driver, supplied by the caller, that is run as
``driver MESH.off SOURCES.txt DISTANCES.txt``. SOURCES holds one vertex index per line. The
driver writes DISTANCES as three header lines, ``version TEXT``, ``threads N`` and
``distances COUNT``, then one distance per vertex per line, ``inf`` when unreachable.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import time
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum, auto
from pathlib import Path

import numpy as np

from . import mesh_io, oracle_vtp
from .mesh_io import HalfEdgeMesh, MeshFormat

PARITY_LIMIT = 1e-10
ROUNDING = 1e-12
_OUTPUT = re.compile(r"version (\S.*)\nthreads ([1-9]\d*)\ndistances (\d+)\n((?:\S+\n)*)")


class ComparatorKind(StrEnum):
    vtp = auto()
    cgal_surface_mesh_shortest_path = auto()
    libigl_exact_geodesic = auto()
    in_repo_engine = auto()


class ComparatorStatus(StrEnum):
    measured = auto()
    not_installed = auto()
    failed = auto()


@dataclass(frozen=True, eq=False)
class ComparatorResult:
    """Evidence fields are all present when measured and all None otherwise.

    ``elapsed_ns`` is the wall time of the whole driver process, including its file access.
    """

    kind: ComparatorKind
    status: ComparatorStatus
    distances: np.ndarray | None = None
    version: str | None = None
    thread_count: int | None = None
    elapsed_ns: int | None = None

    def __post_init__(self) -> None:
        evidence = (self.distances, self.version, self.thread_count, self.elapsed_ns)
        measured = self.status == ComparatorStatus.measured
        if any((field is not None) != measured for field in evidence):
            raise ValueError(f"evidence does not match status {self.status.value}")


def parse_distance_text(text: str, vertex_count: int) -> tuple[str, int, np.ndarray]:
    """Read driver output into (version, thread count, distances), or raise ValueError."""
    match = _OUTPUT.fullmatch(text)
    if match is None or not int(match[3]) == len(match[4].split()) == vertex_count:
        raise ValueError(f"output must list {vertex_count} distances as documented")
    return match[1], int(match[2]), np.array([float(line) for line in match[4].split()])


def run_comparator(
    kind: ComparatorKind,
    executable: Path | None,
    mesh: HalfEdgeMesh,
    sources: Iterable[int],
    work_dir: Path,
    timeout_s: float = 600.0,
) -> ComparatorResult:
    """Run one external driver; only a clean, well-formed run yields numbers."""
    if executable is None or not (executable.is_file() and os.access(executable, os.X_OK)):
        return ComparatorResult(kind, ComparatorStatus.not_installed)
    files = [work_dir / name for name in ("mesh.off", "sources.txt", "distances.txt")]
    files[0].write_bytes(mesh_io.serialize_mesh(mesh, MeshFormat.off))
    files[1].write_text("".join(f"{int(s)}\n" for s in sources), encoding="ascii")
    files[2].unlink(missing_ok=True)
    command = [executable.resolve(), *files]
    try:
        begin = time.perf_counter_ns()
        subprocess.run(command, check=True, capture_output=True, timeout=timeout_s)
        elapsed = time.perf_counter_ns() - begin
        text = files[2].read_text(encoding="utf-8")
        version, threads, values = parse_distance_text(text, len(mesh.vertices))
    except (OSError, subprocess.SubprocessError, ValueError):
        return ComparatorResult(kind, ComparatorStatus.failed)
    return ComparatorResult(kind, ComparatorStatus.measured, values, version, threads, elapsed)


class ParityFault(StrEnum):
    wrong_shape = auto()
    nan_distance = auto()
    invalid_reference = auto()
    nonzero_source = auto()
    unreachable_mismatch = auto()
    relative_error = auto()


@dataclass(frozen=True)
class ParityReport:
    """``max_relative_error`` covers non-sources that are finite in both inputs."""

    passed: bool
    faults: tuple[ParityFault, ...]
    max_relative_error: float


def verify_distance_parity(reference: np.ndarray, candidate: np.ndarray) -> ParityReport:
    """Compare per-vertex distances; the sources are the vertices where the reference is 0."""
    ref, got = np.asarray(reference, dtype=np.float64), np.asarray(candidate, dtype=np.float64)
    if ref.ndim != 1 or got.shape != ref.shape:
        return ParityReport(False, (ParityFault.wrong_shape,), math.inf)
    source = ref == 0.0
    compared = np.isfinite(ref) & np.isfinite(got) & ~source
    others = ~compared & ~source
    errors = np.abs(got[compared] - ref[compared]) / np.abs(ref[compared])
    worst = float(errors.max(initial=0.0))
    checks = (
        (ParityFault.nan_distance, not np.isnan(np.concatenate((ref, got))).any()),
        (ParityFault.invalid_reference, source.any() and not (ref < 0.0).any()),
        (ParityFault.nonzero_source, (got[source] == 0.0).all()),
        (ParityFault.unreachable_mismatch, np.array_equal(ref[others], got[others])),
        (ParityFault.relative_error, worst < PARITY_LIMIT),
    )
    faults = tuple(fault for fault, holds in checks if not holds)
    return ParityReport(not faults, faults, worst)


@dataclass(frozen=True)
class SuiteCase:
    label: str
    mesh: HalfEdgeMesh
    source_count: int


@dataclass(frozen=True)
class OracleSuite:
    cases: tuple[SuiteCase, ...]
    executables: tuple[tuple[ComparatorKind, Path], ...] = ()
    dataset_directory: Path | None = None


@dataclass(frozen=True)
class SuiteReport:
    passed: bool
    witness_path: Path
    witness: dict


def default_suite() -> OracleSuite:
    saddle = mesh_io.saddle_mesh(2)
    rows = (
        ("tetrahedron", mesh_io.tetrahedron_mesh(), 4),
        ("octahedron", mesh_io.octahedron_mesh(), 6),
        ("cube", mesh_io.box_mesh(1, 1, 1), 8),
        ("box_1x1x2", mesh_io.box_mesh(1, 1, 2), 12),
        ("icosphere", mesh_io.icosphere_mesh(2), 6),
        ("torus", mesh_io.torus_mesh(20, 10, 1.0, 0.4), 6),
        ("saddle", saddle, 6),
        ("genus_two", mesh_io.genus_two_mesh(), 6),
        ("open_saddle", mesh_io.without_faces(saddle, range(16)), 6),
    )
    return OracleSuite(tuple(SuiteCase(*row) for row in rows))


def _run_case(case: SuiteCase) -> dict:
    mesh = case.mesh
    picks = np.linspace(0, len(mesh.vertices) - 1, min(case.source_count, len(mesh.vertices)))
    sources = picks.astype(int).tolist()
    results = [oracle_vtp.solve_reference_geodesics(mesh, (s,)) for s in sources]
    table = np.array([result.distances for result in results])
    graph = np.array([oracle_vtp.edge_graph_distances(mesh, (s,)) for s in sources])
    chord = np.linalg.norm(mesh.vertices[None] - mesh.vertices[sources][:, None], axis=2)
    bounded = (table >= chord * (1 - ROUNDING)) & (table <= graph * (1 + ROUNDING))
    mutual = table[:, sources]
    symmetry = [verify_distance_parity(a, b) for a, b in zip(mutual, mutual.T, strict=True)]
    exhaustive = []
    if len(mesh.triangles) <= oracle_vtp.MAX_BRUTEFORCE_TRIANGLES:
        brute = [oracle_vtp.solve_bruteforce_unfolding(mesh, s) for s in sources]
        exhaustive = [verify_distance_parity(a, b) for a, b in zip(brute, table, strict=True)]
    paths = [
        oracle_vtp.trace_path(result, v)
        for result in results
        for v in np.flatnonzero(np.isfinite(result.distances)).tolist()
    ]
    reports = [oracle_vtp.verify_path_unfolding(mesh, path) for path in paths]
    return {
        "label": case.label,
        "provenance": mesh.provenance.value,
        "triangles": len(mesh.triangles),
        "euler_characteristic": mesh.euler_characteristic,
        "boundary_loops": len(mesh.boundary_loops),
        "sources": sources,
        "distances_sha256": hashlib.sha256(table.astype("<f8").tobytes()).hexdigest(),
        "symmetry_error": max(p.max_relative_error for p in symmetry),
        "bruteforce_error": max((p.max_relative_error for p in exhaustive), default=None),
        "paths": len(paths),
        "paths_through_pseudo_sources": sum(len(p.vertices) > 2 for p in paths),
        "max_turning_angle": max(r.max_turning_angle for r in reports),
        "max_length_error": max(r.relative_length_error for r in reports),
        "merged_short_legs": sum(r.merged_short_legs for r in reports),
        "passed": bool(bounded.all()) and all(r.passed for r in symmetry + exhaustive + reports),
    }


def run_oracle_sota_suite(suite: OracleSuite, output_dir: Path) -> SuiteReport:
    """Run the generated cases, and any installed comparator on the first of them.

    The JSON witness holds no timings or paths, and says what was not installed or absent.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [_run_case(case) for case in suite.cases]
    mesh, executables = suite.cases[0].mesh, dict(suite.executables)
    reference = oracle_vtp.solve_reference_geodesics(mesh, (0,)).distances
    comparators, verdicts = {}, [row["passed"] for row in rows]
    for kind in ComparatorKind:
        result = run_comparator(kind, executables.get(kind), mesh, (0,), output_dir)
        parity = None
        if result.distances is not None:
            parity = verify_distance_parity(reference, result.distances).passed
            verdicts.append(parity)
        comparators[kind.value] = {"status": result.status.value, "parity": parity}
    datasets = {
        scan.title: mesh_io.resolve_benchmark(scan, suite.dataset_directory).status.value
        for scan in mesh_io.BENCHMARK_DESCRIPTORS
    }
    witness = {
        "schema": "oracle_sota_witness.v1",
        "cases": rows,
        "comparators": comparators,
        "datasets": datasets,
        "passed": all(verdicts),
    }
    path = output_dir / "oracle_sota_witness.json"
    text = json.dumps(witness, indent=1, sort_keys=True, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")
    return SuiteReport(witness["passed"], path, witness)
