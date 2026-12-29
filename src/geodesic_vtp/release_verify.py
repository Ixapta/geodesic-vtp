"""Release regression checks and synthetic benchmark reports."""

import hashlib
import importlib.util
import json
import math
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from .libigl_compat import exact_geodesic, exact_geodesic_path
from .mesh_io import genus_two_mesh, icosphere_mesh, saddle_mesh, torus_mesh, without_faces
from .native_build import undefined_trig_symbols
from .oracle_vtp import solve_reference_geodesics, verify_path_unfolding
from .simd_engine import solve_scalar_baseline
from .v5_engine import Case56Mode, V5EngineConfig, audit_v5_sources, build_v5_library, solve_v5_geodesics


class RegressionMode(StrEnum):
    OFFLINE_TIER1 = "offline-tier1"
    LIVE_COMPARATORS = "live-comparators"


class RegressionStatus(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    COMPARATOR_UNAVAILABLE = "comparator-unavailable"


class ReproMode(StrEnum):
    OFFLINE_SMOKE = "offline-smoke"
    LIVE_COMPARATORS = "live-comparators"


class ComparatorProvenance(StrEnum):
    OFFLINE_REFERENCE_ONLY = "offline-reference-only"
    RECORDED_LIVE = "recorded-live"


@dataclass(frozen=True)
class RecordedMeasurement:
    mesh: str
    faces_thousands: float
    v5_ms: float
    vtp_speedup: float
    libigl_speedup: str
    cgal_speedup: str
    source: int | None = None


@dataclass(frozen=True)
class RecordedBaselineTable:
    provenance: str
    measurements: tuple[RecordedMeasurement, ...]
    case5_overestimate_percent: float = 1.74
    corrected_vertices: int = 590
    strict_relative_error_bound: float = 2.60e-15
    trig_symbols: tuple[str, ...] = ()
    sanitizer_result: str = "ASan/UBSan/LSan clean"
    determinism_result: str = "bitwise 4T == 8T"


RECORDED_BASELINES = RecordedBaselineTable(
    "Recorded reference measurements, AMD EPYC Zen 3, 8 cores",
    (
        RecordedMeasurement("bunny_70k", 69.5, 60.8, 3.87, "117x", "82x"),
        RecordedMeasurement("dragon_200k", 193.6, 148.9, 4.30, "254x", "49x"),
        RecordedMeasurement("aniso_terrain_204k", 203.5, 554.0, 2.17, ">217x", ">325x"),
        RecordedMeasurement("armadillo_346k", 345.9, 198.5, 6.08, "495x", "183x"),
        RecordedMeasurement("dragon_871k", 870.8, 923.7, 4.64, ">130x", ">240x", 0),
        RecordedMeasurement("dragon_871k", 870.8, 748.5, 5.79, ">130x", ">240x", 145615),
    ),
)


@dataclass(frozen=True)
class MeshReplay:
    mesh: str
    vertices: int
    faces: int
    sources: tuple[int, ...]
    distance_sha256: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class BenchmarkRow:
    replay: MeshReplay
    timings_seconds: tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class ReproReport:
    mode: ReproMode
    status: RegressionStatus
    provenance: ComparatorProvenance | None
    replay_sha256: str
    rows: tuple[BenchmarkRow, ...] = ()

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, allow_nan=False)


@dataclass(frozen=True)
class RegressionReport:
    mode: RegressionMode
    status: RegressionStatus
    replay_sha256: str
    saddle_apex_max_rel_err: float | None = None
    oracle_max_rel_err: float | None = None
    max_turning_angle: float | None = None
    thread_digests: tuple[str, ...] = ()
    trig_symbols: tuple[str, ...] = ()
    performance_faces: int | None = None
    timings_seconds: tuple[tuple[str, float], ...] = ()
    speedup_vs_scalar: float | None = None
    failures: tuple[str, ...] = ()
    live_comparators: ReproReport | None = None
    torus_windows_1t: int | None = None
    torus_windows_4t: int | None = None
    max_torus_windows_1t: int | None = None
    max_torus_windows_4t: int | None = None

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, allow_nan=False)


def _digest(distances):
    return hashlib.sha256(np.asarray(distances, dtype="<f8").tobytes()).hexdigest()


def _replay_sha256(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _relative_error(reference, candidate):
    if reference.shape != candidate.shape:
        return None
    if np.isnan(reference).any() or np.isnan(candidate).any():
        return None
    compared = np.isfinite(reference) & (reference != 0.0)
    if not np.array_equal(reference[~compared], candidate[~compared]):
        return None
    errors = np.abs((candidate[compared] - reference[compared]) / reference[compared])
    worst = float(errors.max(initial=0.0))
    return worst if math.isfinite(worst) else None


def _solve_v5(mesh, sources, library, threads=1, case56=Case56Mode.SADDLE_SAFE_EXACT):
    config = V5EngineConfig(threads, case56)
    return solve_v5_geodesics(mesh, sources, config, library).distances


def _benchmark_row(name, mesh, sources, solvers):
    timings, digests = [], []
    for label, solve in solvers:
        distances = solve()
        samples = []
        for _ in range(3):
            start = perf_counter()
            solve()
            samples.append(perf_counter() - start)
        timings.append((label, median(samples)))
        digests.append((label, _digest(distances)))
    return BenchmarkRow(
        MeshReplay(name, len(mesh.vertices), len(mesh.triangles), tuple(sources), tuple(digests)),
        tuple(timings),
    )


def run_repro_benchmark(
    mode: ReproMode = ReproMode.OFFLINE_SMOKE,
    threads: int = 4,
    library_path: Path | None = None,
) -> ReproReport:
    """Measure synthetic workloads with explicit comparator provenance."""
    mode = ReproMode(mode)
    V5EngineConfig(threads)
    provenance = ComparatorProvenance.OFFLINE_REFERENCE_ONLY
    external = None
    if mode is ReproMode.LIVE_COMPARATORS:
        if importlib.util.find_spec("igl") is not None:
            import igl

            external = getattr(igl, "exact_geodesic", None)
        if external is None:
            status = RegressionStatus.COMPARATOR_UNAVAILABLE
            return ReproReport(mode, status, None, _replay_sha256((mode, status)))
        provenance = ComparatorProvenance.RECORDED_LIVE
    library = build_v5_library() if library_path is None else Path(library_path)
    rows = []
    for level in (2, 4):
        mesh, sources = icosphere_mesh(level), [0]
        solvers = [
            ("v5 1T", lambda: _solve_v5(mesh, sources, library)),
            (f"v5 {threads}T requested", lambda: _solve_v5(mesh, sources, library, threads)),
            ("in_repo_scalar_vtp", lambda: solve_scalar_baseline(mesh, sources)),
        ]
        if level == 2:
            solvers.append(("oracle_vtp", lambda: solve_reference_geodesics(mesh, sources).distances))
        if external is not None:
            solvers.append(("libigl", lambda: np.ravel(external(
                mesh.vertices, mesh.triangles, np.asarray(sources, dtype=np.int32),
                np.empty(0, dtype=np.int32), np.arange(len(mesh.vertices), dtype=np.int32),
                np.empty(0, dtype=np.int32),
            ))))
        rows.append(_benchmark_row(f"icosphere-level-{level}", mesh, sources, solvers))
    replay = _replay_sha256((mode, provenance, [asdict(row.replay) for row in rows]))
    return ReproReport(mode, RegressionStatus.PASS, provenance, replay, tuple(rows))


def render_repro_markdown(report: ReproReport) -> str:
    provenance = report.provenance if report.provenance is not None else "unavailable"
    lines = [
        f"Status **{report.status}** · ComparatorProvenance **{provenance}**",
        "",
        "| Mesh | Vertices | Triangles | Solver | Median ms |",
        "| --- | ---: | ---: | --- | ---: |",
    ]
    for row in report.rows:
        mesh = row.replay
        for solver, seconds in row.timings_seconds:
            lines.append(
                f"| {mesh.mesh} | {mesh.vertices} | {mesh.faces} | {solver} | {seconds * 1000:.3f} |"
            )
    return "\n".join(lines)


def verify_package_regression(
    mode: RegressionMode = RegressionMode.OFFLINE_TIER1,
    library_path: Path | None = None,
    min_speedup_vs_scalar: float = 1.0,
    max_torus_windows_1t: int = 115_000,
    max_torus_windows_4t: int = 135_000,
) -> RegressionReport:
    """Gate v5 correctness, repeatability, trig references, window counts, and same-host speed."""
    mode = RegressionMode(mode)
    if not (math.isfinite(min_speedup_vs_scalar) and min_speedup_vs_scalar > 0):
        raise ValueError("minimum speedup must be finite and positive")
    ceilings = {1: max_torus_windows_1t, 4: max_torus_windows_4t}
    for ceiling in ceilings.values():
        if not (type(ceiling) is int and ceiling > 0):
            raise ValueError("torus window ceilings must be positive integers")
    live = None
    if mode is RegressionMode.LIVE_COMPARATORS:
        live = run_repro_benchmark(ReproMode.LIVE_COMPARATORS, library_path=library_path)
        if live.status is RegressionStatus.COMPARATOR_UNAVAILABLE:
            return RegressionReport(mode, live.status, live.replay_sha256, live_comparators=live)

    library = build_v5_library() if library_path is None else Path(library_path)
    sphere = icosphere_mesh(2)
    cases = (
        ("saddle", saddle_mesh(2)),
        ("genus-two", genus_two_mesh()),
        ("torus", torus_mesh(16, 8, 2.0, 0.7)),
        ("icosphere", sphere),
        ("boundary", without_faces(sphere, range(16))),
    )
    failures, replay = [], []
    strict_errors, oracle_errors, angles = [], [], []
    for name, mesh in cases:
        sources = [0]
        candidate = exact_geodesic(mesh.vertices, mesh.triangles, sources, library_path=library)
        strict = _solve_v5(mesh, sources, library, case56=Case56Mode.STRICT_NO_CASE56)
        reference = solve_reference_geodesics(mesh, sources).distances
        for label, expected, limit, errors in (
            ("strict Case 5/6", strict, 1e-13, strict_errors),
            ("oracle", reference, 1e-12, oracle_errors),
        ):
            error = _relative_error(expected, candidate)
            errors.append(error)
            if error is None:
                failures.append(f"{name}: invalid {label} distances")
            elif error > limit:
                failures.append(f"{name}: {label} relative error {error:.3g}")
        target = int(np.argmax(np.where(np.isfinite(reference), reference, -1)))
        path = exact_geodesic_path(mesh.vertices, mesh.triangles, 0, target, library_path=library)
        unfolded = verify_path_unfolding(mesh, path)
        angle = unfolded.max_turning_angle
        angles.append(angle if math.isfinite(angle) else None)
        if not unfolded.passed:
            failures.append(f"{name}: path unfolding failed")
        if not angle < 1e-10:
            failures.append(f"{name}: path turning angle exceeds tolerance")
        replay.append(asdict(MeshReplay(
            name, len(mesh.vertices), len(mesh.triangles), tuple(sources),
            tuple((label, _digest(distances)) for label, distances in (
                ("v5", candidate), ("strict", strict), ("oracle", reference),
            )),
        )))

    mesh, sources = icosphere_mesh(4), [0, 99]
    digests = tuple(_digest(_solve_v5(mesh, sources, library, threads)) for threads in (4, 8, 4, 8))
    if len(set(digests)) != 1:
        failures.append("4T and 8T repeated distance digests differ")
    torus, windows, torus_digests = torus_mesh(64, 40, 2.0, 0.7), {}, []
    for threads, ceiling in ceilings.items():
        solved = solve_v5_geodesics(torus, [0], V5EngineConfig(threads), library)
        windows[threads] = solved.stats["windows_propagated"]
        torus_digests.append(_digest(solved.distances))
        if windows[threads] > ceiling:
            failures.append(f"torus {threads}T propagated {windows[threads]} windows, limit {ceiling}")
    trig = audit_v5_sources() + undefined_trig_symbols(library)
    if trig:
        failures.append("trig audit found forbidden references")
    performance = _benchmark_row("icosphere-level-4", mesh, sources, (
        ("v5 1T", lambda: _solve_v5(mesh, sources, library)),
        ("in_repo_scalar_vtp", lambda: solve_scalar_baseline(mesh, sources)),
    ))
    (_, v5_sec), (_, scalar_sec) = performance.timings_seconds
    speedup = scalar_sec / v5_sec
    if speedup < min_speedup_vs_scalar:
        failures.append("v5 missed the same-host scalar speedup floor")
    status = RegressionStatus.FAIL if failures else RegressionStatus.PASS
    digest = _replay_sha256((
        mode, replay, digests, torus_digests, trig, asdict(performance.replay),
        live.replay_sha256 if live is not None else None,
    ))
    return RegressionReport(
        mode=mode, status=status, replay_sha256=digest,
        saddle_apex_max_rel_err=max(strict_errors) if None not in strict_errors else None,
        oracle_max_rel_err=max(oracle_errors) if None not in oracle_errors else None,
        max_turning_angle=max(angles) if None not in angles else None,
        thread_digests=digests, trig_symbols=trig, performance_faces=performance.replay.faces,
        timings_seconds=performance.timings_seconds, speedup_vs_scalar=speedup, failures=tuple(failures),
        live_comparators=live, torus_windows_1t=windows[1], torus_windows_4t=windows[4],
        max_torus_windows_1t=max_torus_windows_1t, max_torus_windows_4t=max_torus_windows_4t,
    )
