"""Exact geodesic distances and paths from the native window engine."""

from __future__ import annotations

import ctypes
import struct
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum, auto
from functools import lru_cache

import numpy as np

from .mesh_io import HalfEdgeMesh, build_half_edge_mesh
from .native_build import NativeBuildMode, build_native
from .oracle_vtp import GeodesicResult, ParentRecord, pseudo_source_mask

CONFIG_RANGES = {
    "bucket_width_factor": (0.25, 16.0),
    "slab_capacity": (16, 4096),  # in steps of 16
    "clip_batch_width": (4, 8),  # in steps of 4
    "threads": (1, 8),
    "window_limit": (1, 2**31 - 1),
}
# As in geo_counter. Clip-lane occupancy is windows_propagated / lane_slots.
_COUNTERS = """windows_created windows_clipped windows_committed windows_propagated lane_slots
duplicate_owner_writes threads_used bucket_phases slab_growths slabs""".split()


class IsaMode(StrEnum):  # as in geo_isa; its auto shadows auto()
    auto = "auto"
    scalar = "scalar"
    avx2 = "avx2"
    avx512 = "avx512"
    neon = "neon"


class ThreadBackend(StrEnum):
    std_thread = auto()
    openmp = auto()


class RetentionMode(StrEnum):
    distances_only = auto()
    with_paths = auto()


class IsaStatus(StrEnum):
    not_compiled = auto()
    compiled_not_executed = auto()
    executed = auto()


class EngineInputError(ValueError):
    """Input was rejected before any native call."""


class EngineError(RuntimeError):
    """The native engine failed."""


class IsaUnavailableError(EngineError):
    """The host cannot execute the requested instruction set."""


class EngineCapacityError(EngineError):
    """The run needed more windows than the limit."""


# For geo_status 1 to 5.
_FAILURES = (EngineError, IsaUnavailableError, EngineCapacityError, EngineError, EngineError)


def _checked(status: int) -> None:
    if status != 0:
        raise _FAILURES[status - 1](f"geo_status {status}")


def _require(condition: object, message: str) -> None:
    if not condition:
        raise EngineInputError(message)


@dataclass(frozen=True)
class EngineConfig:
    bucket_width_factor: float = 0.5  # in mean edge lengths
    slab_capacity: int = 256
    clip_batch_width: int = 8
    threads: int = 1
    isa: IsaMode = IsaMode.auto
    retention: RetentionMode = RetentionMode.distances_only
    backend: ThreadBackend = ThreadBackend.std_thread
    window_limit: int = 2**26  # windows held at once

    def __post_init__(self) -> None:
        whole = (self.slab_capacity, self.clip_batch_width, self.threads, self.window_limit)
        _require({*map(type, whole)} == {int}, "counts must be integers")
        _require(type(self.bucket_width_factor) in (int, float), "the width must be a number")
        for name, (low, high) in CONFIG_RANGES.items():
            _require(low <= getattr(self, name) <= high, f"{name} must be in [{low}, {high}]")
        steps = self.slab_capacity % 16, self.clip_batch_width % 4
        _require(steps == (0, 0), "sizes must be multiples of 16 and 4")
        modes = (type(self.isa), type(self.retention), type(self.backend))
        _require(modes == (IsaMode, RetentionMode, ThreadBackend), "modes must be enum members")


@lru_cache(maxsize=1)
def _libraries() -> tuple[ctypes.CDLL, ...]:
    root = build_native(NativeBuildMode.release).directory
    return tuple(ctypes.CDLL(str(root / name)) for name in ("engine", "in_repo_scalar_vtp"))


@lru_cache(maxsize=8)
def _native_mesh(mesh: HalfEdgeMesh) -> tuple[bytes, HalfEdgeMesh, np.ndarray]:
    """The geo_mesh header and the owners of its arrays."""
    m = build_half_edge_mesh(mesh.vertices, mesh.triangles)  # checks the topology again
    bends = pseudo_source_mask(m).astype(np.uint8)
    arrays = (m.next_half_edge, m.twin, m.origin, m.edge_length, bends)
    addresses = (array.ctypes.data for array in arrays)
    return struct.pack("=2i5Q", len(m.vertices), len(m.origin), *addresses), m, bends


def _checked_input(mesh: HalfEdgeMesh, sources: Iterable[int]) -> tuple[tuple, np.ndarray]:
    _require(isinstance(mesh, HalfEdgeMesh), "mesh must be a HalfEdgeMesh")
    dtypes = mesh.vertices.dtype, mesh.triangles.dtype
    _require(dtypes == (np.float64, np.int32), "a mesh needs float64 vertices and int32 triangles")
    _require(np.isfinite(mesh.vertices).all(), "coordinates must be finite")
    chosen = np.asarray(sources if isinstance(sources, np.ndarray) else list(sources))
    _require(chosen.ndim == 1 and chosen.size > 0, "sources must be a non-empty sequence")
    _require(chosen.dtype.kind in "iu", "sources must be integers")
    inside = chosen.min() >= 0 and chosen.max() < len(mesh.vertices)
    _require(inside, f"sources must be in [0, {len(mesh.vertices)})")
    return _native_mesh(mesh), np.unique(chosen).astype(np.int32)


@dataclass(frozen=True)
class EngineRunRecord:
    isa: IsaMode
    threads: int
    config: EngineConfig
    isa_status: dict[IsaMode, IsaStatus]
    counters: dict[str, int]
    slab_addresses: tuple[int, ...]  # of all their arrays


@dataclass(frozen=True, eq=False)
class EngineResult:
    distances: np.ndarray  # inf where no source reaches
    record: EngineRunRecord
    geodesics: GeodesicResult | None  # if paths are retained


_ISAS = tuple(IsaMode)[1:]


def _isa_states() -> dict[IsaMode, int]:
    state = _libraries()[0].geo_isa_state
    return {isa: state(code) for code, isa in enumerate(_ISAS)}


def executable_isas() -> tuple[IsaMode, ...]:
    """The instruction sets this host can run, widest first; ``auto`` takes the first."""
    return tuple(isa for isa, state in _isa_states().items() if state == 2)[::-1]


def _parent_record(link: int, records: list[list[int]]) -> ParentRecord | None:
    strip = []
    while link >= 0:
        half, link = records[link]
        strip.append(half)
    # Sources and unreached vertices have none.
    return None if link == -(2**31) else ParentRecord(-1 - link, tuple(strip[::-1]))


def solve_exact_geodesics_simd(
    mesh: HalfEdgeMesh, sources: Iterable[int], config: EngineConfig = EngineConfig()
) -> EngineResult:
    """Exact distance from the nearest source to every vertex."""
    _require(isinstance(config, EngineConfig), "config must be an EngineConfig")
    (header, *owners), roots = _checked_input(mesh, sources)
    library, available = _libraries()[0], executable_isas()
    isa = available[0] if config.isa is IsaMode.auto else config.isa
    if isa not in available:
        raise IsaUnavailableError(f"this host cannot execute {isa}")
    keeps_paths = config.retention is RetentionMode.with_paths
    sizes = config.window_limit, config.slab_capacity, config.clip_batch_width, config.threads
    modes = _ISAS.index(isa), config.backend is ThreadBackend.openmp, keeps_paths
    settings = struct.pack("=dq6i", config.bucket_width_factor, *sizes, *modes)
    distances = np.empty(len(mesh.vertices))
    tally = np.zeros(len(_COUNTERS) + 8, np.int64)  # and eight batch tails
    given, run = (header, roots.ctypes, len(roots), settings), ctypes.c_void_p()
    out = distances.ctypes, tally.ctypes, ctypes.byref(run)
    _checked(library.geo_engine_solve(*given, *out))
    n = dict(zip(_COUNTERS, tally.tolist()))
    slabs, links = np.empty(8 * n["slabs"], np.uint64), np.empty(len(distances), np.int32)
    records = np.empty((n["windows_committed"] * keeps_paths, 2), np.int32)
    library.geo_run_finish(run, slabs.ctypes, links.ctypes, records.ctypes)
    distances.setflags(write=False)
    status = {name: tuple(IsaStatus)[min(state, 1)] for name, state in _isa_states().items()}
    status[isa] = IsaStatus.executed
    record = EngineRunRecord(isa, n["threads_used"], config, status, n, tuple(slabs.tolist()))
    if not keeps_paths:
        return EngineResult(distances, record, None)
    strips = records.tolist()
    parents = tuple(_parent_record(link, strips) for link in links.tolist())
    work = n["windows_created"], n["windows_clipped"]
    paths = GeodesicResult(owners[0], tuple(roots.tolist()), distances, parents, *work)
    return EngineResult(distances, record, paths)


def solve_scalar_baseline(mesh: HalfEdgeMesh, sources: Iterable[int]) -> np.ndarray:
    """Distances from ``in_repo_scalar_vtp``, for comparison only."""
    (header, *owners), roots = _checked_input(mesh, sources)
    distances = np.empty(len(mesh.vertices))
    solve = _libraries()[1].geo_scalar_vtp_solve
    _checked(solve(header, roots.ctypes, len(roots), distances.ctypes))
    return distances
