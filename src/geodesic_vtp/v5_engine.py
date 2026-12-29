"""Exact geodesics from the v5 engine, built outside the repository."""

from __future__ import annotations

import ctypes
import hashlib
import os
import struct
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum, auto
from functools import lru_cache
from pathlib import Path

import numpy as np
import geodesic_vtp.native_build as native_build

from .mesh_io import HalfEdgeMesh
from .native_build import _FORBIDDEN, _IGNORED, NativeBuildError, _run, find_tool
from .oracle_vtp import GeodesicResult
from .simd_engine import EngineError, IsaUnavailableError
from .simd_engine import _checked_input, _parent_record, _require

LIBRARY_NAME = "libgeodesic_vtp_v5.so"
V5_NATIVE_HEADERS = (
    "include/geo_v5_abi.h",
    "src/v5/geo_v5_types.hpp",
    "src/v5/geo_v5_mesh.hpp",
    "src/v5/geo_v5_project.hpp",
    "src/v5/geo_v5_propagate.hpp",
    "src/v5/geo_v5_1t.hpp",
    "src/v5/geo_v5_mt.hpp",
)
# As in geo_v5_counter.
_STATS = """windows_created windows_propagated pruned_by_vertices pruned_by_pairs prepruned
supersteps parallel_substeps reemits path_records""".split()


class V5BuildSystem(StrEnum):
    DIRECT_CXX = auto()
    CMAKE = auto()


class Case56Mode(StrEnum):
    SADDLE_SAFE_EXACT = auto()
    STRICT_NO_CASE56 = auto()


class PathRetention(StrEnum):
    DISTANCES_ONLY = auto()
    WITH_PATHS = auto()


@dataclass(frozen=True)
class V5EngineConfig:
    threads: int = 1
    case56_mode: Case56Mode = Case56Mode.SADDLE_SAFE_EXACT
    retention: PathRetention = PathRetention.DISTANCES_ONLY

    def __post_init__(self) -> None:
        _require(type(self.threads) is int, "threads must be an integer")
        _require(1 <= self.threads <= 16, "threads must be in [1, 16]")
        _require(isinstance(self.case56_mode, Case56Mode), "case56_mode must be a Case56Mode")
        _require(isinstance(self.retention, PathRetention), "retention must be a PathRetention")


@dataclass(frozen=True, eq=False)
class V5SolveResult:
    distances: np.ndarray  # read-only; inf where no source reaches
    stats: dict[str, int]
    geodesics: GeodesicResult | None
    threads: int
    case56_mode: Case56Mode
    library_path: Path


def native_root_path() -> Path:
    return native_build.NATIVE_ROOT


def build_v5_library(
    build_system: V5BuildSystem = V5BuildSystem.DIRECT_CXX,
    opt_level: int = 3,
    native_root: Path | None = None,
) -> Path:
    """Build under TMPDIR, or reuse a build of the same sources and tools."""
    _require(isinstance(build_system, V5BuildSystem), "build_system must be a V5BuildSystem")
    _require(type(opt_level) is int and 0 <= opt_level <= 3, "opt_level must be in [0, 3]")
    native_root = native_root_path() if native_root is None else native_root
    for rel in V5_NATIVE_HEADERS:
        if not (native_root / rel).is_file():
            raise NativeBuildError(f"missing native header: {rel}")
    source, cpu = str(native_root.resolve()), Path("/proc/cpuinfo")
    avx2 = cpu.is_file() and {"avx2", "fma"} <= set(cpu.read_text().split())
    level, compiler = f"-O{opt_level}", find_tool("c++", "g++", "clang++")
    if build_system is V5BuildSystem.CMAKE:
        cmake = find_tool("cmake")
        options = f"-DCMAKE_CXX_FLAGS_RELEASE={level}", f"-DGEODESIC_VTP_AVX2={avx2:d}"
        commands = [
            [cmake, "-S", source, "-B", "{stage}", f"-DCMAKE_CXX_COMPILER={compiler}", *options],
            [cmake, "--build", "{stage}", "--target", "geodesic_vtp_v5"],
        ]
    else:
        flags = f"-std=c++20 {level} -Wall -Wextra -fno-math-errno -fPIC -shared".split()
        flags += ["-fvisibility=hidden", "-pthread", *["-mavx2", "-mfma"][: 2 * avx2]]
        unit = f"-I{source}/include", f"{source}/src/v5/geo_v5_solver.cpp"
        commands = [[compiler, *flags, *unit, "-o", "{stage}/" + LIBRARY_NAME]]
    digest = hashlib.sha256(repr((_run([compiler, "--version"]), commands)).encode())
    for path in sorted(p for p in native_root.rglob("*") if p.is_file()):
        digest.update(repr((str(path), path.read_bytes())).encode())

    root = Path(tempfile.gettempdir()).resolve() / f"geodesic-v5-{os.getuid()}"
    root.mkdir(mode=0o700, exist_ok=True)
    if root.lstat().st_uid != os.getuid():
        raise NativeBuildError(f"{root} belongs to another user")
    library = root / f"{build_system}-{digest.hexdigest()[:32]}" / LIBRARY_NAME
    library.parent.mkdir(exist_ok=True)
    if not library.is_file():
        with tempfile.TemporaryDirectory(dir=root) as stage:
            log = [_run([p.replace("{stage}", stage) for p in c]) for c in commands]
            library.with_name("build.log").write_text("".join(log))
            os.replace(f"{stage}/{LIBRARY_NAME}", library)  # atomic
    return library


def audit_v5_sources(native_root: Path | None = None) -> tuple[str, ...]:
    """``path:line: construct`` for every trigonometric call or std::list."""
    native_root = native_root_path() if native_root is None else native_root
    findings = []
    sources = sorted((native_root / "src/v5").iterdir())
    for path in (native_root / "include/geo_v5_abi.h", *sources):
        code = _IGNORED.sub(lambda m: " " + "\n" * m[0].count("\n"), path.read_text())
        for hit in _FORBIDDEN.finditer(code):
            line = code.count("\n", 0, hit.start()) + 1
            findings.append(f"{path.relative_to(native_root)}:{line}: {hit[0]}")
    return tuple(findings)


_default_library = lru_cache(maxsize=1)(build_v5_library)
_load = lru_cache(maxsize=8)(ctypes.CDLL)


class _PreparedV5Mesh:
    def __init__(self, library: ctypes.CDLL, header: bytes) -> None:
        self.library = library
        self.handle = ctypes.c_void_p()
        status = library.geo_v5_mesh_create(header, ctypes.byref(self.handle))
        if status != 0:
            raise EngineError(f"geo_v5_status {status}")

    def __del__(self) -> None:
        if self.handle:
            self.library.geo_v5_mesh_destroy(self.handle)


@lru_cache(maxsize=8)
def _prepared_mesh(path: Path, vertices: int, arrays: tuple[bytes, ...]) -> _PreparedV5Mesh:
    views = tuple(np.frombuffer(data, dtype=np.uint8) for data in arrays)
    header = struct.pack("=2i5Q", vertices, len(arrays[0]) // 4,
                         *(view.ctypes.data for view in views))
    return _PreparedV5Mesh(_load(path), header)


def solve_v5_geodesics(
    mesh: HalfEdgeMesh,
    sources: Iterable[int],
    config: V5EngineConfig = V5EngineConfig(),
    library_path: Path | None = None,
) -> V5SolveResult:
    """Exact distances from the nearest source, and the paths if retained."""
    _require(isinstance(config, V5EngineConfig), "config must be a V5EngineConfig")
    (_, checked, bends), roots = _checked_input(mesh, sources)
    path = Path(_default_library() if library_path is None else library_path).resolve()
    library = _load(path)
    keeps_paths = config.retention is PathRetention.WITH_PATHS
    modes = int(config.case56_mode is Case56Mode.SADDLE_SAFE_EXACT), int(keeps_paths)
    distances, tally = np.empty(len(mesh.vertices)), np.empty(len(_STATS), np.int64)
    if not library.geo_v5_isa_available():
        raise IsaUnavailableError(f"this host cannot execute {path}")
    arrays = checked.next_half_edge, checked.twin, checked.origin, checked.edge_length, bends
    prepared = _prepared_mesh(path, len(checked.vertices), tuple(a.tobytes() for a in arrays))
    inputs = prepared.handle, roots.ctypes, len(roots), config.threads
    run = ctypes.c_void_p()
    out = distances.ctypes, tally.ctypes, ctypes.byref(run)
    status = prepared.library.geo_v5_mesh_solve(*inputs, *modes, *out)
    if status != 0:
        raise EngineError(f"geo_v5_status {status}")
    distances.setflags(write=False)
    stats, geodesics = dict(zip(_STATS, tally.tolist())), None
    if keeps_paths:
        try:
            links = np.empty(len(distances), np.int32)
            records = np.empty((stats["path_records"], 2), np.int32)
        except BaseException:
            prepared.library.geo_v5_run_finish(run, None, None)
            raise
        prepared.library.geo_v5_run_finish(run, links.ctypes, records.ctypes)
        strips = records.tolist()
        parents = tuple(_parent_record(link, strips) for link in links.tolist())
        work = stats["windows_created"], sum(stats[name] for name in _STATS[2:5])
        geodesics = GeodesicResult(checked, tuple(roots.tolist()), distances, parents, *work)
    return V5SolveResult(distances, stats, geodesics, config.threads, config.case56_mode, path)
