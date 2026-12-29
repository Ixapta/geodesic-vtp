"""Exact geodesics on plain arrays, called like libigl's ``exact_geodesic``."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .mesh_io import HalfEdgeMesh, build_half_edge_mesh
from .oracle_vtp import GeodesicPath, trace_path
from .v5_engine import Case56Mode, PathRetention, V5EngineConfig, solve_v5_geodesics

VERTEX_DTYPES = (np.dtype(np.float64), np.dtype(np.float32))
TRIANGLE_DTYPES = (np.dtype(np.int32), np.dtype(np.int64))


def checked_triples(name: str, array: object, dtypes: tuple[np.dtype, ...]) -> np.ndarray:
    """``array`` as (K, 3) rows of one of ``dtypes``, without copying an ndarray."""
    rows = np.asarray(array)
    if rows.dtype not in dtypes:
        raise ValueError(f"{name} must be one of {[*map(str, dtypes)]}, not {rows.dtype}")
    if rows.shape[1:] != (3,):
        raise ValueError(f"{name} must have shape (K, 3), not {rows.shape}")
    return rows


def _mesh(v: object, f: object) -> HalfEdgeMesh:
    # The builder promotes float32, and range-checks indices before narrowing them to int32.
    points = checked_triples("v", v, VERTEX_DTYPES)
    return build_half_edge_mesh(points, checked_triples("f", f, TRIANGLE_DTYPES))


def _vertex_indices(name: str, values: object, count: int) -> np.ndarray:
    chosen = np.atleast_1d(np.asarray(values))
    if chosen.ndim != 1:
        raise ValueError(f"{name} must be an integer or a 1D sequence")
    if chosen.size == 0:
        return np.empty(0, np.int64)
    if chosen.dtype.kind not in "iu":
        raise ValueError(f"{name} must hold integers, not {chosen.dtype}")
    if not 0 <= chosen.min() <= chosen.max() < count:
        raise ValueError(f"{name} must be in [0, {count})")
    return chosen


def exact_geodesic(
    v: np.ndarray,
    f: np.ndarray,
    vs: int | Sequence[int] | np.ndarray,
    vt: int | Sequence[int] | np.ndarray | None = None,
    fs: Sequence[int] | np.ndarray | None = None,
    ft: Sequence[int] | np.ndarray | None = None,
    *,
    threads: int = 1,
    case56_mode: Case56Mode = Case56Mode.SADDLE_SAFE_EXACT,
    library_path: Path | None = None,
) -> np.ndarray:
    """Exact distance from the nearest vertex in ``vs`` to each vertex in ``vt``.

    ``vt=None`` means every vertex. Unreachable vertices are at ``inf``. Face sources and
    targets raise NotImplementedError; other bad input raises ValueError.
    """
    for name, chosen in (("fs", fs), ("ft", ft)):
        if chosen is not None and np.size(chosen) > 0:
            raise NotImplementedError(f"{name}: only vertex sources and targets are supported")
    mesh = _mesh(v, f)
    count = len(mesh.vertices)
    sources = _vertex_indices("vs", vs, count)
    targets = np.arange(count) if vt is None else _vertex_indices("vt", vt, count)
    config = V5EngineConfig(threads, case56_mode)
    return solve_v5_geodesics(mesh, sources, config, library_path).distances[targets]


def exact_geodesic_path(
    v: np.ndarray,
    f: np.ndarray,
    source: int,
    target: int,
    *,
    threads: int = 1,
    case56_mode: Case56Mode = Case56Mode.SADDLE_SAFE_EXACT,
    library_path: Path | None = None,
) -> GeodesicPath:
    """A shortest path as edge crossings between bend vertices, with its length.

    Raises ValueError when ``target`` cannot be reached from ``source``.
    """
    mesh = _mesh(v, f)
    start = _vertex_indices("source", [source], len(mesh.vertices))
    (end,) = _vertex_indices("target", [target], len(mesh.vertices)).tolist()
    config = V5EngineConfig(threads, case56_mode, PathRetention.WITH_PATHS)
    return trace_path(solve_v5_geodesics(mesh, start, config, library_path).geodesics, end)
