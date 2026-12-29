"""Exact geodesics on meshes from other libraries, none of which is imported here.

Meshes are recognised by their attributes, so any object with the same layout works.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum, auto
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from .libigl_compat import TRIANGLE_DTYPES, VERTEX_DTYPES, checked_triples, exact_geodesic
from .mesh_io import HalfEdgeMesh

OPTIONAL_LIBRARIES = ("trimesh", "pyvista", "open3d", "bpy")


class MeshAdapterKind(StrEnum):
    RAW_ARRAYS = auto()
    HALF_EDGE = auto()
    TRIMESH = auto()
    PYVISTA_VTK = auto()
    OPEN3D = auto()


@dataclass(frozen=True, eq=False)
class MeshArrayView:
    """Arrays of a mesh in their own dtypes; ``zero_copy_*`` tells if they alias its memory."""

    vertices: np.ndarray
    triangles: np.ndarray
    kind: MeshAdapterKind
    zero_copy_vertices: bool
    zero_copy_triangles: bool


def installed_libraries() -> dict[str, bool]:
    """Which optional libraries could be imported; importing none of them."""
    return {name: find_spec(name) is not None for name in OPTIONAL_LIBRARIES}


def adapter_kind(mesh_obj: object) -> MeshAdapterKind:
    """The protocol ``mesh_obj`` follows, or TypeError."""
    if isinstance(mesh_obj, HalfEdgeMesh):
        return MeshAdapterKind.HALF_EDGE
    if isinstance(mesh_obj, tuple) and len(mesh_obj) == 2:
        return MeshAdapterKind.RAW_ARRAYS
    for kind, names in (
        (MeshAdapterKind.PYVISTA_VTK, ("points", "faces")),
        (MeshAdapterKind.TRIMESH, ("vertices", "faces")),
        (MeshAdapterKind.OPEN3D, ("vertices", "triangles")),
    ):
        if all(hasattr(mesh_obj, name) for name in names):
            return kind
    raise TypeError(f"unsupported mesh type {type(mesh_obj).__name__}")


def _view(source: object) -> tuple[np.ndarray, bool]:
    """``source`` as an array, and whether that aliases it: two copies would not overlap."""
    array = np.asarray(source)
    return array, bool(np.may_share_memory(array, np.asarray(source)))


def _unpadded_triangles(cells: np.ndarray) -> np.ndarray:
    """The corners in a VTK cell array ``[3, a, b, c, 3, ...]``, as a view."""
    if cells.ndim != 1:
        raise ValueError(f"VTK faces must be a 1D padded array, not {cells.shape}")
    # Each count of 3 puts the next count four entries on, so no other cell can hide.
    if not (len(cells) % 4 == 0 and (cells[::4] == 3).all()):
        raise ValueError("VTK faces must all be triangles")
    return cells.reshape(-1, 4)[:, 1:4]


def extract_mesh_arrays(mesh_obj: object) -> MeshArrayView:
    """Vertices and triangles of any supported mesh, sharing its memory where it allows.

    Supports HalfEdgeMesh, ``(vertices, triangles)``, and objects laid out like a trimesh
    Trimesh, a PyVista PolyData or an Open3D TriangleMesh. Other objects raise TypeError;
    faces that are not triangles raise ValueError.
    """
    kind = adapter_kind(mesh_obj)
    if kind is MeshAdapterKind.RAW_ARRAYS:
        points, faces = mesh_obj
    elif kind is MeshAdapterKind.PYVISTA_VTK:
        # PolyData keeps triangle strips apart from faces; dropping them would open holes.
        if getattr(mesh_obj, "n_strips", 0) > 0:
            raise ValueError("triangle strips are not supported; triangulate the mesh first")
        points, faces = mesh_obj.points, mesh_obj.faces
    elif kind is MeshAdapterKind.TRIMESH:
        points, faces = mesh_obj.vertices, mesh_obj.faces
    else:
        points, faces = mesh_obj.vertices, mesh_obj.triangles
    (vertices, shares_vertices), (triangles, shares_triangles) = _view(points), _view(faces)
    if kind is MeshAdapterKind.PYVISTA_VTK:
        triangles = _unpadded_triangles(triangles)
    return MeshArrayView(
        checked_triples("vertices", vertices, VERTEX_DTYPES),
        checked_triples("triangles", triangles, TRIANGLE_DTYPES),
        kind,
        shares_vertices,
        shares_triangles,
    )


def geodesic_distance_from_mesh(
    mesh_obj: object,
    sources: int | Sequence[int] | np.ndarray,
    targets: int | Sequence[int] | np.ndarray | None = None,
    *,
    threads: int = 1,
    library_path: Path | None = None,
) -> np.ndarray:
    """``exact_geodesic`` on any mesh that ``extract_mesh_arrays`` supports."""
    view = extract_mesh_arrays(mesh_obj)
    return exact_geodesic(
        view.vertices, view.triangles, sources, targets, threads=threads, library_path=library_path
    )


def attach_geodesic_attribute(
    mesh_obj: object, distances: np.ndarray, attribute_name: str = "geodesic_distance"
) -> np.ndarray:
    """Store one distance per vertex on a PyVista or trimesh mesh, and return the stored array."""
    for table_name, points_name in (("point_data", "points"), ("vertex_attributes", "vertices")):
        if hasattr(mesh_obj, table_name) and hasattr(mesh_obj, points_name):
            values = np.ascontiguousarray(distances, dtype=np.float64)
            expected = (len(getattr(mesh_obj, points_name)),)
            if values.shape != expected:
                raise ValueError(f"distances must have shape {expected}, not {values.shape}")
            getattr(mesh_obj, table_name)[attribute_name] = values
            return values
    raise TypeError(f"{type(mesh_obj).__name__} has no per-vertex attribute table")
