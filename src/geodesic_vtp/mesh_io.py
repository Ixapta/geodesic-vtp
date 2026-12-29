"""Validated half-edge triangle meshes, explicit-format loaders and synthetic generators.

Half-edge ``3 * f + i`` runs from corner ``i`` to corner ``i + 1`` of triangle ``f`` with the
face on its left. Boundary half-edges have ``twin == -1``. Nothing here touches the network.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum, auto
from itertools import combinations, product
from pathlib import Path

import numpy as np

RELATIVE_AREA_FLOOR = 1e-14


class MeshFormat(StrEnum):
    obj = auto()
    ply_ascii = auto()
    ply_binary_little_endian = auto()
    ply_binary_big_endian = auto()
    off = auto()


class MeshProvenance(StrEnum):
    caller_supplied = auto()
    local_dataset_file = auto()
    synthetic_generated = auto()


class ViolationKind(StrEnum):
    malformed_array = auto()
    nonfinite_coordinate = auto()
    index_out_of_range = auto()
    zero_area_triangle = auto()
    edge_with_over_two_faces = auto()
    inconsistent_orientation = auto()
    vertex_with_multiple_fans = auto()


@dataclass(frozen=True)
class MeshViolation:
    """One defect; ``location`` holds the vertex, triangle or edge-endpoint indices."""

    kind: ViolationKind
    location: tuple[int, ...]


class MeshFormatError(ValueError):
    """A file does not match its declared format or counts."""


class DatasetCountError(ValueError):
    """A benchmark file does not have the pinned counts."""


class MeshValidationError(ValueError):
    """The arrays are not an oriented manifold; ``violations`` lists every defect found."""

    def __init__(self, violations: Iterable[MeshViolation]) -> None:
        self.violations = tuple(violations)
        shown = ", ".join(f"{v.kind.value}{v.location}" for v in self.violations[:8])
        super().__init__(f"{len(self.violations)} mesh violation(s): {shown}")


@dataclass(frozen=True, eq=False)
class HalfEdgeMesh:
    """Immutable manifold mesh. Vertices used by no triangle are legal and unreachable."""

    vertices: np.ndarray
    triangles: np.ndarray
    next_half_edge: np.ndarray
    twin: np.ndarray
    origin: np.ndarray
    face: np.ndarray
    edge_length: np.ndarray
    boundary_loops: tuple[tuple[int, ...], ...]
    component_count: int
    euler_characteristic: int
    provenance: MeshProvenance


def _components(count: int, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Connected components of a graph, labelled by their smallest node."""
    label = np.arange(count)
    while True:
        a, b = label[left], label[right]
        if np.array_equal(a, b):
            return label
        low = np.minimum(a, b)
        np.minimum.at(label, a, low)
        np.minimum.at(label, b, low)
        label = label[label]


def _trace_boundary(tails: list[int], heads: list[int]) -> tuple[tuple[int, ...], ...]:
    following = dict(zip(tails, heads, strict=True))
    loops = []
    while following:
        loop = [min(following)]
        step = following.pop(loop[0])
        while step != loop[0]:
            loop.append(step)
            step = following.pop(step)
        loops.append(tuple(loop))
    return tuple(loops)


def _frozen(array: np.ndarray, dtype: type) -> np.ndarray:
    out = np.array(array, dtype=dtype)
    out.setflags(write=False)
    return out


def build_half_edge_mesh(
    vertices: np.ndarray,
    triangles: np.ndarray,
    provenance: MeshProvenance = MeshProvenance.caller_supplied,
) -> HalfEdgeMesh:
    """Validate the arrays and build connectivity, or raise listing every violation.

    Topology is checked on the triangles whose three indices are in range and distinct.
    """
    points, faces = np.asarray(vertices), np.asarray(triangles)
    faults = [
        MeshViolation(ViolationKind.malformed_array, (slot,))
        for slot, (array, kinds) in enumerate(((points, "fiu"), (faces, "iu")))
        if array.ndim != 2 or array.shape[1] != 3 or not len(array) or array.dtype.kind not in kinds
    ]
    if faults:
        raise MeshValidationError(faults)
    points, faces = points.astype(np.float64), faces.astype(np.int64)
    count = len(points)

    def report(kind: ViolationKind, *columns: np.ndarray) -> None:
        rows = zip(*(column.tolist() for column in columns), strict=True)
        faults.extend(MeshViolation(kind, row) for row in rows)

    finite = np.isfinite(points).all(axis=1)
    report(ViolationKind.nonfinite_coordinate, np.flatnonzero(~finite))
    in_range = ((faces >= 0) & (faces < count)).all(axis=1)
    report(ViolationKind.index_out_of_range, np.flatnonzero(~in_range))
    measurable = in_range.copy()
    measurable[in_range] = finite[faces[in_range]].all(axis=1)
    corner = points[faces[measurable]]
    with np.errstate(all="ignore"):
        side = np.roll(corner, -1, axis=1) - corner
        unit = side / np.linalg.norm(side, axis=2).max(axis=1)[:, None, None]
        area = np.linalg.norm(np.cross(unit[:, 0], unit[:, 1]), axis=1)
    flat = np.flatnonzero(measurable)[~(area > RELATIVE_AREA_FLOOR)]
    report(ViolationKind.zero_area_triangle, flat)

    used = faces[in_range & (faces != np.roll(faces, -1, axis=1)).all(axis=1)]
    origin = used.reshape(-1)
    half = np.arange(len(origin))
    following = half - half % 3 + (half + 1) % 3
    target = origin[following]
    low, high = np.minimum(origin, target), np.maximum(origin, target)
    key = low * count + high
    order = np.argsort(key, kind="stable")
    _, start, size = np.unique(key[order], return_index=True, return_counts=True)
    crowded = order[start[size > 2]]
    report(ViolationKind.edge_with_over_two_faces, low[crowded], high[crowded])
    first, second = order[start[size == 2]], order[start[size == 2] + 1]
    clash = first[origin[first] == origin[second]]
    report(ViolationKind.inconsistent_orientation, low[clash], high[clash])
    twin = np.full(len(origin), -1)
    twin[first], twin[second] = second, first

    # Corners of a vertex share a fan when their faces share an edge at that vertex.
    same = key[order][1:] == key[order][:-1]
    pair = (order[:-1][same], order[1:][same])
    links = [
        np.concatenate([np.where(origin[h] == end[h], h, following[h]) for end in (low, high)])
        for h in pair
    ]
    fans = np.bincount(origin[np.unique(_components(len(origin), *links))], minlength=count)
    report(ViolationKind.vertex_with_multiple_fans, np.flatnonzero(fans > 1))
    if faults:
        raise MeshValidationError(faults)

    rim = twin < 0
    lengths = np.linalg.norm(points[target] - points[origin], axis=1)
    return HalfEdgeMesh(
        _frozen(points, np.float64),
        *(_frozen(a, np.int32) for a in (faces, following, twin, origin, half // 3)),
        _frozen(lengths, np.float64),
        boundary_loops=_trace_boundary(origin[rim].tolist(), target[rim].tolist()),
        component_count=len(np.unique(_components(len(faces), pair[0] // 3, pair[1] // 3))),
        euler_characteristic=int(np.count_nonzero(fans)) - len(start) + len(faces),
        provenance=provenance,
    )


_INTEGER = re.compile(r"\d{1,18}")
_NUMBER = re.compile(r"[+-]?((\d+\.?\d*|\.\d+)([eE][+-]?\d+)?|nan|inf(inity)?)", re.IGNORECASE)
_PLY_HEADER = re.compile(
    r"ply\nformat (\w+) 1\.0\nelement vertex (\d+)\n((?:property \w+ \w+\n)+)"
    r"element face (\d+)\n((?:property \w+ \w+\n)*)"
    r"property list (\w+) (\w+) vertex_ind(?:ex|ices)\n"
)
_PLY_ORDERS = {
    MeshFormat.ply_ascii: "=",
    MeshFormat.ply_binary_little_endian: "<",
    MeshFormat.ply_binary_big_endian: ">",
}
_PLY_NAMES = """char uchar short ushort int uint float double
    int8 uint8 int16 uint16 int32 uint32 float32 float64"""
_PLY_TYPES = dict(
    zip(_PLY_NAMES.split(), "i1 u1 i2 u2 i4 u4 f4 f8".split() * 2, strict=True)
)


def _require(condition: object, message: str) -> None:
    if not condition:
        raise MeshFormatError(message)


def _numbers(tokens: list[str], pattern: re.Pattern[str], convert: type) -> list:
    bad = [token for token in tokens if pattern.fullmatch(token) is None]
    _require(not bad, f"not a valid number: {bad[:3]}")
    return [convert(token) for token in tokens]


def _text_rows(data: bytes) -> list[list[str]]:
    lines = data.decode("utf-8", errors="replace").splitlines()
    return [fields for fields in (line.split("#")[0].split() for line in lines) if fields]


def _triples(points: list, faces: list) -> tuple[np.ndarray, np.ndarray]:
    _require(points and faces, "no vertices or no triangles")
    _require({len(row) for row in points + faces} == {3}, "rows must hold three numbers")
    return (
        np.array([_numbers(row, _NUMBER, float) for row in points]),
        np.array([_numbers(row, _INTEGER, int) for row in faces]),
    )


def _read_obj(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Read ``v`` and ``f`` records; relative (negative) indices are rejected."""
    rows = _text_rows(data)
    points, faces = _triples(
        [row[1:4] for row in rows if row[0] == "v"],
        [[field.split("/")[0] for field in row[1:]] for row in rows if row[0] == "f"],
    )
    _require(faces.min() >= 1, "OBJ indices must be absolute and start at 1")
    return points, faces - 1


def _read_off(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    rows = _text_rows(data)
    _require(rows and rows[0][0] == "OFF", "missing OFF signature")
    rows = [row for row in (rows[0][1:], *rows[1:]) if row]
    _require(rows and len(rows[0]) == 3, "OFF needs vertex, face and edge counts")
    vertex_count, face_count, _ = _numbers(rows[0], _INTEGER, int)
    _require(len(rows) == 1 + vertex_count + face_count, "OFF counts do not match the body")
    faces = rows[1 + vertex_count :]
    _require(all(row[0] == "3" for row in faces), "OFF faces must be triangles")
    return _triples(rows[1 : 1 + vertex_count], [row[1:4] for row in faces])


def _read_ply(data: bytes, mesh_format: MeshFormat) -> tuple[np.ndarray, np.ndarray]:
    """Read one vertex and one triangle element, skipping extra scalar properties."""
    encoding, order = mesh_format.value.removeprefix("ply_"), _PLY_ORDERS[mesh_format]
    head, _, body = data.partition(b"end_header\n")
    lines = [line.split() for line in head.decode("ascii", "replace").splitlines()]
    kept = [" ".join(e) + "\n" for e in lines if e and e[0] not in ("comment", "obj_info")]
    header = _PLY_HEADER.fullmatch("".join(kept))
    _require(header is not None and header[1] == encoding, f"not a PLY {encoding} triangle mesh")
    _, vertex_count, vertex_rows, face_count, face_rows, size_type, index_type = header.groups()
    points, faces = (
        {name: (kind, 1) for kind, name in re.findall(r"property (\w+) (\w+)", block)}
        for block in (vertex_rows, face_rows)
    )
    faces |= {"#": (size_type, 1), "corners#": (index_type, 3)}
    _require({"x", "y", "z"} <= points.keys(), "PLY vertices need x, y and z")
    kinds = {kind for kind, _ in (*points.values(), *faces.values())}
    _require(kinds <= _PLY_TYPES.keys(), "unknown PLY type")

    codes = _PLY_TYPES
    if mesh_format == MeshFormat.ply_ascii:  # text becomes one float64 record stream
        body = np.array(_numbers(body.decode("ascii", "replace").split(), _NUMBER, float)).tobytes()
        codes = dict.fromkeys(_PLY_TYPES, "f8")
    layouts = [
        np.dtype([(name, order + codes[kind], (width,)) for name, (kind, width) in table.items()])
        for table in (points, faces)
    ]
    split = int(vertex_count) * layouts[0].itemsize
    expected = split + int(face_count) * layouts[1].itemsize
    _require(len(body) == expected, "PLY counts do not match the body")
    vertex, face = np.frombuffer(body[:split], layouts[0]), np.frombuffer(body[split:], layouts[1])
    corners = face["corners#"].astype(np.float64)
    whole = (np.abs(corners) < 2**53) & (corners == np.floor(corners))
    _require((face["#"] == 3).all() and whole.all(), "PLY faces must be triangles of integers")
    xyz = np.concatenate([vertex[axis] for axis in "xyz"], axis=1)
    return xyz.astype(np.float64), corners.astype(np.int64)


def read_triangle_arrays(data: bytes, mesh_format: MeshFormat) -> tuple[np.ndarray, np.ndarray]:
    if mesh_format in _PLY_ORDERS:
        return _read_ply(data, mesh_format)
    return {MeshFormat.obj: _read_obj, MeshFormat.off: _read_off}[mesh_format](data)


def load_mesh(path: Path, mesh_format: MeshFormat) -> HalfEdgeMesh:
    """Load a mesh whose format the caller states; the filename is never consulted."""
    return build_half_edge_mesh(*read_triangle_arrays(path.read_bytes(), mesh_format))


def serialize_mesh(mesh: HalfEdgeMesh, mesh_format: MeshFormat) -> bytes:
    """Encode a mesh losslessly in float64."""
    points, faces = mesh.vertices, mesh.triangles

    def rows(prefix: str, table: np.ndarray) -> str:
        return "".join(f"{prefix}{a!r} {b!r} {c!r}\n" for a, b, c in table.tolist())

    if mesh_format == MeshFormat.obj:
        return (rows("v ", points) + rows("f ", faces + 1)).encode("ascii")
    body = (rows("", points) + rows("3 ", faces)).encode("ascii")
    if mesh_format == MeshFormat.off:
        return f"OFF\n{len(points)} {len(faces)} 0\n".encode("ascii") + body
    encoding, order = mesh_format.value.removeprefix("ply_"), _PLY_ORDERS[mesh_format]
    axes = "".join(f"property double {axis}\n" for axis in "xyz")
    header = (
        f"ply\nformat {encoding} 1.0\nelement vertex {len(points)}\n{axes}"
        f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n"
    ).encode("ascii")
    if mesh_format == MeshFormat.ply_ascii:
        return header + body
    record = np.zeros(len(faces), dtype=[("n", "u1"), ("corners", order + "i4", (3,))])
    record["n"], record["corners"] = 3, faces
    return header + points.astype(order + "f8").tobytes() + record.tobytes()


class DatasetStatus(StrEnum):
    absent = auto()
    present = auto()


@dataclass(frozen=True)
class BenchmarkDescriptor:
    """What a named scan must look like; the caller fills in fields left None."""

    title: str
    source: str
    licence_note: str
    mesh_format: MeshFormat
    header_fields: tuple[str, ...]
    file_name: str | None = None
    vertex_count: int | None = None
    triangle_count: int | None = None


@dataclass(frozen=True)
class DatasetResolution:
    status: DatasetStatus
    mesh: HalfEdgeMesh | None


_SCANS = (
    "https://graphics.stanford.edu/data/3Dscanrep/",
    "Research use with acknowledgement; commercial use needs permission.",
)
_SURFER = (
    "FreeSurfer fsaverage, converted by the caller",
    "FreeSurfer software licence.",
    MeshFormat.off,
    ("OFF", "counts"),
)
_THINGI = ("https://ten-thousand-models.appspot.com/", "Each model has its own licence.")
_ASCII, _BIG = MeshFormat.ply_ascii, MeshFormat.ply_binary_big_endian
_XYZ, _LIST = ("x", "y", "z"), ("vertex_indices",)

BENCHMARK_DESCRIPTORS: tuple[BenchmarkDescriptor, ...] = tuple(
    BenchmarkDescriptor(*row)
    for row in (
        ("Bunny", *_SCANS, _ASCII, (*_XYZ, "confidence", "intensity", *_LIST),
            "bun_zipper.ply", 35947, 69451),
        ("Armadillo", *_SCANS, _BIG, (*_XYZ, "intensity", *_LIST), "Armadillo.ply", 172974, 345944),
        ("Dragon", *_SCANS, _ASCII, (*_XYZ, *_LIST), "dragon_vrip.ply", 437645, 871414),
        ("Lucy decimated to 1M+ triangles", *_SCANS, _BIG, (*_XYZ, *_LIST)),
        ("fsaverage left", *_SURFER, "fsaverage_lh.off", 163842, 327680),
        ("fsaverage right", *_SURFER, "fsaverage_rh.off", 163842, 327680),
        ("Thingi10K model", *_THINGI, MeshFormat.obj, ("v", "f")),
    )
)


def resolve_benchmark(descriptor: BenchmarkDescriptor, directory: Path | None) -> DatasetResolution:
    """Load a named file from a local directory, or report it absent; never substitute."""
    absent = DatasetResolution(DatasetStatus.absent, None)
    if directory is None or descriptor.file_name is None:
        return absent
    path = directory / descriptor.file_name
    if not path.is_file():
        return absent
    points, faces = read_triangle_arrays(path.read_bytes(), descriptor.mesh_format)
    found, pinned = (len(points), len(faces)), (descriptor.vertex_count, descriptor.triangle_count)
    if found != pinned:
        raise DatasetCountError(f"{descriptor.title}: expected {pinned}, found {found}")
    mesh = build_half_edge_mesh(points, faces, MeshProvenance.local_dataset_file)
    return DatasetResolution(DatasetStatus.present, mesh)


def _synthetic(points: Iterable, faces: Iterable) -> HalfEdgeMesh:
    return build_half_edge_mesh(
        np.array(list(points), dtype=np.float64),
        np.array(list(faces), dtype=np.int64),
        MeshProvenance.synthetic_generated,
    )


def _deltahedron(points: np.ndarray) -> HalfEdgeMesh:
    """Convex solid whose faces are all vertex triples at mutual distance 1."""
    faces = []
    for trio in combinations(range(len(points)), 3):
        p, q, r = points[list(trio)]
        if np.allclose(np.linalg.norm((p - q, q - r, r - p), axis=1), 1.0):
            faces.append(trio if np.dot(np.cross(p, q), r) > 0 else trio[::-1])
    return _synthetic(points, faces)


def tetrahedron_mesh() -> HalfEdgeMesh:
    signs = np.array([(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)], dtype=np.float64)
    return _deltahedron(signs / np.sqrt(8.0))


def octahedron_mesh() -> HalfEdgeMesh:
    return _deltahedron(np.concatenate((np.eye(3), -np.eye(3))) / np.sqrt(2.0))


def icosahedron_mesh() -> HalfEdgeMesh:
    golden = (1.0 + np.sqrt(5.0)) / 2.0
    base = [(0.0, a, b * golden) for a, b in product((1.0, -1.0), repeat=2)]
    return _deltahedron(np.array([np.roll(p, k) for k in range(3) for p in base]) / 2.0)


def polycube_mesh(cells: Iterable[tuple[int, int, int]]) -> HalfEdgeMesh:
    """Outer surface of a union of unit cubes."""
    filled = frozenset(cells)
    step = np.eye(3, dtype=int)
    index: dict[tuple[int, ...], int] = {}
    faces = []
    for cell, axis, side in product(sorted(filled), range(3), (0, 1)):
        base = cell + side * step[axis]
        if tuple((base + (side - 1) * step[axis]).tolist()) in filled:
            continue
        u, v = step[(axis + 1) % 3], step[(axis + 2) % 3]
        quad = [tuple(p.tolist()) for p in (base, base + u, base + u + v, base + v)]
        a, b, c, d = (index.setdefault(p, len(index)) for p in quad[:: 2 * side - 1])
        faces += [(a, b, c), (a, c, d)]
    return _synthetic(index, faces)


def box_mesh(nx: int, ny: int, nz: int) -> HalfEdgeMesh:
    return polycube_mesh(product(range(nx), range(ny), range(nz)))


def genus_two_mesh() -> HalfEdgeMesh:
    """A 5 x 3 x 1 slab with two through-holes."""
    return polycube_mesh(c for c in product(range(5), range(3), (0,)) if c[1] != 1 or c[0] % 2 == 0)


def icosphere_mesh(level: int) -> HalfEdgeMesh:
    """Unit sphere with 20 * 4**level triangles."""
    solid = icosahedron_mesh()
    points, faces = solid.vertices, solid.triangles
    for _ in range(level):
        edges = np.sort(np.stack((faces, np.roll(faces, -1, axis=1)), axis=2).reshape(-1, 2))
        ends, slot = np.unique(edges, axis=0, return_inverse=True)
        (a, b, c), (ab, bc, ca) = faces.T, (len(points) + slot.reshape(-1, 3)).T
        points = np.concatenate((points, points[ends].mean(axis=1)))
        finer = (a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca)
        faces = np.stack(finer, axis=1).reshape(-1, 3)
        points = points / np.linalg.norm(points, axis=1)[:, None]
    return _synthetic(points, faces)


def torus_mesh(around: int, across: int, major: float, minor: float) -> HalfEdgeMesh:
    i, j = (grid.ravel() for grid in np.indices((around, across)))
    p, q = 2.0 * np.pi * i / around, 2.0 * np.pi * j / across
    reach = major + minor * np.cos(q)
    points = np.stack((reach * np.cos(p), reach * np.sin(p), minor * np.sin(q)), axis=1)
    k, m = (i + 1) % around * across, (j + 1) % across
    a, b, c, d = i * across + j, k + j, k + m, i * across + m
    return _synthetic(points, np.stack((a, b, c, a, c, d), axis=1).reshape(-1, 3))


def saddle_mesh(level: int) -> HalfEdgeMesh:
    """Watertight waisted sphere; the waist has cone angles above 2*pi."""
    ball = icosphere_mesh(level)
    x, y, z = ball.vertices.T
    waist = 0.3 + 0.9 * z * z
    return _synthetic(np.stack((waist * x, 0.8 * waist * y, 1.4 * z), axis=1), ball.triangles)


def without_faces(mesh: HalfEdgeMesh, removed: Iterable[int]) -> HalfEdgeMesh:
    kept = np.delete(mesh.triangles, list(removed), axis=0)
    return build_half_edge_mesh(mesh.vertices, kept, mesh.provenance)
