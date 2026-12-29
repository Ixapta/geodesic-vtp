"""Exact polyhedral geodesic oracles in float64 and the unfolding check for their paths.

The window solver and the brute-force solver share only ``HalfEdgeMesh`` and plain vector
arithmetic, so agreement between them is real evidence.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum, auto
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from .mesh_io import HalfEdgeMesh

PSEUDO_SOURCE_ANGLE = 2.0 * math.pi - 1e-12
DOMINANCE_MARGIN = 1e-12  # relative; ties and near-ties are kept
VERTEX_SNAP = 1e-12  # relative to the edge; a ray this close to a vertex reaches it
MAX_BRUTEFORCE_TRIANGLES = 20

PATH_LIMIT = 1e-10  # turning angle, side angle, relative length and edge overshoot
SHORT_LEG = 1e-6


class EdgeCrossing(NamedTuple):
    """Point at ``fraction`` of the way along ``half_edge``, in the face being left."""

    half_edge: int
    fraction: float


class ParentRecord(NamedTuple):
    """Last straight strip to a vertex; no half-edges means it runs along a mesh edge."""

    pseudo_source: int
    half_edges: tuple[int, ...]


@dataclass(frozen=True, eq=False)
class GeodesicResult:
    """Distances (``inf`` when unreachable); ``parents`` is None at sources and unreachables."""

    mesh: HalfEdgeMesh
    sources: tuple[int, ...]
    distances: np.ndarray
    parents: tuple[ParentRecord | None, ...]
    windows_created: int
    windows_filtered: int


@dataclass(frozen=True)
class GeodesicPath:
    """``strips[i]`` joins ``vertices[i]`` to ``vertices[i + 1]``; inner vertices are bends."""

    vertices: tuple[int, ...]
    strips: tuple[tuple[EdgeCrossing, ...], ...]
    length: float


def _checked_sources(mesh: HalfEdgeMesh, sources: Iterable[int]) -> tuple[int, ...]:
    chosen = tuple(sorted({int(s) for s in sources}))
    if not chosen or chosen[0] < 0 or chosen[-1] >= len(mesh.vertices):
        raise ValueError(f"sources must be vertex indices, got {chosen[:4]}")
    return chosen


@lru_cache(maxsize=8)
def _apex_frames(mesh: HalfEdgeMesh) -> tuple[list[float], list[float]]:
    """Coordinates of each face's third vertex with the half-edge along +x from its origin."""
    after = mesh.next_half_edge
    base = mesh.vertices[mesh.origin]
    along = mesh.vertices[mesh.origin[after]] - base
    toward = mesh.vertices[mesh.origin[after[after]]] - base
    x = np.einsum("ij,ij->i", along, toward) / mesh.edge_length
    y = np.linalg.norm(np.cross(along, toward), axis=1) / mesh.edge_length
    return x.tolist(), y.tolist()


@lru_cache(maxsize=8)
def _corner_angles(mesh: HalfEdgeMesh) -> np.ndarray:
    """Interior angle at the origin of every half-edge, in its own face."""
    x, y = _apex_frames(mesh)
    return np.arctan2(y, x)


def cone_angles(mesh: HalfEdgeMesh) -> np.ndarray:
    return np.bincount(mesh.origin, weights=_corner_angles(mesh), minlength=len(mesh.vertices))


def pseudo_source_mask(mesh: HalfEdgeMesh) -> np.ndarray:
    """Vertices a shortest path may bend at: saddle, flat within 1e-12, or boundary."""
    mask = cone_angles(mesh) >= PSEUDO_SOURCE_ANGLE
    mask[[v for loop in mesh.boundary_loops for v in loop]] = True
    return mask


def edge_graph_distances(mesh: HalfEdgeMesh, sources: Iterable[int]) -> np.ndarray:
    """Dijkstra along mesh edges, an upper bound on geodesic distance."""
    links: list[list[tuple[int, float]]] = [[] for _ in mesh.vertices]
    ends = mesh.origin[mesh.next_half_edge].tolist()
    for a, b, length in zip(mesh.origin.tolist(), ends, mesh.edge_length.tolist(), strict=True):
        links[a].append((b, length))
        links[b].append((a, length))
    best = [math.inf] * len(links)
    heap = [(0.0, s) for s in _checked_sources(mesh, sources)]
    for _, s in heap:
        best[s] = 0.0
    while heap:
        reached, v = heapq.heappop(heap)
        if reached > best[v]:
            continue
        for w, length in links[v]:
            if reached + length < best[w]:
                best[w] = reached + length
                heapq.heappush(heap, (best[w], w))
    return np.array(best)


def solve_reference_geodesics(mesh: HalfEdgeMesh, sources: Iterable[int]) -> GeodesicResult:
    """Exact distances from the nearest source to every vertex.

    A window (h, b0, b1, x, y, d, parent) holds the rays that leave the unfolded pseudo-source
    (x, y), itself at distance d, and cross [b0, b1] on half-edge ``h`` into the twin face.
    """
    roots = _checked_sources(mesh, sources)
    apex_x, apex_y = _apex_frames(mesh)
    length, twin = mesh.edge_length.tolist(), mesh.twin.tolist()
    after, origin = mesh.next_half_edge.tolist(), mesh.origin.tolist()
    bends = pseudo_source_mask(mesh).tolist()
    leaving: list[list[int]] = [[] for _ in bends]
    for h, v in enumerate(origin):
        leaving[v].append(h)

    keep = 1.0 - DOMINANCE_MARGIN
    hypot, push = math.hypot, heapq.heappush
    bound = edge_graph_distances(mesh, roots).tolist()  # realizable lengths, for filtering only
    distance = [math.inf] * len(bends)
    parent: list[int | None] = [None] * len(bends)  # window id, or -1 - v along an edge from v
    expanded = [math.inf] * len(bends)
    windows: list[tuple] = []
    heap: list[tuple[float, int]] = []  # (minimum distance, window id or -1 - vertex)
    filtered = 0

    def improve(v: int, value: float, record: int | None) -> None:
        if value < distance[v]:
            distance[v], parent[v] = value, record
            bound[v] = min(bound[v], value)
            if (bends[v] or record is None) and value < expanded[v] * keep:
                push(heap, (value, -1 - v))

    def emit(h: int, b0: float, b1: float, x: float, y: float, d: float, up: int) -> None:
        """Queue a window unless an end of ``h`` already offers a shorter route to all of it."""
        nonlocal filtered
        size = length[h]
        if twin[h] < 0 or y <= VERTEX_SNAP * size:
            # Boundary, or rays along the edge through its end vertex, which bends or blocks them.
            return
        near, far = d + hypot(x - b0, y), d + hypot(x - b1, y)
        left, right = bound[origin[h]] + b1, bound[origin[after[h]]] + (size - b0)
        if far * keep > left or near * keep > right:
            filtered += 1
            return
        low = near if x < b0 else far if x > b1 else d + y
        push(heap, (low, len(windows)))
        windows.append((h, b0, b1, x, y, d, up))

    def cut(r: float, x: float, y: float, ux: float, uy: float, span: float, flat: float) -> float:
        """Where the ray through r on ``h`` meets a child edge, or ``flat`` if it is parallel."""
        slope = ux * y + uy * (x - r)
        return min(span, y * r / slope) if slope > 0.0 else flat

    for s in roots:
        improve(s, 0.0, None)
    while heap:
        reached, item = heapq.heappop(heap)
        if item < 0:
            v = -1 - item
            if reached > distance[v] or reached >= expanded[v]:
                continue
            expanded[v] = reached
            for h in leaving[v]:
                facing = after[h]
                last = after[facing]
                improve(origin[facing], reached + length[h], item)
                improve(origin[last], reached + length[last], item)
                emit(facing, 0.0, length[facing], apex_x[facing], apex_y[facing], reached, item)
            continue

        h, b0, b1, x, y, d, _ = windows[item]
        size = length[h]
        t = twin[h]
        left, right = after[t], after[after[t]]  # a -> c and c -> b, with c the new vertex
        cx, cy = size - apex_x[t], apex_y[t]  # c is at (cx, -cy) in the frame of h
        hit = x + (cx - x) * y / (y + cy)  # where the ray to c crosses h
        snap = VERTEX_SNAP * size
        if b0 - snap <= hit <= b1 + snap:
            improve(origin[right], d + hypot(x - cx, y + cy), item)
        if b0 < hit:
            span = length[left]
            ux, uy = cx / span, cy / span
            start = cut(b0, x, y, ux, uy, span, 0.0)
            stop = span if b1 >= hit else cut(b1, x, y, ux, uy, span, span)
            if start < stop:
                emit(left, start, stop, x * ux - y * uy, y * ux + x * uy, d, item)
        if b1 > hit:
            span = length[right]
            ux, uy = (size - cx) / span, cy / span
            start = 0.0 if b0 <= hit else span - cut(size - b0, size - x, y, ux, uy, span, span)
            stop = span - cut(size - b1, size - x, y, ux, uy, span, 0.0)
            if start < stop:
                px, py = x - cx, y + cy
                emit(right, start, stop, px * ux + py * uy, py * ux - px * uy, d, item)

    def record_of(up: int | None) -> ParentRecord | None:
        strip = []
        if up is None:
            return None
        while up >= 0:
            strip.append(windows[up][0])
            up = windows[up][6]
        return ParentRecord(-1 - up, tuple(strip[::-1]))

    values = np.array(distance)
    values.setflags(write=False)
    parents = tuple(map(record_of, parent))
    return GeodesicResult(mesh, roots, values, parents, len(windows), filtered)


def trace_path(result: GeodesicResult, target: int) -> GeodesicPath:
    """Path to ``target`` as ordered edge crossings between consecutive pseudo-sources."""
    if not 0 <= target < len(result.distances) or not math.isfinite(result.distances[target]):
        raise ValueError(f"vertex {target} is not reachable from the sources")
    vertices, strips = [int(target)], []
    record = result.parents[target]
    while record is not None:
        strips.append(_straight_crossings(result.mesh, record.half_edges))
        vertices.append(record.pseudo_source)
        record = result.parents[record.pseudo_source]
    length = float(result.distances[target])
    return GeodesicPath(tuple(vertices[::-1]), tuple(strips[::-1]), length)


def _straight_crossings(mesh: HalfEdgeMesh, half_edges: tuple) -> tuple[EdgeCrossing, ...]:
    """Unfold a strip into one plane and cut its edges with the chord between its end apexes."""
    if not half_edges:
        return ()
    apex_x, apex_y = _apex_frames(mesh)

    def apex(h: int, a: complex, b: complex) -> complex:
        return a + (b - a) / float(mesh.edge_length[h]) * complex(apex_x[h], apex_y[h])

    first = half_edges[0]
    a, b = 0j, complex(mesh.edge_length[first])
    start = apex(first, a, b)
    placed = [(a, b)]
    for h, following in zip(half_edges, half_edges[1:], strict=False):
        t = mesh.twin[h]
        c = apex(t, b, a)
        a, b = (a, c) if following == mesh.next_half_edge[t] else (c, b)
        placed.append((a, b))
    chord = apex(mesh.twin[half_edges[-1]], b, a) - start
    crossings = []
    for h, (a, b) in zip(half_edges, placed, strict=True):
        cut = ((start - a) * chord.conjugate()).imag / ((b - a) * chord.conjugate()).imag
        crossings.append(EdgeCrossing(int(h), float(cut)))
    return tuple(crossings)


@lru_cache(maxsize=4)
def _exhaustive_distances(mesh: HalfEdgeMesh) -> np.ndarray:
    """All vertex pairs: straight segments over simple face sequences, then their chains."""
    count = len(mesh.vertices)
    table = np.full((count, count), np.inf)
    np.fill_diagonal(table, 0.0)
    ends = mesh.origin[mesh.next_half_edge]
    table[mesh.origin, ends] = table[ends, mesh.origin] = mesh.edge_length
    side, twin = mesh.edge_length.tolist(), mesh.twin.tolist()
    after, corner = mesh.next_half_edge.tolist(), mesh.origin.tolist()

    def wedge(p: tuple, q: tuple) -> float:
        return p[0] * q[1] - p[1] * q[0]

    for first, source in enumerate(corner):
        facing = after[first]
        r1, r2, base = side[first], side[after[facing]], side[facing]
        x = (r1 * r1 + r2 * r2 - base * base) / (2.0 * r1)
        p, q = (r1, 0.0), (x, math.sqrt(max(0.0, (r2 - x) * (r2 + x))))
        # Entries: half-edge, its right and left end, the funnel's right and left ray, faces used.
        stack = [(facing, p, q, p, q, 1 << (first // 3))]
        while stack:
            h, right, left, low, high, used = stack.pop()
            t = twin[h]
            if t < 0 or used >> (t // 3) & 1:
                continue
            onward, final = after[t], after[after[t]]
            base, r1, r2 = side[h], side[onward], side[final]
            dx, dy = (left[0] - right[0]) / base, (left[1] - right[1]) / base
            x = (base * base + r1 * r1 - r2 * r2) / (2.0 * base)
            depth = math.sqrt(max(0.0, (r1 - x) * (r1 + x)))
            tip = (right[0] + x * dx + depth * dy, right[1] + x * dy - depth * dx)
            reach = math.hypot(*tip)
            above, below = wedge(low, tip), wedge(tip, high)
            slack = 1e-12 * reach
            if above >= -slack * math.hypot(*low) and below >= -slack * math.hypot(*high):
                v = corner[final]
                table[source, v] = min(table[source, v], reach)
            used |= 1 << (t // 3)
            if above > 0.0:
                stack.append((onward, right, tip, low, tip if below > 0.0 else high, used))
            if below > 0.0:
                stack.append((final, tip, left, tip if above > 0.0 else low, high, used))
    for v in range(count):
        table = np.minimum(table, table[:, [v]] + table[[v]])
    return table


def solve_bruteforce_unfolding(mesh: HalfEdgeMesh, source: int) -> np.ndarray:
    """Distances from one vertex by exhaustive unfolding, for at most 20 triangles.

    Segments may join at any vertex, so the result does not rely on cone angles.
    """
    if len(mesh.triangles) > MAX_BRUTEFORCE_TRIANGLES:
        raise ValueError(f"at most {MAX_BRUTEFORCE_TRIANGLES} triangles, got {len(mesh.triangles)}")
    (root,) = _checked_sources(mesh, (source,))
    return _exhaustive_distances(mesh)[root].copy()


class PathFault(StrEnum):
    broken_strip = auto()
    crossing_off_edge = auto()
    turning_angle = auto()
    side_angle = auto()
    length_mismatch = auto()


@dataclass(frozen=True)
class UnfoldingReport:
    passed: bool
    faults: tuple[PathFault, ...]
    max_turning_angle: float
    min_side_angle: float
    relative_length_error: float
    merged_short_legs: int


def _strip_is_connected(mesh: HalfEdgeMesh, start: int, end: int, strip: tuple) -> bool:
    after, origin, twin = mesh.next_half_edge, mesh.origin, mesh.twin
    if not strip:
        joined = [(origin == a) & (origin[after] == b) for a, b in ((start, end), (end, start))]
        return bool(np.any(joined))
    edges = [h for h, _ in strip]
    if min(edges) < 0 or max(edges) >= len(origin) or min(twin[edges]) < 0:
        return False
    steps = zip(edges, edges[1:], strict=False)
    return bool(
        origin[after[after[edges[0]]]] == start
        and origin[after[after[twin[edges[-1]]]]] == end
        and all(k in (after[twin[h]], after[after[twin[h]]]) for h, k in steps)
    )


def _fan_offsets(mesh: HalfEdgeMesh, v: int) -> tuple[dict[int, float], float]:
    """Counter-clockwise angle of every edge at ``v``, and the full turn (``inf`` if open)."""
    after, origin, twin = mesh.next_half_edge, mesh.origin, mesh.twin
    spokes = np.flatnonzero(origin == v).tolist()
    opening = [h for h in spokes if twin[h] < 0]
    h, total, offsets = (opening + spokes)[0], 0.0, {}
    for _ in spokes:
        incoming = after[after[h]]
        offsets[int(origin[after[h]])] = total
        total += float(_corner_angles(mesh)[h])
        h = twin[incoming]
    if opening:
        offsets[int(origin[incoming])], total = total, math.inf
    return offsets, total


def _angle_between(u: np.ndarray, w: np.ndarray) -> float:
    return math.atan2(abs(u[0] * w[1] - u[1] * w[0]), u[0] * w[0] + u[1] * w[1])


def _lay_out(mesh: HalfEdgeMesh, start: int, end: int, strip: tuple) -> tuple:
    """Unfold one strip from its edge lengths.

    Returns the largest turning angle, the merged leg count, and for each end a neighbour
    vertex with the path's counter-clockwise angle from it.
    """
    if not strip:  # along a mesh edge
        return 0.0, 0, (end, 0.0), (start, 0.0)
    after, origin, twin, size = mesh.next_half_edge, mesh.origin, mesh.twin, mesh.edge_length

    def third(h: int, p: np.ndarray, q: np.ndarray) -> np.ndarray:
        """Corner opposite ``h``, on the left of p -> q, by the law of cosines."""
        base, far, near = size[h], size[after[h]], size[after[after[h]]]
        x = (base * base + near * near - far * far) / (2.0 * base)
        y = math.sqrt(max(0.0, (near - x) * (near + x)))
        unit = (q - p) / base
        return p + x * unit + y * np.array((-unit[1], unit[0]))

    first = strip[0].half_edge
    p, q = np.zeros(2), np.array((size[first], 0.0))
    points = [third(first, p, q)]
    for (h, fraction), upcoming in zip(strip, (*strip[1:], None), strict=True):
        points.append(p + fraction * (q - p))
        tip = third(twin[h], q, p)
        if upcoming is not None:
            p, q = (p, tip) if upcoming.half_edge == after[twin[h]] else (tip, q)
    shortest = SHORT_LEG * np.linalg.norm(tip - points[0])
    bends = points[:1]
    for point in points[1:]:
        if min(np.linalg.norm(point - end) for end in (bends[-1], tip)) >= shortest:
            bends.append(point)
    merged = len(points) - len(bends)
    bends.append(tip)
    legs = np.diff(np.array(bends), axis=0)
    turning = max((_angle_between(u, w) for u, w in zip(legs, legs[1:], strict=False)), default=0.0)
    # The final face is (q, p, tip), so its first edge at tip leads to q.
    leave = (int(origin[first]), _angle_between(-points[0], legs[0]))
    last = twin[strip[-1].half_edge]
    arrive = (int(origin[last]), _angle_between(q - tip, -legs[-1]))
    return turning, merged, leave, arrive


def verify_path_unfolding(mesh: HalfEdgeMesh, path: GeodesicPath) -> UnfoldingReport:
    """Check that a path is straight, legal at pseudo-sources and as long as stated."""
    legs = list(zip(path.vertices, path.vertices[1:], path.strips, strict=False))
    listed = len(path.vertices) == len(path.strips) + 1
    if not listed or not all(_strip_is_connected(mesh, *leg) for leg in legs):
        return UnfoldingReport(False, (PathFault.broken_strip,), math.inf, -math.inf, math.inf, 0)

    laid = [_lay_out(mesh, *leg) for leg in legs]
    turning = max((row[0] for row in laid), default=0.0)
    side = math.inf
    for v, before, behind in zip(path.vertices[1:], laid, laid[1:], strict=False):
        offsets, total = _fan_offsets(mesh, v)
        (entry, entry_angle), (leaving, leaving_angle) = before[3], behind[2]
        spread = abs(offsets[entry] + entry_angle - offsets[leaving] - leaving_angle)
        side = min(side, spread, total - spread)

    length, start = 0.0, mesh.vertices[mesh.origin]
    for a, b, strip in legs:
        ends = [(start[h], start[mesh.next_half_edge[h]], f) for h, f in strip]
        cuts = [tail + f * (head - tail) for tail, head, f in ends]
        route = np.array([mesh.vertices[a], *cuts, mesh.vertices[b]])
        length += float(np.linalg.norm(np.diff(route, axis=0), axis=1).sum())
    error = abs(length - path.length) / length if length > 0.0 else abs(path.length)

    fractions = [f for strip in path.strips for _, f in strip]
    checks = (
        (PathFault.crossing_off_edge, all(abs(f - 0.5) <= 0.5 + PATH_LIMIT for f in fractions)),
        (PathFault.turning_angle, turning < PATH_LIMIT),
        (PathFault.side_angle, side >= math.pi - PATH_LIMIT),
        (PathFault.length_mismatch, error < PATH_LIMIT),
    )
    faults = tuple(fault for fault, holds in checks if not holds)
    merged = sum(row[1] for row in laid)
    return UnfoldingReport(not faults, faults, turning, side, error, merged)
