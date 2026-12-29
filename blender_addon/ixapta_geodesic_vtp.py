"""Blender add-on: colour a triangle mesh by exact geodesic distance.

Needs the ``geodesic_vtp`` package on Blender's Python path, such as the
``src`` directory of a checkout, and therefore a Blender whose Python that package supports.
Everything but the operator also works without Blender.
"""

import importlib.util

import numpy as np

from geodesic_vtp.libigl_compat import exact_geodesic

bl_info = {
    "name": "Ixapta Exact Geodesic Distance",
    "author": "Ixapta",
    "version": (0, 1, 0),
    "blender": (3, 6, 0),
    "location": "3D Viewport > Object Mode > Object > Exact Geodesic Distance",
    "description": "Exact geodesic distance from the selected vertices, as attributes",
    "warning": "Needs Python 3.12 or later and the geodesic_vtp package",
    "category": "Mesh",
}

UNREACHABLE_RGBA = (0.2, 0.2, 0.2, 1.0)
# Evenly spaced from the sources (dark blue) to the farthest vertex (yellow).
RAMP = np.array(
    [
        (0.27, 0.00, 0.33),
        (0.23, 0.32, 0.55),
        (0.13, 0.57, 0.55),
        (0.37, 0.79, 0.38),
        (0.99, 0.91, 0.14),
    ]
)


def compute_mesh_geodesic_distances(
    vertices, triangles, source_vertices, *, library_path=None, threads=1
):
    """Float64 distance from the nearest source to every vertex; ``inf`` if unreachable."""
    return exact_geodesic(
        vertices, triangles, source_vertices, threads=threads, library_path=library_path
    )


def normalize_distances_to_rgba(distances):
    """(N, 4) float32 colours along RAMP, and UNREACHABLE_RGBA where the distance is ``inf``."""
    values = np.asarray(distances, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("distances must be one-dimensional")
    if not (values >= 0.0).all():
        raise ValueError("distances must not be negative or NaN")
    reached = np.isfinite(values)
    farthest = values[reached].max(initial=0.0)
    share = values[reached] / farthest if farthest > 0.0 else values[reached]
    colors = np.empty((len(values), 4), np.float32)
    colors[:] = UNREACHABLE_RGBA
    stops = np.linspace(0.0, 1.0, len(RAMP))
    for channel in range(3):
        colors[reached, channel] = np.interp(share, stops, RAMP[:, channel])
    return colors


def _read(collection, name, dtype, width=1):
    flat = np.empty(len(collection) * width, dtype)
    collection.foreach_get(name, flat)
    return flat


def _write_point_layer(layers, name, kind, field, values):
    """Replace the layer ``name``; ``new`` alone would add a second one with a suffix."""
    existing = layers.get(name)
    if existing is not None:
        layers.remove(existing)
    layers.new(name=name, type=kind, domain="POINT").data.foreach_set(field, values.ravel())


def apply_geodesic_to_blender_mesh(
    mesh_data,
    source_vertices,
    *,
    attribute_name="geodesic_distance",
    color_name="GeodesicDistance",
    library_path=None,
    threads=1,
):
    """Write distances and their colours onto a ``bpy.types.Mesh`` and return a summary.

    Any object with the same collections and ``foreach_get``/``foreach_set`` will do. The mesh
    is unchanged if this raises.
    """
    if attribute_name == color_name:
        raise ValueError("the distance and colour attributes need different names")
    if not (_read(mesh_data.polygons, "loop_total", np.int32) == 3).all():
        raise ValueError("every polygon must be a triangle; triangulate the mesh first")
    vertices = _read(mesh_data.vertices, "co", np.float32, 3).reshape(-1, 3)
    triangles = _read(mesh_data.loops, "vertex_index", np.int32).reshape(-1, 3)
    distances = compute_mesh_geodesic_distances(
        vertices, triangles, source_vertices, library_path=library_path, threads=threads
    )
    colors = normalize_distances_to_rgba(distances)
    stored = distances.astype(np.float32)
    _write_point_layer(mesh_data.attributes, attribute_name, "FLOAT", "value", stored)
    _write_point_layer(mesh_data.color_attributes, color_name, "FLOAT_COLOR", "color", colors)
    mesh_data.update()
    reached = np.isfinite(distances)
    return {
        "vertex_count": len(vertices),
        "triangle_count": len(triangles),
        "reachable_count": int(reached.sum()),
        "max_distance": float(distances[reached].max()),
    }


if importlib.util.find_spec("bpy") is not None:
    import bpy

    class MESH_OT_ixapta_geodesic_vtp(bpy.types.Operator):
        """Colour the mesh by exact geodesic distance from its selected vertices"""

        bl_idname = "mesh.ixapta_geodesic_vtp"
        bl_label = "Exact Geodesic Distance"
        bl_options = {"REGISTER", "UNDO"}

        threads: bpy.props.IntProperty(name="Threads", default=1, min=1, max=16)

        @classmethod
        def poll(cls, context):
            active = context.active_object
            return active is not None and active.type == "MESH" and active.mode == "OBJECT"

        def execute(self, context):
            mesh = context.active_object.data
            sources = np.flatnonzero(_read(mesh.vertices, "select", np.bool_))
            if len(sources) == 0:
                self.report({"ERROR"}, "Select at least one source vertex")
                return {"CANCELLED"}
            summary = apply_geodesic_to_blender_mesh(mesh, sources, threads=self.threads)
            self.report({"INFO"}, f"Farthest vertex is at {summary['max_distance']:.6g}")
            return {"FINISHED"}

    def _draw_menu_entry(menu, context):
        menu.layout.operator(MESH_OT_ixapta_geodesic_vtp.bl_idname)

    def register():
        bpy.utils.register_class(MESH_OT_ixapta_geodesic_vtp)
        bpy.types.VIEW3D_MT_object.append(_draw_menu_entry)

    def unregister():
        bpy.types.VIEW3D_MT_object.remove(_draw_menu_entry)
        bpy.utils.unregister_class(MESH_OT_ixapta_geodesic_vtp)
