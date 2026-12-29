"""Array API, mesh adapters, Blender add-on and command line."""

import hashlib
import importlib.util
import json
import subprocess
import sys
import threading
import tomllib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import geodesic_vtp as package
from geodesic_vtp import geodesic_cli, mesh_io, oracle_vtp

ROOT = Path(__file__).resolve().parents[1]
KIND = package.MeshAdapterKind
BALL, SADDLE = mesh_io.icosphere_mesh(2), mesh_io.saddle_mesh(2)
MESHES = [BALL, SADDLE, mesh_io.genus_two_mesh(), mesh_io.without_faces(BALL, range(16))]
V, F = BALL.vertices, BALL.triangles
# A second component, which vertex 0 cannot reach.
SPLIT_V, SPLIT_F = np.concatenate((V, V + 5.0)), np.concatenate((F, F + len(V)))


def load_addon():
    path = ROOT / "blender_addon/ixapta_geodesic_vtp.py"
    spec = importlib.util.spec_from_file_location("ixapta_geodesic_vtp", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def library():
    return package.build_v5_library()


@pytest.fixture(scope="module")
def addon():
    return load_addon()


def reference(v, f, sources):
    mesh = mesh_io.build_half_edge_mesh(v, f)
    return oracle_vtp.solve_reference_geodesics(mesh, sources).distances


def assert_parity(expected, found):
    assert found.dtype == np.float64 and found.flags.c_contiguous
    reached = np.isfinite(expected)
    assert np.array_equal(expected[~reached], found[~reached])
    assert np.all(np.abs(found - expected)[reached] <= 1e-12 * expected[reached])


def padded(f, size=3):
    return np.insert(f, 0, size, axis=1).ravel()


def test_exact_geodesic_matches_oracle(library):
    for mesh in MESHES:
        v, f = mesh.vertices, mesh.triangles
        for sources in (0, [0], np.array([1, len(v) - 1, 1])):
            expected = reference(v, f, np.atleast_1d(sources))
            for threads in (1, 4):
                found = package.exact_geodesic(v, f, sources, threads=threads, library_path=library)
                assert_parity(expected, found)
            targets = [5, 2, 5]
            found = package.exact_geodesic(v, f, sources, targets, [], [], library_path=library)
            assert_parity(expected[targets], found)
    narrow = V.astype(np.float32)
    found = package.exact_geodesic(narrow, F.astype(np.int64), 3, library_path=library)
    assert_parity(reference(narrow, F, [3]), found)
    split = package.exact_geodesic(SPLIT_V, SPLIT_F, 0, library_path=library)
    assert np.isinf(split[len(V) :]).all()
    assert package.exact_geodesic(V, F, 0, [], library_path=library).shape == (0,)


def test_exact_geodesic_rejects_bad_input():
    for faces in ({"fs": [0]}, {"ft": np.array([1])}):
        with pytest.raises(NotImplementedError):
            package.exact_geodesic(V, F, 0, **faces)
    wide = F.astype(np.int64)
    wide[0, 0] += 2**32  # would wrap to a valid index
    bad = [(V, F, s) for s in ([], -1, len(V), 0.5, [[0]], True, None)]
    bad += [(V, F, 0, t) for t in (-1, len(V), [0.5])]
    bad += [(V[:, :2], F, 0), (V.ravel(), F, 0), (V.astype(int), F, 0), (V * np.nan, F, 0)]
    bad += [(V, padded(F).reshape(-1, 4), 0), (V, F.astype(float), 0), (V, wide, 0), (V, -F, 0)]
    for query in bad:
        with pytest.raises(ValueError):
            package.exact_geodesic(*query)
    for ends in ((0, [1]), ([0, 1], 2), (0, -1), (0, 1.0)):
        with pytest.raises(ValueError):
            package.exact_geodesic_path(V, F, *ends)


def test_paths_unfold_straight(library):
    crossings = 0
    for mesh in MESHES:
        v, f = mesh.vertices, mesh.triangles
        expected = reference(v, f, [0])
        for target in np.flatnonzero(np.isfinite(expected))[::9].tolist():
            path = package.exact_geodesic_path(v, f, 0, target, library_path=library)
            report = oracle_vtp.verify_path_unfolding(mesh, path)
            assert report.passed and report.max_turning_angle < 1e-10
            assert (path.vertices[0], path.vertices[-1]) == (0, target)
            assert path.length == pytest.approx(expected[target], rel=1e-12, abs=0.0)
            crossings += sum(map(len, path.strips))
    assert crossings > 0
    with pytest.raises(ValueError):
        package.exact_geodesic_path(SPLIT_V, SPLIT_F, 0, len(V), library_path=library)


def test_adapters_share_memory_and_agree(library):
    v, f = V.copy(), F.copy()
    cells = padded(f)
    supported = [
        (KIND.RAW_ARRAYS, (v, f), f),
        (KIND.HALF_EDGE, BALL, BALL.triangles),
        (KIND.TRIMESH, SimpleNamespace(vertices=v, faces=f), f),
        (KIND.PYVISTA_VTK, SimpleNamespace(points=v, faces=cells, n_strips=0), cells),
        # Open3D vectors are not arrays, but expose their buffer.
        (KIND.OPEN3D, SimpleNamespace(vertices=memoryview(v), triangles=memoryview(f)), f),
    ]
    assert [kind for kind, _, _ in supported] == list(KIND)
    expected = reference(V, F, [0, 7])
    for kind, mesh, face_buffer in supported:
        view = package.extract_mesh_arrays(mesh)
        assert view.kind is kind and view.zero_copy_vertices and view.zero_copy_triangles
        assert np.shares_memory(view.vertices, V if kind is KIND.HALF_EDGE else v)
        assert np.shares_memory(view.triangles, face_buffer)
        assert np.array_equal(view.vertices, V) and np.array_equal(view.triangles, F)
        for targets in (range(len(V)), [4, 2]):
            found = package.geodesic_distance_from_mesh(mesh, [0, 7], targets, library_path=library)
            assert_parity(expected[targets], found)
    copied = package.extract_mesh_arrays((V.tolist(), F))
    assert (copied.zero_copy_vertices, copied.zero_copy_triangles) == (False, True)


def test_adapters_reject_other_meshes():
    quads = padded(np.arange(16).reshape(4, 4), 4)  # 20 entries, a multiple of 4
    mixed = np.concatenate((padded(F[:1]), quads))
    for cells in (quads, mixed, padded(F)[:-1], padded(F).reshape(-1, 4), padded(F) * 1.0):
        with pytest.raises(ValueError):
            package.extract_mesh_arrays(SimpleNamespace(points=V, faces=cells))
    stripped = SimpleNamespace(points=V, faces=padded(F), n_strips=1)
    for mesh in (stripped, SimpleNamespace(vertices=V, faces=padded(F).reshape(-1, 4))):
        with pytest.raises(ValueError):
            package.extract_mesh_arrays(mesh)
    for unsupported in (V, (V, F, F), SimpleNamespace(vertices=V), None):
        with pytest.raises(TypeError):
            package.extract_mesh_arrays(unsupported)


def test_attach_geodesic_attribute():
    distances = np.linspace(0.0, 1.0, len(V))
    surface = SimpleNamespace(points=V, faces=padded(F), point_data={})
    solid = SimpleNamespace(vertices=V, faces=F, vertex_attributes={})
    for mesh, table in ((surface, surface.point_data), (solid, solid.vertex_attributes)):
        stored = package.attach_geodesic_attribute(mesh, distances)
        assert table["geodesic_distance"] is stored and np.array_equal(stored, distances)
        with pytest.raises(ValueError):
            package.attach_geodesic_attribute(mesh, distances[1:], "short")
        assert set(table) == {"geodesic_distance"}
    with pytest.raises(TypeError):
        package.attach_geodesic_attribute(SimpleNamespace(vertices=V, triangles=F), distances)


class Collection:
    """A bpy collection holding one flat array per property."""

    def __init__(self, count, **columns):
        self.count, self.columns = count, columns

    def __len__(self):
        return self.count

    def foreach_get(self, name, out):
        out[:] = self.columns[name]

    def foreach_set(self, name, values):
        self.columns[name] = np.array(values)


class Layers(dict):
    """bpy attributes; like Blender, ``new`` renames instead of overwriting."""

    def new(self, name, type, domain):
        name = f"{name}.001" if name in self else name
        self[name] = SimpleNamespace(name=name, kind=(type, domain), data=Collection(0))
        return self[name]

    def remove(self, layer):
        del self[layer.name]


def blender_mesh(v, f, selected=()):
    return SimpleNamespace(
        vertices=Collection(len(v), co=v.ravel(), select=np.isin(np.arange(len(v)), selected)),
        polygons=Collection(len(f), loop_total=np.full(len(f), f.shape[1])),
        loops=Collection(f.size, vertex_index=f.ravel()),
        attributes=Layers(),
        color_attributes=Layers(),
        update=lambda: None,
    )


def test_blender_addon_without_blender(addon, library):
    assert importlib.util.find_spec("bpy") is None and not hasattr(addon, "register")
    keys = {"name", "author", "version", "blender", "location", "description", "category"}
    assert keys <= addon.bl_info.keys()
    assert (addon.bl_info["blender"], addon.bl_info["category"]) == ((3, 6, 0), "Mesh")
    narrow = SPLIT_V.astype(np.float32)
    expected = reference(narrow, SPLIT_F, [0, 3])
    found = addon.compute_mesh_geodesic_distances(narrow, SPLIT_F, [0, 3], library_path=library)
    assert_parity(expected, found)

    mesh = blender_mesh(narrow, SPLIT_F)
    for _ in range(2):  # the second run replaces the layers
        summary = addon.apply_geodesic_to_blender_mesh(mesh, [0, 3], library_path=library)
        assert (len(mesh.attributes), len(mesh.color_attributes)) == (1, 1)
    assert summary["reachable_count"] == len(V) == summary["vertex_count"] / 2
    assert summary["max_distance"] == found[: len(V)].max()
    values = mesh.attributes["geodesic_distance"]
    colors = mesh.color_attributes["GeodesicDistance"]
    assert (values.kind, colors.kind) == (("FLOAT", "POINT"), ("FLOAT_COLOR", "POINT"))
    assert np.array_equal(values.data.columns["value"], found.astype(np.float32))
    rgba = addon.normalize_distances_to_rgba(found)
    assert np.array_equal(colors.data.columns["color"], rgba.ravel())


def test_blender_colors_and_rejections(addon):
    rgba = addon.normalize_distances_to_rgba([0.0, 1.0, np.inf, 2.0])
    assert rgba.shape == (4, 4) and rgba.dtype == np.float32
    assert rgba.min() >= 0.0 and rgba.max() <= 1.0 and (rgba[:, 3] == 1.0).all()
    assert np.array_equal(rgba[2], np.array((0.2, 0.2, 0.2, 1.0), np.float32))
    assert len(np.unique(rgba, axis=0)) == 4
    assert np.isfinite(addon.normalize_distances_to_rgba([0.0, np.inf])).all()
    for bad in ([np.nan], [-1.0], [-np.inf], [[0.0]]):
        with pytest.raises(ValueError):
            addon.normalize_distances_to_rgba(bad)
    quads = blender_mesh(V, np.arange(12).reshape(3, 4))  # as many loops as four triangles
    with pytest.raises(ValueError, match="triangle"):
        addon.apply_geodesic_to_blender_mesh(quads, [0])
    assert not quads.attributes and not quads.color_attributes


STUB = """
from types import SimpleNamespace
registered, menu = [], []
class Operator:
    def report(self, kind, message): print(*kind, message)
types = SimpleNamespace(Operator=Operator, VIEW3D_MT_object=menu)
props = SimpleNamespace(IntProperty=lambda **options: options["default"])
utils = SimpleNamespace(register_class=registered.append, unregister_class=registered.remove)
"""
DRIVE = """
from types import SimpleNamespace
import bpy
import test_adapters_blender_cli as t
addon = t.load_addon()
addon.register()
(kind,), (entry,) = bpy.registered, bpy.menu
entry(SimpleNamespace(layout=SimpleNamespace(operator=print)), None)
for selected, outcome in (((0, 3), "FINISHED"), ((), "CANCELLED")):
    data = t.blender_mesh(t.V, t.F, selected)
    active = SimpleNamespace(type="MESH", mode="OBJECT", data=data)
    context = SimpleNamespace(active_object=active)
    operator = kind()
    operator.threads = 1
    assert kind.poll(context) and operator.execute(context) == {outcome}
    assert len(data.attributes) == bool(selected)
active.mode = "EDIT"
assert not kind.poll(context)
addon.unregister()
assert not bpy.registered and not bpy.menu
"""


def run_python(*arguments, paths=()):
    path = ":".join(map(str, (ROOT / "src", *paths)))
    command = ["env", f"PYTHONPATH={path}", sys.executable, "-B", *map(str, arguments)]
    return subprocess.run(command, capture_output=True, text=True, timeout=60)


def test_blender_operator_with_stub_bpy(tmp_path, library):
    (tmp_path / "bpy.py").write_text(STUB)
    done = run_python("-c", DRIVE, paths=(tmp_path, ROOT / "tests"))
    assert done.returncode == 0, done.stderr
    assert done.stdout.split()[:2] == ["mesh.ixapta_geodesic_vtp", "INFO"]
    assert "ERROR" in done.stdout


def test_cli_solves_and_traces(tmp_path, library, capsys):
    target = len(SADDLE.vertices) - 1
    expected = reference(SADDLE.vertices, SADDLE.triangles, [0, 1])
    source, output = tmp_path / "mesh", tmp_path / "out"
    for mesh_format in (mesh_io.MeshFormat.obj, mesh_io.MeshFormat.off):
        source.write_bytes(mesh_io.serialize_mesh(SADDLE, mesh_format))
        solve = ["solve", "--mesh", source, "--format", mesh_format, "--sources", "0,1"]
        solve += ["--threads", 2, "--output", output, "--library-path", library]
        solve += ["--trace-target", target, "--output-format"]
        assert package.run_geodesic_cli([*map(str, solve), "json"]) == 0
        report = json.loads(output.read_text())
        assert_parity(expected, np.array(report["distances"]))
        found = report["path"]
        strips = [
            tuple(oracle_vtp.EdgeCrossing(c["half_edge"], c["fraction"]) for c in strip)
            for strip in found["strips"]
        ]
        path = oracle_vtp.GeodesicPath(tuple(found["vertices"]), tuple(strips), found["length"])
        checked = oracle_vtp.verify_path_unfolding(SADDLE, path)
        assert checked.passed and checked.max_turning_angle < 1e-10
        assert path.length == report["distances"][target]

        assert package.run_geodesic_cli([*map(str, solve), "text"]) == 0
        rows = [line.split() for line in output.read_text().splitlines()]
        assert [float(r[2]) for r in rows if r[0] == "distance"] == report["distances"]
        assert [int(r[1]) for r in rows if r[0] == "path_vertex"] == found["vertices"]
        assert sum(r[0] == "path_crossing" for r in rows) == sum(map(len, strips)) > 0

    split = mesh_io.build_half_edge_mesh(SPLIT_V, SPLIT_F)
    source.write_bytes(mesh_io.serialize_mesh(split, mesh_io.MeshFormat.off))
    plain = ["solve", "--mesh", str(source), "--format", "off", "--sources", "0"]
    assert package.run_geodesic_cli([*plain, "--output", str(output)]) == 0
    report = json.loads(output.read_text())
    assert report["path"] is None and report["distances"][len(V) :] == [None] * len(V)

    output.unlink()
    failing = [["--trace-target", str(len(V))], ["--trace-target", "-1"], ["--threads", "0"]]
    failing += [["--sources", "999"], ["--format", "obj"], ["--mesh", str(tmp_path / "absent")]]
    for extra in failing:
        assert package.run_geodesic_cli([*plain, "--output", str(output), *extra]) == 1
    malformed = [[], ["paint"], plain, ["info", "--threads", "1"]]
    malformed += [[*plain, "--output", "x", *e] for e in (["--format", "stl"], ["--sources", "a"])]
    for arguments in malformed:
        assert package.run_geodesic_cli(arguments) == 2
    assert not output.exists() and capsys.readouterr().err


def test_cli_info(library, capsys):
    assert geodesic_cli.main(["info", "--library-path", str(library)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["version"] == package.__version__ == "0.1.0"
    assert report["library"] == {"path": str(library), "isa_available": True}
    assert set(report["adapters"]) == {"trimesh", "pyvista", "open3d", "bpy"}
    module = "geodesic_vtp.geodesic_cli"
    done = run_python("-m", module, "info", "--library-path", library)
    assert done.returncode == 0 and json.loads(done.stdout) == report
    assert run_python("-m", module, "paint").returncode == 2


def test_packaging():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert "build-system" not in pyproject and "scripts" not in pyproject["project"]
    lines = (ROOT / "LICENSE").read_text().splitlines()
    assert lines[0] == "MIT License" and "Copyright (c) 2026 Ixapta" in lines
    assert all(hasattr(package, name) for name in package.__all__)
    assert len(set(package.__all__)) == len(package.__all__)


def test_activation_witness(tmp_path, library, capsys):
    assert threading.current_thread() is threading.main_thread()

    def digest(array):
        return hashlib.sha256(array.tobytes()).hexdigest()

    solid = SimpleNamespace(vertices=V, faces=F, vertex_attributes={})
    for name in ("first.json", "second.json"):
        distances = package.exact_geodesic(V, F, 0, library_path=library)
        path = package.exact_geodesic_path(V, F, 0, 9, library_path=library)
        same = package.geodesic_distance_from_mesh(solid, 0, library_path=library)
        witness = {
            "exact_geodesic": digest(distances),
            "exact_geodesic_path": [path.vertices, path.strips, path.length],
            "extract_mesh_arrays": package.extract_mesh_arrays(solid).kind,
            "geodesic_distance_from_mesh": digest(same),
            "attach_geodesic_attribute": digest(package.attach_geodesic_attribute(solid, same)),
            "run_geodesic_cli": package.run_geodesic_cli(["info", "--library-path", str(library)]),
        }
        (tmp_path / name).write_text(json.dumps(witness, sort_keys=True))
    assert (tmp_path / "first.json").read_bytes() == (tmp_path / "second.json").read_bytes()
