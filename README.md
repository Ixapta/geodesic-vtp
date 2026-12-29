<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/ixapta-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/ixapta-logo-light.svg">
    <img alt="Ixapta" src="assets/ixapta-logo-light.svg" width="96">
  </picture>
</p>

# geodesic-vtp: Ixapta Exact Polyhedral Geodesics

Compute exact FP64 polyhedral geodesics on triangle meshes with a zero-trigonometry native solver. Get distances from one or more source vertices and trace shortest paths across triangle interiors.

## The saddle-apex fix

We found a Case 5 saddle-apex bug in the VTP algorithm published at SIGGRAPH 2016. On the Stanford Dragon with 871k triangles, the uncorrected pruning rule overestimated distances by up to **1.74%**. The fix carries two bits, `kLoApex` and `kHiApex`, to track apex endpoints and protect saddle-apex windows from unsafe pruning. The recorded run corrected 590 vertices and agreed with the strict no-Case-5/6 oracle to a maximum relative error of **≤ 2.60e-15**.

## Recorded SOTA benchmarks

Recorded reference measurements on an **AMD EPYC Zen 3, 8-core** host. Speedups are ratios against the named comparator on that host. Greater-than values are recorded lower bounds.

| Mesh | Triangles | geodesic-vtp | vs upstream VTP | vs libigl::exact_geodesic | vs CGAL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stanford Bunny | 69.5k | 60.8 ms | 3.87× | 117× | 82× |
| Stanford Dragon | 193.6k | 148.9 ms | 4.30× | 254× | 49× |
| Anisotropic 25:1 Terrain | 203.5k | 554.0 ms | 2.17× | >217× | >325× |
| Stanford Armadillo | 345.9k | 198.5 ms | 6.08× | 495× | 183× |
| Stanford Dragon, source 0 | 870.8k | 923.7 ms | 4.64× | >130× | >240× |
| Stanford Dragon, source 145615 | 870.8k | 748.5 ms | 5.79× | >130× | >240× |

Both Dragon 871k solves finished in under a second. The recorded benchmark reported zero trig symbols, clean ASan/UBSan/LSan runs, and bitwise 4T == 8T distance determinism. The release record has no peak RSS values.

## Quickstart with NumPy and libigl-style calls

Use Python 3.12 or newer. Run `pip install .` from the checkout root to install the package with its native sources, or install NumPy and set `PYTHONPATH=src` to run from the checkout. The first solve builds and caches the native library in the system temporary directory.

```python
from geodesic_vtp import exact_geodesic, exact_geodesic_path
from geodesic_vtp.mesh_io import tetrahedron_mesh

mesh = tetrahedron_mesh()
v, f = mesh.vertices, mesh.triangles
distances = exact_geodesic(v, f, vs=[0], vt=[1, 2])
path = exact_geodesic_path(v, f, source=0, target=2)
print(distances, path.length)
```

Pass `vt=None` for all vertices. The array wrapper accepts float32 or float64 positions and int32 or int64 triangle indices. Unreachable vertices have infinite distance. A traced path stores its length, edge crossings, and bend vertices.

## trimesh, PyVista, and Open3D

Pass an existing `trimesh.Trimesh`, `pyvista.PolyData` with triangular faces, or legacy `open3d.geometry.TriangleMesh` to the same adapter. Mesh extraction uses zero-copy views where supported by the input buffers. PyVista's padded cells require repacking, and the solver validates and prepares its own topology.

```python
from geodesic_vtp import geodesic_distance_from_mesh

distances = geodesic_distance_from_mesh(mesh_object, sources=[0], threads=4)
```

Here `mesh_object` is the triangle mesh you loaded with your preferred library. Omit `targets` to return a distance for every vertex.

## Blender add-on

With a Blender build that uses Python 3.12 or newer, make the checkout's `src` directory available on Blender's Python path. Install [the add-on](blender_addon/ixapta_geodesic_vtp.py) from Preferences → Add-ons and enable **Ixapta Exact Geodesic Distance**. Triangulate the mesh, select source vertices in Edit Mode, then switch to Object Mode and choose **Object → Exact Geodesic Distance**. The operator writes `geodesic_distance` and the `GeodesicDistance` color attribute to the active mesh.

## Command-line solver

```sh
PYTHONPATH=src python -m geodesic_vtp.geodesic_cli solve \
  --mesh mesh.obj --format obj --sources 0,1 --threads 4 --output distances.json \
  --output-format json --trace-target 2
```

Use `--help` to see accepted mesh formats and commands.

## Standalone CMake build

Build the C++20 shared and static libraries with CMake 3.20 or newer. On a machine without AVX2 and FMA, configure with `-DGEODESIC_VTP_AVX2=OFF`.

```sh
cmake -S native -B build
cmake --build build --config Release
```

The C interface is declared in `native/include/geo_v5_abi.h`. Python commands also accept `--library-path` pointing to the built v5 shared library.

## One-command reproduction and regression

Run these from the checkout root. Both commands can reuse a v5 shared library supplied through `--library-path`.

```sh
PYTHONPATH=src python benchmarks/repro_vs_vtp_libigl.py --json-out repro.json
PYTHONPATH=src python benchmarks/verify_package_regression.py
```

The offline smoke benchmark compares the v5 engine and the in-repo scalar VTP baseline on synthetic meshes up to 5,120 triangles. It also times the Python oracle on the smaller mesh. The gate checks strict Case 5/6 agreement, independent oracle parity, path unfolding, repeated 4T and 8T distance hashes, native trig references, and propagated window counts on a 64×40 torus. Set the window ceilings with `--max-torus-windows-1t` (default 115000) and `--max-torus-windows-4t` (default 135000). Its same-host performance floor compares warmed median v5 1T and scalar baseline solve times. Timing fields are excluded from replay hashes.

Use `--mode live-comparators` with an installed libigl Python binding to measure libigl locally. The commands exit unsuccessfully with `comparator-unavailable` when that binding is absent. The reference table above is historical, and the offline run needs no Stanford datasets.

## Caveats

- Use consistently oriented 2-manifold triangle meshes. Boundaries are supported.
- The extreme 25:1 anisotropic terrain saw a 2.17× speedup versus upstream VTP, compared with 3.87×–6.08× on the recorded laser scans. Expect scaling to vary with the mesh and host.
- The libigl-style interface supports vertex-only sources and targets. Nonempty face parameters `fs` and `ft` raise `NotImplementedError`.
- Source checkouts and installed packages both need a C++20 compiler at first use until prebuilt binary wheels ship.

Distributed under the [MIT License](LICENSE).
