import importlib

import geodesic_vtp.mesh_io as mesh_io
import geodesic_vtp.native_build as native_build
import geodesic_vtp.oracle_vtp as oracle_vtp
import geodesic_vtp.simd_engine as simd_engine
import geodesic_vtp.bench_contract as bench_contract
from .mesh_io import build_half_edge_mesh, load_mesh
from .native_build import NativeBuildMode, audit_engine_sources, build_native
from .oracle_vtp import (
    solve_bruteforce_unfolding,
    solve_reference_geodesics,
    trace_path,
    verify_path_unfolding,
)
from .simd_engine import (
    EngineConfig,
    IsaMode,
    RetentionMode,
    ThreadBackend,
    solve_exact_geodesics_simd,
    solve_scalar_baseline,
)
from .bench_contract import run_comparator, run_oracle_sota_suite, verify_distance_parity
import geodesic_vtp.v5_engine as v5_engine
from .v5_engine import Case56Mode, PathRetention, V5BuildSystem, V5EngineConfig, V5SolveResult
from .v5_engine import audit_v5_sources, build_v5_library, solve_v5_geodesics

__version__ = "0.1.0"
__all__ = [
    "EngineConfig",
    "IsaMode",
    "NativeBuildMode",
    "RetentionMode",
    "ThreadBackend",
    "__version__",
    "audit_engine_sources",
    "build_half_edge_mesh",
    "build_native",
    "load_mesh",
    "mesh_io",
    "native_build",
    "oracle_vtp",
    "run_comparator",
    "run_oracle_sota_suite",
    "simd_engine",
    "solve_bruteforce_unfolding",
    "solve_exact_geodesics_simd",
    "solve_reference_geodesics",
    "solve_scalar_baseline",
    "bench_contract",
    "trace_path",
    "verify_distance_parity",
    "verify_path_unfolding",
]
__all__ += ["Case56Mode", "PathRetention", "V5BuildSystem", "V5EngineConfig", "V5SolveResult"]
__all__ += ["audit_v5_sources", "build_v5_library", "solve_v5_geodesics", "v5_engine"]

import geodesic_vtp.libigl_compat as libigl_compat
import geodesic_vtp.mesh_adapters as mesh_adapters
from .libigl_compat import exact_geodesic, exact_geodesic_path
from .mesh_adapters import MeshAdapterKind, MeshArrayView, attach_geodesic_attribute
from .mesh_adapters import extract_mesh_arrays, geodesic_distance_from_mesh

__all__ += ["exact_geodesic", "exact_geodesic_path", "geodesic_cli", "libigl_compat"]
__all__ += ["MeshAdapterKind", "MeshArrayView", "OutputFormat", "attach_geodesic_attribute"]
__all__ += ["extract_mesh_arrays", "geodesic_distance_from_mesh", "mesh_adapters"]
__all__ += ["run_geodesic_cli"]

import geodesic_vtp.release_verify as release_verify
from .release_verify import (
    RECORDED_BASELINES, ComparatorProvenance, RegressionMode, RegressionStatus, ReproMode,
    render_repro_markdown, run_repro_benchmark, verify_package_regression,
)

__all__ += [
    "release_verify", "RECORDED_BASELINES", "ComparatorProvenance", "RegressionMode",
    "RegressionStatus", "ReproMode", "render_repro_markdown", "run_repro_benchmark",
    "verify_package_regression",
]


def __getattr__(name: str):
    """Import the command line on first use, so ``python -m`` does not find it already loaded."""
    if name not in ("geodesic_cli", "OutputFormat", "run_geodesic_cli"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module("geodesic_vtp.geodesic_cli")
    return module if name == "geodesic_cli" else getattr(module, name)


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
