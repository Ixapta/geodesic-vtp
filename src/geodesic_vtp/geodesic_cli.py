"""Command line: ``python -m geodesic_vtp.geodesic_cli {solve,info} ...``."""

from __future__ import annotations

import argparse
import ctypes
import json
import sys
from collections.abc import Sequence
from enum import StrEnum, auto
from pathlib import Path
from typing import NoReturn

from .mesh_adapters import installed_libraries
from .mesh_io import HalfEdgeMesh, MeshFormat, load_mesh
from .oracle_vtp import GeodesicPath, trace_path
from .v5_engine import PathRetention, V5EngineConfig, build_v5_library, solve_v5_geodesics

# Repeated from the package, which imports this module.
PACKAGE_VERSION = "0.1.0"


class OutputFormat(StrEnum):
    JSON = auto()
    TEXT = auto()


class UsageError(ValueError):
    """The arguments do not parse."""


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise UsageError(f"{self.format_usage()}{self.prog}: {message}")


def _path_record(mesh: HalfEdgeMesh, path: GeodesicPath) -> dict:
    """``fraction`` is measured from the first vertex of ``edge`` to the second."""
    heads = mesh.origin[mesh.next_half_edge]
    strips = [
        [
            {"half_edge": h, "edge": [int(mesh.origin[h]), int(heads[h])], "fraction": fraction}
            for h, fraction in strip
        ]
        for strip in path.strips
    ]
    return {"length": path.length, "vertices": list(path.vertices), "strips": strips}


def _text_report(distances: list[float], path: dict | None) -> str:
    lines = [f"distance {v} {value!r}" for v, value in enumerate(distances)]
    if path is not None:
        lines.append(f"path_length {path['length']!r}")
        for vertex, strip in zip(path["vertices"], [*path["strips"], []], strict=True):
            lines.append(f"path_vertex {vertex}")
            for crossing in strip:
                a, b = crossing["edge"]
                lines.append(f"path_crossing {a} {b} {crossing['fraction']!r}")
    return "\n".join(lines) + "\n"


def _json_report(distances: list[float], path: dict | None) -> str:
    """JSON has no infinity, so unreachable vertices are null."""
    reached = [None if value == float("inf") else value for value in distances]
    return json.dumps({"distances": reached, "path": path}, allow_nan=False, indent=1) + "\n"


def _solve(args: argparse.Namespace) -> None:
    mesh = load_mesh(args.mesh, args.format)
    traced = args.trace_target is not None
    retention = PathRetention.WITH_PATHS if traced else PathRetention.DISTANCES_ONLY
    config = V5EngineConfig(args.threads, retention=retention)
    result = solve_v5_geodesics(mesh, args.sources, config, args.library_path)
    path = _path_record(mesh, trace_path(result.geodesics, args.trace_target)) if traced else None
    render = _text_report if args.output_format is OutputFormat.TEXT else _json_report
    args.output.write_text(render(result.distances.tolist(), path), encoding="utf-8")


def _info(args: argparse.Namespace) -> None:
    path = build_v5_library() if args.library_path is None else args.library_path.resolve()
    runnable = bool(ctypes.CDLL(str(path)).geo_v5_isa_available())
    report = {
        "version": PACKAGE_VERSION,
        "library": {"path": str(path), "isa_available": runnable},
        "adapters": installed_libraries(),
    }
    print(json.dumps(report, indent=1, sort_keys=True))


def _source_list(text: str) -> list[int]:
    return [int(field) for field in text.split(",")]


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="geodesic_cli", description="Exact geodesics on triangle meshes.")
    commands = parser.add_subparsers(required=True, metavar="{solve,info}")
    solve = commands.add_parser("solve", help="write the distance from the sources to each vertex")
    solve.set_defaults(run=_solve)
    solve.add_argument("--mesh", type=Path, required=True)
    solve.add_argument("--format", type=MeshFormat, choices=list(MeshFormat), required=True)
    solve.add_argument("--sources", type=_source_list, required=True, help="such as 0,1")
    solve.add_argument("--threads", type=int, default=1)
    solve.add_argument("--output", type=Path, required=True)
    solve.add_argument(
        "--output-format", type=OutputFormat, choices=list(OutputFormat), default=OutputFormat.JSON
    )
    solve.add_argument("--trace-target", type=int, help="also write the path to this vertex")
    info = commands.add_parser("info", help="print the engine and adapter status as JSON")
    info.set_defaults(run=_info)
    for command in (solve, info):
        command.add_argument("--library-path", type=Path, help="use this build of the engine")
    return parser


def run_geodesic_cli(argv: Sequence[str]) -> int:
    """Run one command. Returns 0, 1 on failure or 2 on bad usage, with the reason on stderr."""
    try:
        args = _parser().parse_args(argv)
        args.run(args)
    except UsageError as error:
        print(error, file=sys.stderr)
        return 2
    except (ValueError, OSError, RuntimeError) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return run_geodesic_cli(sys.argv[1:] if argv is None else argv)


if __name__ == "__main__":
    sys.exit(main())
