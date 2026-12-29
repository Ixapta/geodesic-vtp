"""Compile, run and audit the native code. All products go under TMPDIR."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from enum import StrEnum, auto
from pathlib import Path

_NATIVE_SENTINEL = Path("src/v5/geo_v5_solver.cpp")


def _resolve_native_root(module_file: Path | str | None = None) -> Path:
    """The checkout's ``native``, else the ``_native`` that a wheel installs beside this module."""
    origin = Path(__file__ if module_file is None else module_file).resolve()
    packaged = origin.parent / "_native"
    checkout = origin.parents[2] / "native" if len(origin.parents) > 2 else packaged
    if (checkout / _NATIVE_SENTINEL).is_file():
        return checkout
    return packaged if (packaged / _NATIVE_SENTINEL).is_file() else checkout


NATIVE_ROOT = _resolve_native_root()


def native_root_path() -> Path:
    """The native sources this installation builds from."""
    return NATIVE_ROOT


class NativeBuildMode(StrEnum):
    release = auto()
    asan_ubsan = auto()
    alloc_audit = auto()


# Trigonometry and std::list are banned from the first set; the baseline is defined by them.
AUDITED_SOURCES = ("include", "src/engine", "src/driver")
EXCLUDED_SOURCES = ("src/baseline",)
_LIBRARY = ("-fPIC", "-shared", "-fvisibility=hidden")
_DRIVER = ("driver", ("src/engine", "src/driver"))
_SANITIZE = ("-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fno-inline")
_PRODUCTS = {  # (file name, source directories, extra flags)
    NativeBuildMode.release: (
        ("engine", ("src/engine",), _LIBRARY),
        ("in_repo_scalar_vtp", EXCLUDED_SOURCES, _LIBRARY),
    ),
    NativeBuildMode.asan_ubsan: ((*_DRIVER, _SANITIZE),),
    NativeBuildMode.alloc_audit: ((*_DRIVER, ("-DGEO_COUNT_ALLOCATIONS",)),),
}


class NativeBuildError(RuntimeError):
    """A compiler or binary tool failed."""


class MissingToolError(NativeBuildError):
    """No suitable tool is installed."""


@dataclass(frozen=True)
class NativeBuild:
    mode: NativeBuildMode
    directory: Path
    flags: tuple[str, ...]

    @property
    def diagnostics(self) -> str:
        """What the compiler printed."""
        return (self.directory / "compile.log").read_text()


def find_tool(*names: str) -> str:
    for path in filter(None, map(shutil.which, names)):
        return path
    raise MissingToolError(f"none of {names} is installed")


def _run(command: list[str]) -> str:
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode:
        raise NativeBuildError(f"{' '.join(command)}\n{done.stderr}")
    return done.stdout + done.stderr


def build_native(mode: NativeBuildMode, native_root: Path = NATIVE_ROOT) -> NativeBuild:
    """Build one mode, or reuse a build of the same sources, flags and compiler."""
    opt_level = 3
    flags = (
        *("-std=c++20", f"-O{opt_level}", "-Wall", "-Wextra", "-Wpedantic", "-Wshadow"),
        *("-ffp-contract=off", "-fno-math-errno", "-fopenmp", "-pthread"),
        f"-I{native_root / 'include'}",
    )
    compiler = find_tool("c++", "g++", "clang++")
    identity = _run([compiler, "--version"]), compiler, flags, _PRODUCTS[mode]
    digest = hashlib.sha256(repr(identity).encode())
    for path in sorted(p for p in native_root.rglob("*") if p.is_file()):
        digest.update(repr((str(path), path.read_bytes())).encode())
    root = Path(tempfile.gettempdir()) / f"geodesic-native-{os.getuid()}"
    root.mkdir(mode=0o700, exist_ok=True)
    if root.lstat().st_uid != os.getuid():
        raise NativeBuildError(f"{root} belongs to another user")
    target = root / f"{mode}-{digest.hexdigest()[:32]}"
    build = NativeBuild(mode, target, flags)
    if target.is_dir():
        return build
    with tempfile.TemporaryDirectory(dir=root) as scratch, ThreadPoolExecutor(4) as pool:
        stage, logs, command = Path(scratch) / "stage", [], [compiler, *flags]
        stage.mkdir()
        for name, directories, extra in _PRODUCTS[mode]:
            units = [str(unit) for d in directories for unit in (native_root / d).glob("*.cpp")]
            objects = [f"{scratch}/{name}{i}.o" for i in range(len(units))]
            jobs = [[*command, *extra, "-c", u, "-o", o] for u, o in zip(units, objects)]
            logs += pool.map(_run, jobs)
            logs.append(_run([*command, *extra, *objects, "-o", str(stage / name)]))
        (stage / "compile.log").write_text("".join(logs))
        with suppress(OSError):  # another process built the same
            stage.rename(target)
    return build


class LeakCheck(StrEnum):
    measured = auto()
    not_measured = auto()


@dataclass(frozen=True)
class DriverReport:
    exit_code: int
    output: str
    diagnostics: str
    propagation_allocations: int | None  # None unless counted
    leak_check: LeakCheck


def run_driver(build: NativeBuild, *configuration: float) -> DriverReport:
    """Run a driver build on its own grid, or on one (width factor, slab, batch, threads)."""
    # The leak checker traces the driver, which an attached tracer prevents.
    traced = "TracerPid:\t0\n" not in Path("/proc/self/status").read_text()
    leaks = build.mode is NativeBuildMode.asan_ubsan and not traced
    environment = {**os.environ, "ASAN_OPTIONS": f"detect_leaks={leaks:d}"}
    command = [str(build.directory / "driver"), *map(str, configuration)]
    done = subprocess.run(command, capture_output=True, text=True, env=environment, timeout=120)
    found = re.search(r"propagation_allocations=(\d+)", done.stdout)
    allocations = int(found[1]) if found else None
    leak_check = LeakCheck.measured if leaks else LeakCheck.not_measured
    return DriverReport(done.returncode, done.stdout, done.stderr, allocations, leak_check)


_IGNORED = re.compile(
    r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\\n])*\"|(?<![0-9A-Fa-f])'(?:\\.|[^'\\\n])+'", re.DOTALL
)
_TRIG = r"(?:__builtin_|_mm\d*_)?(?:a?(?:sin|cos|tan)h?|atan2|sincos)(?:pi)?(?:f\d*x?|l|_p[ds])?"
_FORBIDDEN = re.compile(rf"\b{_TRIG}\b|\bstd\s*::\s*list\b|#\s*include\s*<list>")


def audit_engine_sources(native_root: Path = NATIVE_ROOT) -> tuple[str, ...]:
    """``path:line: construct`` for every banned construct."""
    findings = []
    for path in sorted(p for d in AUDITED_SOURCES for p in (native_root / d).iterdir()):
        code = _IGNORED.sub(lambda m: " " + "\n" * m[0].count("\n"), path.read_text())
        for hit in _FORBIDDEN.finditer(code):
            line = code.count("\n", 0, hit.start()) + 1
            findings.append(f"{path.relative_to(native_root)}:{line}: {hit[0]}")
    return tuple(findings)


def undefined_trig_symbols(library: Path) -> tuple[str, ...]:
    """The trigonometric functions a library imports."""
    listing = _run([find_tool("nm", "llvm-nm"), "-D", "--undefined-only", str(library)])
    names = {line.split()[-1].split("@")[0] for line in listing.splitlines()}
    return tuple(sorted(name for name in names if re.fullmatch(_TRIG, name)))
