"""Bundle the native sources into wheels. The project metadata is in pyproject.toml."""

from __future__ import annotations

import shutil
from pathlib import Path

PACKAGE = "geodesic_vtp"
NATIVE_SUFFIXES = frozenset({".h", ".hpp", ".cpp", ".inc"})


def collect_native_files(repo_root: Path) -> tuple[Path, ...]:
    """Every native source, header and CMakeLists.txt, sorted."""
    files = tuple(sorted(
        path for path in (repo_root / "native").rglob("*")
        if path.is_file() and (path.suffix in NATIVE_SUFFIXES or path.name == "CMakeLists.txt")
    ))
    if not files:
        raise FileNotFoundError(f"no native sources under {repo_root / 'native'}")
    return files


def _destinations(repo_root: Path, dest_root: Path) -> list[tuple[Path, Path]]:
    native = repo_root / "native"
    return [(path, dest_root / path.relative_to(native)) for path in collect_native_files(repo_root)]


def copy_native_tree(repo_root: Path, dest_root: Path) -> list[str]:
    """Copy the native tree into ``dest_root`` and return the paths written."""
    pairs = _destinations(repo_root, dest_root)
    for source, target in pairs:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    return [str(target) for _, target in pairs]


def make_build_py_class(base_cmd: type) -> type:
    """Extend a ``build_py`` command to ship the native tree as ``_native``."""
    repo_root = Path(__file__).resolve().parent

    class BuildPyWithNative(base_cmd):
        def _native_dest(self) -> Path:
            return Path(self.build_lib) / PACKAGE / "_native"

        def run(self) -> None:
            super().run()
            copy_native_tree(repo_root, self._native_dest())

        def get_outputs(self, include_bytecode=1) -> list[str]:
            bundled = [str(target) for _, target in _destinations(repo_root, self._native_dest())]
            return [*super().get_outputs(include_bytecode), *bundled]

    return BuildPyWithNative


if __name__ == "__main__":
    from setuptools import setup
    from setuptools.command.build_py import build_py

    setup(cmdclass={"build_py": make_build_py_class(build_py)})
