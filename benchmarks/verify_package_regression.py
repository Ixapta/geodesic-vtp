"""Run the release regression gate and print its JSON report."""

import argparse
from pathlib import Path

from geodesic_vtp import RegressionMode, RegressionStatus, verify_package_regression


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", type=RegressionMode, choices=list(RegressionMode), default=RegressionMode.OFFLINE_TIER1,
    )
    parser.add_argument("--library-path", type=Path)
    parser.add_argument("--min-speedup", type=float, default=1.0)
    parser.add_argument("--max-torus-windows-1t", type=int, default=115_000)
    parser.add_argument("--max-torus-windows-4t", type=int, default=135_000)
    args = parser.parse_args()
    report = verify_package_regression(
        args.mode, args.library_path, args.min_speedup,
        max_torus_windows_1t=args.max_torus_windows_1t,
        max_torus_windows_4t=args.max_torus_windows_4t,
    )
    print(report.to_json())
    return 0 if report.status is RegressionStatus.PASS else 1


if __name__ == "__main__":
    raise SystemExit(main())
