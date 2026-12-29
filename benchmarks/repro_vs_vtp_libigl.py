"""Run the synthetic reproduction benchmark and print its Markdown report."""

import argparse
from pathlib import Path

from geodesic_vtp import (
    RegressionStatus, ReproMode, render_repro_markdown, run_repro_benchmark,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", type=ReproMode, choices=list(ReproMode), default=ReproMode.OFFLINE_SMOKE)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--library-path", type=Path)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    report = run_repro_benchmark(args.mode, args.threads, args.library_path)
    print(render_repro_markdown(report))
    if args.json_out is not None:
        args.json_out.write_text(report.to_json() + "\n", encoding="utf-8")
    return 0 if report.status is RegressionStatus.PASS else 1


if __name__ == "__main__":
    raise SystemExit(main())
