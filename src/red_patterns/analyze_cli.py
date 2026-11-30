"""Batch measurements for HTCondor directories or explicit local run paths."""

import argparse
import os
import tempfile
from pathlib import Path

from .measurements import MAX_WAVELENGTH_M
from .tables import (
    compare_runs,
    read_condor_sweep,
    read_local_runs,
    ridge_growth,
    summarize_patterns,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for name in ("patterns", "compare", "ridge-growth"):
        cmd = modes.add_parser(name)
        source = cmd.add_mutually_exclusive_group(required=True)
        source.add_argument("--sweep", type=Path)
        source.add_argument(
            "--run", action="append", metavar="ID=PATH", help="Repeat for local runs"
        )
        cmd.add_argument(
            "--output", type=Path, required=True, help="Parquet result table"
        )
        if name == "patterns":
            cmd.add_argument("--frame", type=int, default=-1)
            cmd.add_argument("--prominence-fraction", type=float, default=0.1)
            cmd.add_argument("--max-wavelength-m", type=float, default=MAX_WAVELENGTH_M)
        elif name == "compare":
            cmd.add_argument("--reference", required=True)
            cmd.add_argument(
                "--candidate",
                action="append",
                help="Compare a named candidate (repeatable)",
            )
        else:
            cmd.add_argument("--mode-min", type=int, default=1)
            cmd.add_argument("--mode-max", type=int, default=16)
            cmd.add_argument("--min-samples", type=int, default=8)
            cmd.add_argument(
                "--log-tolerance",
                type=float,
                help="Default 0.25 empirical, 0.05 strict",
            )
            cmd.add_argument(
                "--policy", choices=["empirical", "strict"], default="empirical"
            )
    args = parser.parse_args(argv)
    if args.sweep:
        runs = read_condor_sweep(args.sweep)
    else:
        paths = {}
        for entry in args.run:
            run_id, sep, path = entry.partition("=")
            if not sep or not run_id or not path or run_id in paths:
                parser.error("--run requires unique ID=PATH entries")
            paths[run_id] = Path(path)
        runs = read_local_runs(paths)
    if args.mode == "patterns":
        table = summarize_patterns(
            runs,
            frame=args.frame,
            prominence_fraction=args.prominence_fraction,
            max_wavelength_m=args.max_wavelength_m,
        )
    elif args.mode == "compare":
        table = compare_runs(runs, args.reference, candidate_ids=args.candidate)
    else:
        table = ridge_growth(
            runs,
            mode_min=args.mode_min,
            mode_max=args.mode_max,
            min_samples=args.min_samples,
            log_tolerance=args.log_tolerance,
            empirical=args.policy == "empirical",
        )
    table.attrs.update(
        analysis=args.mode,
        length_unit="m (cm for columns ending _cm)",
        time_unit="s",
        density_unit="kg/m3",
        concentration_unit="volume fraction",
        volume_per_area_unit="m3/m2",
        mass_per_area_unit="kg/m2",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=args.output.parent, suffix=".parquet", delete=False
    ) as tmp:
        temp = Path(tmp.name)
    try:
        table.to_parquet(temp, index=False)
        os.replace(temp, args.output)
    finally:
        temp.unlink(missing_ok=True)
    print(f"{args.output} ({len(table)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
