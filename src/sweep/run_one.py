from __future__ import annotations

import argparse
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
from red_patterns.sim import launch, locate_binary, write_run_inputs
from red_patterns.sweep_jobs import find_run_by_id, load_runs_jsonl


def _resolve_binary(binary: str | None) -> Path:
    if binary:
        return Path(binary)
    container_binary = Path("/bin/red-patterns")
    if container_binary.exists():
        return container_binary
    return locate_binary(REPO_ROOT)


def run_selected(
    *,
    runs_jsonl: Path,
    run_id: str,
    binary: str | None = None,
    work_dir: Path = Path("."),
) -> Path:
    runs = load_runs_jsonl(runs_jsonl)
    run = find_run_by_id(runs, run_id)

    inputs = write_run_inputs(run, work_dir)
    try:
        return launch(inputs, binary=_resolve_binary(binary), output=work_dir)
    finally:
        inputs.phi.unlink(missing_ok=True)
        if inputs.kernel is not None:
            inputs.kernel.unlink(missing_ok=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Resolve one run from runs.jsonl, generate inputs, and run it."
    )
    parser.add_argument("--runs-jsonl", required=True, help="Path to runs.jsonl.")
    parser.add_argument("--run-id", required=True, help="run_id to execute.")
    parser.add_argument(
        "--binary",
        help="Simulation binary to execute. Defaults to /bin/red-patterns in containers.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output_h5 = run_selected(
        runs_jsonl=Path(args.runs_jsonl),
        run_id=args.run_id,
        binary=args.binary,
    )
    print(f"Completed {args.run_id}: {output_h5}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
