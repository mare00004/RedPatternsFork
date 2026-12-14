"""Define experiments, generate inputs, inspect commands and launch simulations."""

from __future__ import annotations

import json
import math
import re
import shlex
import subprocess
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path

import h5py

from .kernel import KernelConfig, compute_kernel, write_kernel_h5
from .models import ConvRun, RunPayload, TaylorRun, run_payload_adapter
from .phi import TwoCellLinearFullRidgePhi, phi_field_from_params
from .sweep_jobs import write_sweep_export
from .types import Gradient

DEFAULT_POLL_SEC = 0.5
DEFAULT_STALE_SEC = 30.0


def locate_binary(repo_root: Path) -> Path:
    """Return the first existing ``red-patterns`` build, else the preferred path."""
    candidates = (
        repo_root / "build" / "release" / "red-patterns",
        repo_root / "build" / "dev-debug" / "red-patterns",
        repo_root / "build" / "red-patterns",
        repo_root / "build" / "red_patterns",
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def estimate_total_steps(t_final: float, dt: float) -> int:
    if dt <= 0:
        return 1
    return max(1, int(round(t_final / dt)))


def build_cli_args(
    *,
    binary_path: Path,
    mode: str,
    out_dir: Path,
    phi_path: Path,
    kernel_path: Path | None,
    gradient: str,
    N: int | None,
    t_final: float,
    dt: float,
    storeTime: float,
    nu: float,
    mu: float,
    store_fields: tuple[str, ...] = ("phi", "psi", "percoll"),
    ridge_displacement: bool = False,
    gradient_low: float | None = None,
    gradient_high: float | None = None,
) -> list[str]:
    """Assemble the ``red-patterns`` CLI. ``mode`` is ``"Taylor"`` or ``"Convolution"``."""
    args = [
        str(binary_path),
        "--use-taylor" if mode == "Taylor" else "--use-convolution",
        f"--N={N if N else 256}",
        f"--T={t_final}",
        f"--DT={dt}",
        f"--storeTime={storeTime}",
        f"--gradient={gradient}",
        f"--phi-file={phi_path}",
        f"--out-dir={out_dir}",
    ]
    if gradient_low is not None:
        args.append(f"--gradient-low={gradient_low}")
    if gradient_high is not None:
        args.append(f"--gradient-high={gradient_high}")
    args.append("--store=none")
    args.extend(f"--store={field}" for field in store_fields)
    if mode == "Taylor":
        args.extend([f"--NU={nu}", f"--MU={mu}"])
        if ridge_displacement:
            args.append("--ridge-displacement")
    elif kernel_path is not None:
        args.append(f"--kernel-file={kernel_path}")
    return args


def read_progress(path: Path) -> dict[str, object] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _seconds_to_text(seconds: float | int | None) -> str:
    if seconds is None:
        return "unknown"
    seconds_f = float(seconds)
    if not math.isfinite(seconds_f) or seconds_f < 0:
        return "unknown"
    total_seconds = int(round(seconds_f))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def progress_summary(
    *,
    snapshot: dict[str, object] | None,
    t_final: float,
    is_waiting: bool,
    is_stale: bool,
    returncode: int | None,
) -> str:
    """Render a markdown summary of a progress snapshot for display."""
    if snapshot is None:
        status = "starting..."
        if returncode is not None:
            status = (
                "finished before progress file was observed"
                if returncode == 0
                else f"failed (returncode={returncode})"
            )
        return status

    step = int(snapshot.get("step", 0))
    total_steps = int(snapshot.get("total_steps", 0))
    elapsed_sec = float(snapshot.get("elapsed_sec", 0.0))
    remaining_sec = float(snapshot.get("remaining_sec", 0.0))
    sim_time_sec = float(snapshot.get("sim_time_sec", 0.0))
    status = str(snapshot.get("status", "unknown"))
    error = str(snapshot.get("error", "")).strip()

    if is_stale and status == "running":
        status = "waiting for next checkpoint"
    elif is_waiting and status == "running":
        status = "starting..."

    lines = [
        f"`status = {status}`",
        f"`step = {step} / {total_steps}`",
        f"`elapsed = {_seconds_to_text(elapsed_sec)}`",
        f"`remaining = {_seconds_to_text(remaining_sec)}`",
        f"`sim time = {sim_time_sec:.6f} / {t_final:.6f} s`",
    ]
    if returncode is not None:
        lines.append(f"`returncode = {returncode}`")
    if error:
        lines.append(f"`error = {error}`")
    return "\n\n".join(lines)


@dataclass(frozen=True)
class Grid:
    n: int = 256
    rho_center: float = 1100.0
    rho_span: float = 30.0

    @property
    def dz(self):
        return 0.07 / self.n


@dataclass(frozen=True)
class Timing:
    duration: float = 1.0
    dt: float = 0.005
    save_interval: float = 0.1


@dataclass(frozen=True)
class Taylor:
    nu: float = -4e-30
    mu: float = -4e-37
    ridge_displacement: bool = False


@dataclass(frozen=True)
class NearestNeighborKernel:
    U: float = 111.15e-18
    sigma: float = 5.6e-6
    g0: float = 4e7
    nn_d: float = 6.585467201064237e-6
    nn_sigma: float = 0.5e-6
    kernel_n: int = 31
    subdiv: int = 256


@dataclass(frozen=True)
class Convolution:
    # A dictionary also supports the validated HNC, exponential and mean-field kernels.
    kernel: NearestNeighborKernel | dict = field(default_factory=NearestNeighborKernel)


@dataclass(frozen=True)
class Simulation:
    grid: Grid = Grid()
    initial: dict = field(
        default_factory=lambda: {
            "phi_type": "gaussian",
            "psi_avg": 0.02,
            "gaussian_mu": 1100.0,
            "gaussian_sigma": 4.0,
        }
    )
    model: Taylor | Convolution = Taylor()
    gradient: Gradient = Gradient.LINEAR_FULL
    timing: Timing = Timing()
    store_fields: tuple[str, ...] = ("psi", "phi", "percoll")
    gradient_low: float | None = None
    gradient_high: float | None = None

    def specification(self, run_id="local") -> RunPayload:
        if self.grid.n < 32 or self.grid.n % 2:
            raise ValueError("The solver requires an even grid size of at least 32.")
        if not all(math.isfinite(v) and v > 0 for v in asdict(self.timing).values()):
            raise ValueError(
                "Duration, timestep and save interval must be positive and finite."
            )
        if len(set(self.store_fields)) != len(self.store_fields):
            raise ValueError("Stored fields must be unique.")
        params = {"wing_z": 0, "wing_r": 0} | self.initial
        geometry = {
            "N": self.grid.n,
            "dz": self.grid.dz,
            "rho_center": self.grid.rho_center,
            "rho_span": self.grid.rho_span,
        }
        if geometry.keys() & self.initial.keys():
            raise ValueError(
                "Set density and spatial coordinates on the simulation grid."
            )
        data = {
            "run_id": run_id,
            "N": self.grid.n,
            "T": self.timing.duration,
            "DT": self.timing.dt,
            "storeTime": self.timing.save_interval,
            "store_fields": self.store_fields,
            "gradient": self.gradient,
            "gradient_low": self.gradient_low,
            "gradient_high": self.gradient_high,
            "phi": {"params": params | geometry},
        }
        if isinstance(self.model, Taylor):
            data.update(
                variant="taylor", NU=self.model.nu, MU=self.model.mu,
                ridge_displacement=self.model.ridge_displacement,
            )
        elif isinstance(self.model, Convolution):
            kernel = self.model.kernel
            if isinstance(kernel, NearestNeighborKernel):
                kernel = {
                    "kernel_type": "original",
                    "closure": "force",
                    "pair_distribution": "nearest-neighbor",
                } | asdict(kernel)
            data.update(
                variant="convolution", kernel={"params": kernel | {"dz": self.grid.dz}}
            )
        else:
            raise TypeError("Choose a Taylor or Convolution model.")
        spec = run_payload_adapter.validate_python(data)
        if not (isinstance(spec, TaylorRun) and spec.ridge_displacement):
            errors = phi_field_from_params(spec.phi.params).validate()
            if errors:
                raise ValueError("; ".join(errors))
        return spec

    def run_local(self, directory, *, binary=None, run_id="local"):
        return run_local(self, directory, binary=binary, run_id=run_id)


@dataclass(frozen=True)
class Inputs:
    specification: RunPayload
    phi: Path
    kernel: Path | None


def write_run_inputs(spec, directory):
    if spec.N != spec.phi.params.N or not math.isclose(
        spec.phi.params.dz, 0.07 / spec.N, rel_tol=1e-12
    ):
        raise ValueError(
            "Regenerate the run specification with one grid and dz = 0.07/N."
        )
    if isinstance(spec, ConvRun) and not math.isclose(
        spec.kernel.params.dz, spec.phi.params.dz, rel_tol=1e-12
    ):
        raise ValueError(
            "Regenerate the convolution kernel settings with the simulation grid spacing."
        )
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "run.h5").exists():
        raise FileExistsError(
            f"Choose a new run directory: {directory}/run.h5 already exists"
        )
    phi = directory / "phi.h5"
    initial = phi_field_from_params(spec.phi.params)
    ridge_displacement = isinstance(spec, TaylorRun) and spec.ridge_displacement
    if ridge_displacement:
        assert isinstance(initial, TwoCellLinearFullRidgePhi)
        result = initial.compute_ridge_displacement()
    else:
        result = initial.compute()
    initial.write_phi_h5(phi, result)
    with h5py.File(phi, "r+") as handle:
        handle["run_spec"] = spec.model_dump_json()
        if ridge_displacement:
            handle["phi"].attrs["perturbation_method"] = "fixed_pair_split"
    kernel = None
    if isinstance(spec, ConvRun):
        kernel = directory / "kernel.h5"
        config = KernelConfig.from_params(spec.kernel.params.model_dump(), kernel)
        write_kernel_h5(kernel, compute_kernel(config), config)
    (directory / "run_spec.json").write_text(spec.model_dump_json(indent=2) + "\n")
    return Inputs(spec, phi, kernel)


def write_inputs(simulation, directory, *, run_id="local"):
    return write_run_inputs(simulation.specification(run_id), directory)


def command_for_inputs(inputs, *, binary, output):
    run = inputs.specification
    return build_cli_args(
        binary_path=binary,
        mode="Convolution" if isinstance(run, ConvRun) else "Taylor",
        gradient=run.gradient.value,
        gradient_low=run.gradient_low,
        gradient_high=run.gradient_high,
        N=run.N,
        t_final=run.T,
        dt=run.DT,
        storeTime=run.storeTime,
        nu=getattr(run, "NU", 0),
        mu=getattr(run, "MU", 0),
        ridge_displacement=isinstance(run, TaylorRun) and run.ridge_displacement,
        store_fields=run.store_fields,
        phi_path=inputs.phi,
        kernel_path=inputs.kernel,
        out_dir=Path(output).resolve(),
    )


def cli_args(simulation, inputs, *, binary, output):
    if simulation.specification(inputs.specification.run_id) != inputs.specification:
        raise ValueError("Generate inputs for the selected simulation.")
    return command_for_inputs(inputs, binary=binary, output=output)


def launch(inputs, *, binary, output, on_progress=None):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    args = command_for_inputs(inputs, binary=binary, output=output)
    (output / "command.txt").write_text(shlex.join(args) + "\n")
    if on_progress is None:
        subprocess.run(args, check=True)
    else:
        with (output / "solver.log").open("w") as log, subprocess.Popen(
            args, stdout=log, stderr=subprocess.STDOUT
        ) as process:
            try:
                while process.returncode is None:
                    try:
                        process.wait(timeout=0.2)
                    except subprocess.TimeoutExpired:
                        pass
                    snapshot = read_progress(output / "progress.json")
                    if snapshot:
                        on_progress(snapshot)
            finally:
                if process.poll() is None:
                    process.kill()
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, args)
    path = output / "run.h5"
    if not path.is_file():
        raise FileNotFoundError(f"Simulation finished without creating {path}")
    return path


def run_local(simulation, directory, *, binary=None, run_id="local"):
    inputs = write_inputs(simulation, directory, run_id=run_id)
    if binary is None:
        binary = locate_binary(Path.cwd())
    return launch(inputs, binary=binary, output=directory)


def sweep_specifications(experiments: Mapping[str, Simulation]) -> list[RunPayload]:
    """Validate named simulations in queue order for preview or export."""
    if not isinstance(experiments, Mapping):
        raise TypeError("Define experiments as a dictionary of run IDs to simulations.")
    specifications = []
    for run_id, simulation in experiments.items():
        if not isinstance(run_id, str) or not re.fullmatch(
            r"[A-Za-z0-9_-][A-Za-z0-9_.+-]*", run_id
        ):
            raise ValueError(f"Invalid HTCondor run ID {run_id!r}")
        if not isinstance(simulation, Simulation):
            raise TypeError(f"Expected a sim.Simulation for run {run_id!r}.")
        specifications.append(simulation.specification(run_id))
    if not specifications:
        raise ValueError("Define at least one simulation.")
    return specifications


def write_sweep(directory, experiments):
    return write_sweep_export(directory, sweep_specifications(experiments))
