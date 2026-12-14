"""CUDA integration regressions (opt in with RED_PATTERNS_BINARY).

Run after building, on a CUDA host:
    RED_PATTERNS_BINARY=build/red-patterns uv run pytest tests/test_solver.py
Optionally set RED_PATTERNS_SANITIZER to the compute-sanitizer executable.
"""

import os
import json
from dataclasses import replace
from pathlib import Path
import subprocess

import h5py
import numpy as np
import pytest


@pytest.fixture
def cuda_binary():
    executable = os.environ.get("RED_PATTERNS_BINARY")
    if not executable:
        pytest.skip("Set RED_PATTERNS_BINARY to run CUDA integration tests")
    binary = Path(executable).resolve()
    assert binary.is_file(), binary
    return binary


@pytest.fixture
def solver(tmp_path, cuda_binary):
    def run(*, phi=None, rho=None, version=2, kernel=None, kernel_attrs=None, **options):
        directory = tmp_path / f"run-{len(list(tmp_path.iterdir()))}"
        directory.mkdir()
        phi_path = directory / "phi.h5"
        with h5py.File(phi_path, "w") as handle:
            n = options.get("N", 32)
            if rho is None:
                rho = np.linspace(1085, 1115, n)
            if version is not None:
                handle.attrs["format_version"] = version
            handle["phi/rho"] = rho
            handle["phi/z"] = (np.arange(n) + 0.5) * (0.07 / n)
            if phi is None:
                phi = np.full((n, n), 0.02 / (n * (rho[1] - rho[0])))
            handle["phi/values"] = phi
        args = {
            "use-taylor": True,
            "N": 32,
            "NU": 0,
            "MU": 0,
            "gradient": "zero",
            "T": 0.02,
            "DT": 0.01,
            "storeTime": 0.01,
            "out-dir": directory,
            "phi-file": phi_path,
        }
        if kernel is not None:
            kernel_path = directory / "kernel.h5"
            with h5py.File(kernel_path, "w") as handle:
                group = handle.create_group("kernel")
                group.create_dataset("values", data=kernel)
                group.attrs.update(
                    {"DZ": 0.07 / 32, "subDiv": 256, "spacing": 0.07 / 32 / 256}
                    if kernel_attrs is None else kernel_attrs
                )
            args.update({"use-taylor": None, "NU": None, "MU": None,
                         "use-convolution": True, "kernel-file": kernel_path})
        args.update(options)
        command = [str(cuda_binary)]
        for key, value in args.items():
            for item in value if isinstance(value, tuple) else (value,):
                if item is not None:
                    command.append(f"--{key}" if item is True else f"--{key}={item}")
        sanitizer = os.environ.get("RED_PATTERNS_SANITIZER")
        if sanitizer:
            command = [sanitizer, "--error-exitcode=99", "--print-limit=5", *command]
        result = subprocess.run(command, text=True, capture_output=True, timeout=60)
        return result, directory

    return run


@pytest.mark.parametrize("n", [32, 512])
@pytest.mark.parametrize("gradient", ["zero", "linear", "linear-full", "sigmoid"])
def test_percoll_is_evaluated_stored_and_used_at_faces(solver, n, gradient):
    # N=512 needs a second gradient block to initialize the final face.
    result, out = solver(
        phi=np.full((n, n), 0.02 / n), N=n, gradient=gradient,
        DT=0.0001, store=("percoll", "face-velocity", "face-flux"),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    with h5py.File(out / "run.h5") as handle:
        dataset = handle["fields/percoll"]
        p = dataset[:]
        z = handle["coords/z_face"][:]
        time = handle["time"][:]
        assert p.shape == (time.size, n + 1)
        assert dataset.attrs["coordinates"].decode() == "time z_face"
        assert dataset.attrs["definition"].decode() == "percoll = p_fluid"
        assert handle["coords/z"].shape == (n,)
        np.testing.assert_allclose(z, np.arange(n + 1) * (0.07 / n))
        assert np.isfinite(p).all()
        np.testing.assert_allclose(p + p[:, ::-1], 2200.0, atol=1e-11, rtol=0)

        if gradient == "zero":
            np.testing.assert_array_equal(p, 1100.0)
        elif gradient == "linear-full":
            expected = 1115.0 - 30.0 * z / 0.07
            np.testing.assert_allclose(p, np.broadcast_to(expected, p.shape), atol=1e-12, rtol=0)
        elif gradient == "linear":
            slope = 30.0 / 0.07
            a = (slope * 0.06 / 2 - 30.0 - slope * (0.002 - 0.005)) / (0.002 - 0.005)**2
            def wing(x):
                return a * (x - 0.005)**2 + slope * (x - 0.005) - slope * 0.06 / 2
            q = np.piecewise(z, [z <= 0.002, (z > 0.002) & (z <= 0.005),
                                 (z > 0.005) & (z < 0.065),
                                 (z >= 0.065) & (z < 0.068), z >= 0.068],
                             [-30.0, wing, lambda x: slope * (x - 0.035),
                              lambda x: -wing(0.07 - x), 30.0])
            np.testing.assert_allclose(p, np.broadcast_to(1100.0 - q, p.shape), atol=1e-12, rtol=0)
        else:
            # Compare the nonlinear interior against its analytic value at z_f.
            interior = (z > 0.008) & (z < 0.062)
            chi = (z[interior] - 0.035) / 0.0338
            mu = 1.1012e-3 * time[:, None] + 0.6
            expected = 1100.0 - (3.1773e-4 * time[:, None]**1.5205 * chi
                                 / (1 - abs(chi)**mu)**(1 / mu))
            np.testing.assert_allclose(p[:, interior], expected, atol=1e-12, rtol=0)
            assert not np.array_equal(p[0], p[-1])

        alpha = handle["config/model"].attrs["alpha"]
        rho = handle["coords/rho"][:]
        velocity = handle["fields/face_velocity"][:]
        expected_velocity = -alpha * (rho[None, :, None] - p[:, None, 1:-1])
        np.testing.assert_allclose(velocity[:, :, 1:-1], expected_velocity, atol=1e-17, rtol=1e-12)
        np.testing.assert_array_equal(velocity[:, :, [0, -1]], 0)
        phi = handle["fields/phi"][:]
        expected_flux = expected_velocity * np.where(expected_velocity > 0, phi[:, :, :-1], phi[:, :, 1:])
        flux = handle["fields/face_flux"][:]
        np.testing.assert_allclose(flux[:, :, 1:-1], expected_flux, atol=1e-20, rtol=1e-12)
        np.testing.assert_array_equal(flux[:, :, [0, -1]], 0)


@pytest.mark.parametrize("convolution", [False, True])
@pytest.mark.parametrize("overrides, low, high", [
    ({"gradient-low": 1080, "gradient-high": 1170}, 1080, 1170),
    ({"gradient-low": 1090}, 1090, 1130),
    ({"gradient-high": 1160}, 1070, 1160),
    ({"gradient-low": 1110, "gradient-high": 1110}, 1110, 1110),
])
def test_linear_gradient_uses_configured_densities(solver, convolution, overrides, low, high):
    kwargs = {"kernel": np.zeros(3)} if convolution else {}
    baseline, baseline_out = solver(gradient="linear", store="percoll", **kwargs)
    assert baseline.returncode == 0, baseline.stderr
    result, out = solver(gradient="linear", store="percoll", **kwargs, **overrides)
    assert result.returncode == 0, result.stderr

    with h5py.File(baseline_out / "run.h5") as handle:
        reference = handle["fields/percoll"][:]
    with h5py.File(out / "run.h5") as handle:
        attrs = handle["config/model"].attrs
        assert attrs["gradient_low"] == low
        assert attrs["gradient_high"] == high
        p = handle["fields/percoll"][:]
        np.testing.assert_array_equal(p[:, 0], high)
        np.testing.assert_array_equal(p[:, -1], low)
        midpoint = (low + high) / 2
        np.testing.assert_array_equal(p[:, p.shape[1] // 2], midpoint)
        expected = midpoint + ((high - low) / 60) * (reference - 1100)
        np.testing.assert_allclose(p, expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("overrides, message", [
    ({"gradient-low": "nan"}, "must be finite"),
    ({"gradient-high": "inf"}, "must be finite"),
    ({"gradient-low": 0}, "must be finite"),
    ({"gradient-low": 1140}, "must be finite"),
    ({"gradient": "linear-full", "gradient-low": 1070}, "require --gradient=linear"),
    ({"gradient": "sigmoid", "gradient-high": 1130}, "require --gradient=linear"),
    ({"gradient": "zero", "gradient-high": 1130}, "require --gradient=linear"),
])
def test_linear_gradient_rejects_invalid_cli_options(solver, overrides, message):
    result, out = solver(**({"gradient": "linear"} | overrides))
    assert result.returncode != 0
    assert message in result.stderr
    assert not (out / "run.h5").exists()


def test_convolution_covers_last_coarse_cell(solver):
    result, out = solver(kernel=np.zeros(31))
    assert result.returncode == 0, result.stdout + result.stderr
    with h5py.File(out / "run.h5") as handle:
        assert handle["config/model/variant/conv"].attrs["M"] == 32 * 256
        np.testing.assert_allclose(handle["fields/phi"][:], 0.02 / (32 * (30 / 31)))


def test_cuda_launch_failure_marks_run_failed(solver):
    # This launch exceeds the default dynamic shared-memory allowance.
    result, out = solver(kernel=np.zeros(7001))
    assert result.returncode != 0
    assert "CUDA Runtime Error" in result.stderr
    progress = json.loads((out / "progress.json").read_text())
    assert progress["status"] == "failed"
    assert "CUDA" in progress["error"]


@pytest.mark.parametrize("kernel_n", [31, 1027])
def test_convolution_halo_matches_constant_field(solver, kernel_n):
    result, out = solver(kernel=np.full(kernel_n, 1e-30), store="face-velocity")
    assert result.returncode == 0, result.stdout + result.stderr
    expected_velocity = -7.4e23 * 0.02 * kernel_n * 1e-30 * (0.07 / 32 / 256)
    with h5py.File(out / "run.h5") as handle:
        np.testing.assert_allclose(
            handle["fields/face_velocity"][0, :, 16], expected_velocity, rtol=1e-12
        )


@pytest.mark.parametrize("duration, steps", [(0.01, 1), (0.02, 2), (0.025, 3), (0.07, 7)])
def test_final_snapshot_and_diagnostics_match_final_state(solver, duration, steps):
    phi = np.zeros((32, 32))
    phi[0, 2] = 0.02
    result, out = solver(phi=phi, T=duration, storeTime=0.5, gradient="linear",
                         store=("face-velocity", "face-flux"))
    assert result.returncode == 0, result.stdout + result.stderr
    with h5py.File(out / "run.h5") as handle:
        np.testing.assert_array_equal(handle["time"][:], [0.0, duration])
        assert handle["config/run"].attrs["NT"] == steps
        saved_phi = handle["fields/phi"][:]
        assert not np.array_equal(saved_phi[-1], saved_phi[0])
        np.testing.assert_allclose(handle["fields/psi"][:], saved_phi.sum(axis=1) * (30 / 31))
        # No cells upstream of the spike are populated. Its source-cell mass
        # decays by a known factor per Euler step, including a partial last step.
        velocity = handle["fields/face_velocity"][0]
        dz = handle["config/run"].attrs["DZ"]
        rate = velocity[0, 3] / dz
        full_steps = int(duration / 0.01)
        remainder = duration - full_steps * 0.01
        expected_source = 0.02 * (1 - rate * 0.01)**full_steps * (1 - rate * remainder)
        assert saved_phi[-1, 0, 2] == pytest.approx(expected_source, rel=1e-12)
        expected_flux = velocity[:, 1:-1] * np.where(
            velocity[:, 1:-1] > 0, saved_phi[-1, :, :-1], saved_phi[-1, :, 1:]
        )
        np.testing.assert_allclose(handle["fields/face_flux"][-1, :, 1:-1], expected_flux)


@pytest.mark.parametrize("missing", [{"NU": None}, {"MU": None}, {"NU": None, "MU": None}])
def test_taylor_requires_explicit_coefficients(solver, missing):
    result, out = solver(**missing)
    assert result.returncode != 0
    assert not (out / "run.h5").exists()
    assert "missing option" in result.stderr


@pytest.mark.parametrize("invalid", [{"NU": "nan"}, {"MU": "inf"}])
def test_taylor_rejects_nonfinite_coefficients(solver, invalid):
    result, out = solver(**invalid)
    assert result.returncode != 0
    assert not (out / "run.h5").exists()
    assert "finite" in result.stderr


def test_cfl_violation_fails_before_creating_mass(solver):
    phi = np.zeros((32, 32))
    phi[0, 2] = 0.02
    result, out = solver(phi=phi, gradient="linear", T=20, DT=10, storeTime=10)
    assert result.returncode != 0
    progress = json.loads((out / "progress.json").read_text())
    assert progress["status"] == "failed"
    assert progress["step"] == 0
    assert "CFL" in progress["error"]


def test_stable_transport_conserves_mass_and_remains_positive(solver):
    phi = np.zeros((32, 32))
    phi[0, 2] = 0.02
    result, out = solver(phi=phi, gradient="linear", T=0.1, storeTime=0.01)
    assert result.returncode == 0, result.stdout + result.stderr
    with h5py.File(out / "run.h5") as handle:
        values = handle["fields/phi"][:]
        assert np.isfinite(values).all()
        assert np.min(values) >= 0
        np.testing.assert_allclose(values.sum(axis=(1, 2)), 0.02, rtol=1e-13)


def test_nonfinite_flux_fails(solver):
    phi = np.zeros((32, 32))
    phi[0, 2] = 0.02
    result, out = solver(phi=phi, MU=1e300)
    assert result.returncode != 0
    progress = json.loads((out / "progress.json").read_text())
    assert progress["status"] == "failed"
    assert "Nonfinite" in progress["error"]


@pytest.mark.parametrize("subdiv", [1, 3, 128])
def test_convolution_uses_imported_sampling(solver, subdiv):
    dz = 0.07 / 32
    result, out = solver(
        kernel=np.full(31, 1e-30),
        kernel_attrs={"DZ": dz, "subDiv": subdiv, "spacing": dz / subdiv},
        store="face-velocity",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    with h5py.File(out / "run.h5") as handle:
        attrs = handle["config/model/variant/conv"].attrs
        assert attrs["subDiv"] == subdiv
        assert attrs["M"] == 32 * subdiv
        expected = -7.4e23 * 0.02 * 31 * 1e-30 * dz / subdiv
        np.testing.assert_allclose(handle["fields/face_velocity"][0, :, 16], expected, rtol=1e-12)


@pytest.mark.parametrize("attrs", [
    {},
    {"DZ": 0.07 / 64, "subDiv": 256, "spacing": 0.07 / 64 / 256},
    {"DZ": 0.07 / 32, "subDiv": 128, "spacing": 0.07 / 32 / 256},
    {"DZ": 0.07 / 32, "subDiv": 0, "spacing": 1e-6},
    {"DZ": 0.07 / 32, "subDiv": 1.5, "spacing": 1e-6},
    {"DZ": 0.07 / 32, "subDiv": 1e12, "spacing": 1e-6},
    {"DZ": 0.07 / 32, "subDiv": 256, "spacing": float("nan")},
    {"DZ": [0.07 / 32, 0.07 / 32], "subDiv": 256, "spacing": 1e-6},
])
def test_convolution_rejects_ambiguous_or_incompatible_sampling(solver, attrs):
    result, out = solver(kernel=np.zeros(31), kernel_attrs=attrs)
    assert result.returncode != 0
    assert not (out / "run.h5").exists()
    assert json.loads((out / "progress.json").read_text())["status"] == "failed"


@pytest.mark.parametrize("interval", [0.125, 2.5])
def test_store_interval_retains_fractional_seconds(solver, interval):
    result, out = solver(storeTime=interval)
    assert result.returncode == 0, result.stdout + result.stderr
    with h5py.File(out / "run.h5") as handle:
        assert handle["config/run"].attrs["storeTime"] == interval


def test_progress_eta_is_finite_from_initial_snapshot(solver):
    result, out = solver()
    assert result.returncode == 0, result.stdout + result.stderr
    # The same ETA is logged and serialized for each snapshot, including t=0.
    estimates = [float(line.split(":", 1)[1]) for line in result.stdout.splitlines()
                 if line.startswith("remaining (sec):")]
    assert estimates[0] == 0.0
    assert np.isfinite(estimates).all()
    progress = json.loads((out / "progress.json").read_text())
    assert np.isfinite(progress["remaining_sec"])


@pytest.mark.parametrize("forced", [False, True])
def test_jacobian_replica_matches_cuda_flux_update_and_derivative(solver, forced):
    from red_patterns.jacobian import (
        TaylorFVM, homogeneous_state, ridge_direction, ridge_state,
    )

    model = TaylorFVM(n=32, alpha=2e-5 if forced else 0)
    base = ridge_state(model) if forced else homogeneous_state(model)
    if forced:
        q = ridge_direction(model)
    else:
        # Preserve class masses and positivity while exciting multiple spatial modes.
        q = base * (np.cos(7*np.pi*model.z/model.length)
                    + 0.3*np.cos(13*np.pi*model.z/model.length))
        q /= np.max(abs(q))
    action = model.jacobian_action(base, q)
    saved_rhs = []
    for eps in [0, 1e-5, 1e-7]:
        phi = base + eps*q
        assert phi.min() >= 0
        result, out = solver(phi=phi, NU=model.nu, MU=model.mu,
                             gradient="linear-full" if forced else "zero",
                             T=0.005, DT=0.005, storeTime=0.005,
                             store=("face-velocity", "face-flux"))
        assert result.returncode == 0, result.stdout + result.stderr
        with h5py.File(out / "run.h5") as handle:
            flux = handle["fields/face_flux"][0]
            velocity = handle["fields/face_velocity"][0, :, 1:-1]
            np.testing.assert_allclose(velocity, model.velocity(phi), rtol=2e-10, atol=2e-16)
            np.testing.assert_allclose(flux, model.flux(phi), rtol=2e-10, atol=2e-18)
            np.testing.assert_allclose(handle["fields/phi"][-1], phi+0.005*model.rhs(phi),
                                       rtol=2e-12, atol=2e-18)
            saved_rhs.append(-np.diff(flux, axis=1)/model.h)
    errors = [np.linalg.norm((rhs-saved_rhs[0])/eps-action)/np.linalg.norm(action)
              for rhs, eps in zip(saved_rhs[1:], [1e-5, 1e-7])]
    assert errors[1] < errors[0]/50
    assert errors[1] < 1e-4


@pytest.mark.parametrize("kernel", [None, np.zeros(3)])
@pytest.mark.parametrize("n", [32, 64])
def test_physical_axes_and_conservation_for_every_storage_policy(solver, n, kernel):
    rho = np.linspace(1090, 1118, n)
    expected = None
    for fields in (("phi", "psi"), ("psi",), ()):
        result, out = solver(rho=rho, N=n, gradient="linear-full", kernel=kernel,
                             kernel_attrs={"DZ": 0.07/n, "spacing": 0.07/n, "subDiv": 1},
                             store=("none", *fields))
        assert result.returncode == 0, result.stderr
        with h5py.File(out / "run.h5") as f:
            np.testing.assert_array_equal(f["coords/rho"], rho)
            assert set(f["fields"]) == set(fields)
            assert f.attrs["format_version"] == 2
            dz, dr = 0.07/n, rho[1]-rho[0]
            if "phi" in fields:
                phi = f["fields/phi"][:]
                psi = dr * phi.sum(axis=1)
                np.testing.assert_allclose(f["fields/psi"], psi, rtol=2e-14)
                expected = (dz * psi.sum(axis=1), dz*dr*np.einsum("j,tji->t", rho, phi))
            for name, total in zip(("rbc_volume_per_area", "rbc_mass_per_area"), expected):
                values = f["diagnostics/" + name][:]
                assert values.shape == f["time"].shape
                np.testing.assert_allclose(values, total, rtol=3e-14)
                np.testing.assert_allclose(values, values[0], rtol=3e-14)


@pytest.mark.parametrize("version", [None, 1, 3])
def test_initial_version_rejection(solver, version):
    result, _ = solver(version=version)
    assert result.returncode != 0
    assert "Regenerate" in result.stderr


def test_invalid_density_grid(solver):
    rho = np.linspace(1091, 1105, 32)
    rho[5] += 0.1
    result, _ = solver(rho=rho)
    assert result.returncode != 0
    assert "uniformly spaced" in result.stderr


def test_default_grid_ridge_stationarity(solver):
    from red_patterns.jacobian import TaylorFVM, ridge_state

    model = TaylorFVM(n=256, alpha=2e-5)
    phi = ridge_state(model)
    result, out = solver(phi=phi, N=model.n, NU=model.nu, MU=model.mu, gradient="linear-full")
    assert result.returncode == 0, result.stderr
    with h5py.File(out / "run.h5") as f:
        np.testing.assert_array_equal(f["fields/phi"][-1], phi)
        np.testing.assert_allclose(f["fields/psi"][:], 0.02, atol=5e-16)


@pytest.mark.parametrize("n", [128, 256])
def test_ridge_displacement_growth_rates(cuda_binary, tmp_path, n):
    from red_patterns import sim
    from red_patterns.dct_dispersion import analyze_modes, read_run
    from red_patterns.jacobian import TaylorFVM, discrete_rates
    from red_patterns.runs import RunData

    # nu03-mu02 from the checked-in Taylor ridge stability sweep definition.
    avg, alpha, beta, length, dt = 0.03, 2e-5, 7.4e23, 0.07, 0.005
    c = beta * avg / (4 * alpha * (30 / length))
    nu = -np.sqrt(np.linspace(0.5**2 * 1.8e-37 / c, 2.0**2 * 9.0e-37 / c, 15)[3])
    mu = -np.linspace(1.8e-37, 9.0e-37, 15)[2]
    reference = sim.Simulation(
        grid=sim.Grid(n=n), model=sim.Taylor(nu, mu, ridge_displacement=True),
        timing=sim.Timing(0.25, dt, 0.025), store_fields=("phi", "psi"),
        initial=dict(phi_type="two_cell_linear_full_ridge", psi_avg=avg),
    )
    reference_path = reference.run_local(tmp_path / "reference", binary=cuda_binary)
    equilibrium = read_run(reference_path)
    assert equilibrium["model"]["flux_mode"] == "ridge_displacement"
    assert equilibrium["model"]["psi_wall_contribution"] == pytest.approx(avg / 2)
    np.testing.assert_allclose(equilibrium["psi"], avg, rtol=0, atol=5e-16)

    fvm = TaylorFVM(n=n, length=length, nu=nu, mu=mu, alpha=alpha, beta=beta)
    modes = (35, 100)
    rates = np.log1p(dt * (discrete_rates(fvm, avg, modes) - alpha * 30 / length)) / dt
    assert rates[0] > 0 > rates[1]
    for mode, expected in zip(modes, rates):
        measured = []
        for epsilon, fields in ((1e-7, ("phi", "psi")), (5e-8, ("phi",))):
            perturbed = replace(
                reference, store_fields=fields,
                initial=dict(
                    reference.initial, phi_type="perturbed_two_cell_linear_full_ridge",
                    epsilon=epsilon, seed=0, mode_min=mode, mode_max=mode,
                ),
            )
            path = perturbed.run_local(tmp_path / f"mode-{mode}-{epsilon}", binary=cuda_binary)
            run = RunData.from_h5(path)
            totals = run.load_phi().sum(axis=2)
            expected_totals = np.r_[0.0, np.full(n - 1, avg / (30 / n))]
            np.testing.assert_allclose(totals, np.broadcast_to(expected_totals, totals.shape),
                                       rtol=3e-14)
            data = read_run(path)
            np.testing.assert_allclose(run.psi_frame(0), data["psi"][0], atol=5e-16)
            _, _, fits, _, _, _ = analyze_modes(data, equilibrium, len(run.time) - 1, mode, mode)
            assert fits[0].status == "ok"
            measured.append(fits[0].rate)
        np.testing.assert_allclose(measured, expected, rtol=0, atol=2e-8)
        assert measured[0] == pytest.approx(measured[1], abs=2e-8)


def test_ridge_displacement_buoyancy_and_fixed_pair_limit(solver):
    n = 32
    rho = 1085.0 + np.arange(n) * (30 / n)
    phi = np.zeros((n, n))
    faces = np.arange(1, n)
    rows = n - faces
    phi[rows, faces - 1] = 0.1
    phi[rows, faces] = 0.9
    options = {"gradient": "linear-full", "ridge-displacement": True}
    dt = 0.005
    result, out = solver(phi=phi, rho=rho, T=dt, DT=dt, **options)
    assert result.returncode == 0, result.stderr
    with h5py.File(out / "run.h5") as handle:
        final = handle["fields/phi"][-1]
        ratio = (final[rows, faces] - final[rows, faces - 1]) / 0.8
        np.testing.assert_allclose(ratio, 1 - dt * 2e-5 * 30 / 0.07, rtol=1e-14)
        np.testing.assert_allclose(final.sum(axis=1), phi.sum(axis=1), rtol=1e-14)

    result, out = solver(phi=phi, rho=rho, T=300, DT=300, **options)
    assert result.returncode != 0
    progress = json.loads((out / "progress.json").read_text())
    assert progress["step"] == 0
    assert "fixed-pair limit" in progress["error"]


def test_existing_result_survives_new_run(solver, tmp_path):
    path = tmp_path / "run.h5"
    with h5py.File(path, "w") as handle:
        handle["original"] = 42
    result, _ = solver(**{"out-dir": tmp_path})
    assert result.returncode != 0
    with h5py.File(path) as handle:
        assert list(handle) == ["original"]
        assert handle["original"][()] == 42
