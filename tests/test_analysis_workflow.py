"""Physical-field, numerical and direct/table/batch workflow regressions."""

from dataclasses import replace

import h5py
import numpy as np
import pandas as pd
import pytest

from red_patterns import sim
from red_patterns.analyze_cli import main
from red_patterns.dct_dispersion import read_run as read_modal_run, validate_pair
from red_patterns.finite_time_stability import analyze_adaptive, prepare_pair
from red_patterns.measurements import (
    compare_fields,
    conservation,
    cosine_spectrum,
    find_bands,
    fit_modal_growth,
    fourier_spectrum,
    pattern_measurements,
)
from red_patterns.runs import RunData, cli_args_from_run_h5
from red_patterns.tables import (
    compare_runs,
    read_condor_sweep,
    read_local_runs,
    ridge_growth,
    summarize_patterns,
)


def save_result(root, run_id, simulation, psi):
    """Independent v2 file with exact ψ(t,z) for CPU-only tests."""
    spec = simulation.specification(run_id)
    path = root / "results" / run_id / "run.h5"
    path.parent.mkdir(parents=True, exist_ok=True)
    n, dz = spec.N, simulation.grid.dz
    t = np.arange(len(psi)) * 0.1
    with h5py.File(path, "w") as f:
        f.attrs.update(
            format_version=2, created=0, git_commit="test", git_describe="test"
        )
        f["run_spec"] = spec.model_dump_json()
        f["time"] = t
        f["coords/z"] = (np.arange(n) + 0.5) * dz
        f["coords/rho"] = np.linspace(1085, 1115, n)
        f.require_group("config/run").attrs.update(
            N=n, NT=len(t) - 1, T=t[-1], DT=0.01, DZ=dz, sysL=n * dz, storeTime=0.1
        )
        typ = "CONV" if isinstance(simulation.model, sim.Convolution) else "TAYL"
        f.require_group("config/model").attrs.update(
            modelType=typ, gradientType="LINEAR_FULL", alpha=2e-5, beta=7.4e23
        )
        variant = f.require_group(f"config/model/variant/{typ.lower()}")
        if typ == "CONV":
            variant.attrs.update(kernelN=3, subDiv=1, M=n)
        else:
            variant.attrs.update(NU=spec.NU, MU=spec.MU)
        fields = f.create_group("fields")
        if "psi" in spec.store_fields:
            fields["psi"] = psi
        if "phi" in spec.store_fields:
            fields["phi"] = np.broadcast_to(psi[:, None], (len(t), n, n)) / (
                n * (30 / (n - 1))
            )
        f["diagnostics/rbc_volume_per_area"] = dz * psi.sum(axis=1)
        f["diagnostics/rbc_mass_per_area"] = 1100 * dz * psi.sum(axis=1)
    return path


@pytest.mark.parametrize("endpoints", [None, (1080.5, 1140.25)])
def test_linear_gradient_config_and_cli_reconstruction(tmp_path, endpoints):
    simulation = sim.Simulation(
        grid=sim.Grid(64), initial={"phi_type": "linear_full_ridge", "psi_avg": 0.02}
    )
    path = save_result(tmp_path, "gradient", simulation, np.full((2, 64), 0.02))
    with h5py.File(path, "r+") as handle:
        attrs = handle["config/model"].attrs
        attrs["gradientType"] = "LINEAR"
        if endpoints is not None:
            attrs.update(gradient_low=endpoints[0], gradient_high=endpoints[1])

    model = RunData.from_h5(path).config.model
    assert (model.gradient_low, model.gradient_high) == (endpoints or (1070, 1130))
    args = cli_args_from_run_h5(path)
    assert "--gradient=linear" in args
    flags = [arg for arg in args if arg.startswith("--gradient-")]
    assert flags == ([] if endpoints is None else ["--gradient-low=1080.5", "--gradient-high=1140.25"])


def test_simulation_passes_linear_gradient_densities_to_preview_and_launch(tmp_path):
    simulation = sim.Simulation(
        gradient="linear",
        gradient_low=1080.5,
        gradient_high=1140.25,
    )
    inputs = sim.write_inputs(simulation, tmp_path)
    command = {"binary": "red-patterns", "output": tmp_path}
    args = sim.command_for_inputs(inputs, **command)
    assert args == sim.cli_args(simulation, inputs, **command)
    assert {"--gradient-low=1080.5", "--gradient-high=1140.25"} <= set(args)

    with pytest.raises(ValueError, match="upper-wall Percoll density"):
        replace(simulation, gradient_low=1150).specification()
    with pytest.raises(ValueError, match="require the linear gradient"):
        replace(simulation, gradient="linear-full").specification()


@pytest.fixture
def sweep(tmp_path):
    base = sim.Simulation(
        grid=sim.Grid(64), initial={"phi_type": "linear_full_ridge", "psi_avg": 0.02}
    )
    experiments = {
        "ref": base,
        "conv": replace(base, model=sim.Convolution()),
        "pending": replace(base, model=sim.Taylor(-1e-30, -1e-37)),
    }
    for seed in (12, 24):
        experiments[str(seed)] = replace(
            base,
            initial=dict(
                base.initial,
                phi_type="perturbed_linear_full_ridge",
                seed=seed,
                epsilon=1e-6,
                mode_min=1,
                mode_max=16,
            ),
        )
    sim.write_sweep(tmp_path, experiments)
    background = np.full((15, 64), 0.02)
    t = np.arange(15) * 0.1
    signal = np.cos(np.pi * 16 * (np.arange(64) + 0.5) / 64)
    for name, experiment in experiments.items():
        if name != "pending":
            psi = background + (
                2e-4 * np.exp(0.25 * t[:, None]) * signal if name.isdigit() else 0
            )
            save_result(tmp_path, name, experiment, psi)
    return experiments


def test_direct_and_table_measurements(tmp_path, sweep):
    condor = read_condor_sweep(tmp_path)
    local = read_local_runs(dict(zip(condor.run_id, condor.run_path)))
    manual = local[["run_id", "run_path"]]
    run = RunData.from_h5(local.set_index("run_id").loc["12", "run_path"])
    direct = pattern_measurements(run)
    for runs in (condor, local, manual):
        summary = summarize_patterns(runs).set_index("run_id")
        for key, value in direct.items():
            np.testing.assert_equal(summary.loc["12", key], value)
        assert summary.loc["pending", "status"] == "missing result file"
        assert np.isnan(summary.loc["pending", "band_count"])
        assert summary.loc["ref", "band_count"] == 0
        ranked = compare_runs(runs, "conv").set_index("run_id")
        assert ranked.loc["ref", "rmse"] == 0
        assert ranked.loc["ref", "rmse_rank"] == 1
        assert ranked.loc["12", "rmse"] == pytest.approx(
            np.sqrt(np.mean((run.load_psi() - 0.02) ** 2))
        )
        modes = ridge_growth(runs, mode_min=16, mode_max=16)
        assert set(modes.loc[modes.status == "ok", "run_id"]) == {"12", "24"}
        rows = modes[modes.run_id.isin(["12", "24"])]
        np.testing.assert_allclose(rows.growth_s_inv, 0.25, rtol=1e-11)
        np.testing.assert_allclose(rows.fastest_wavelength_cm, 0.875)
        ref_path = local.set_index("run_id").loc["ref", "run_path"]
        exact = analyze_adaptive(
            prepare_pair(read_modal_run(run.path), read_modal_run(ref_path)),
            16,
            16,
            empirical=True,
        )["table"]
        np.testing.assert_array_equal(
            rows.growth_s_inv, np.repeat(exact.growth_s_inv, 2)
        )
    assert run.phi is None
    assert run.phi_frame(-1).shape == (64, 64)
    assert run.phi is None


def test_refresh_ambiguity_and_settings(tmp_path, sweep):
    output = tmp_path / "metrics.parquet"
    args = ["patterns", "--sweep", str(tmp_path), "--output", str(output)]
    main(args)
    before = pd.read_parquet(output)
    assert len(before) == len(sweep)
    save_result(tmp_path, "pending", sweep["pending"], np.zeros((15, 64)))
    main(args)
    after = pd.read_parquet(output).set_index("run_id")
    assert after.index.is_unique and len(after) == len(sweep)
    assert after.loc["pending", "status"] == "ok"
    assert after.loc["pending", "rbc_volume_per_area_drift_kind"] == "absolute"
    sim.write_sweep(tmp_path, sweep | {"other-reference": sweep["ref"]})
    modes = ridge_growth(read_condor_sweep(tmp_path), mode_min=2, mode_max=3)
    assert len(modes) == 4 and modes.growth_s_inv.isna().all()
    assert set(modes.status) == {"ambiguous reference definitions"}


def test_ridge_growth_discovery_keeps_reference_families_separate(tmp_path):
    base = sim.Simulation(
        grid=sim.Grid(64), initial={"phi_type": "linear_full_ridge", "psi_avg": 0.02}
    )
    experiments = {}
    for name in ("linear_full_ridge", "two_cell_linear_full_ridge"):
        initial = dict(base.initial, phi_type=name)
        experiments[name] = replace(base, initial=initial)
        experiments[f"perturbed_{name}"] = replace(
            base,
            initial=dict(initial, phi_type=f"perturbed_{name}", epsilon=1e-6,
                         seed=0, mode_min=2, mode_max=2),
        )
    sim.write_sweep(tmp_path, experiments)
    time = np.arange(15) * 0.1
    z = (np.arange(64) + 0.5) / 64
    signal = 2e-4 * np.exp(0.25 * time[:, None]) * np.cos(2 * np.pi * z)
    paths = {}
    for name, experiment in experiments.items():
        psi = np.full((len(time), len(z)), 0.02)
        if name.startswith("perturbed_"):
            psi += signal
        paths[name] = save_result(tmp_path, name, experiment, psi)

    args = ["ridge-growth", "--mode-min", "2", "--mode-max", "2"]
    output = tmp_path / "growth.parquet"
    local_args = [arg for name, path in paths.items() for arg in ("--run", f"{name}={path}")]
    for source in (["--sweep", str(tmp_path)], local_args):
        main([*args, *source, "--output", str(output)])
        rows = pd.read_parquet(output)
        assert dict(zip(rows.run_id, rows.reference_id)) == {
            "perturbed_linear_full_ridge": "linear_full_ridge",
            "perturbed_two_cell_linear_full_ridge": "two_cell_linear_full_ridge",
        }
        np.testing.assert_allclose(rows.growth_s_inv, 0.25, rtol=1e-11)

    main([
        *args, "--run", f"ridge={paths['linear_full_ridge']}",
        "--run", f"displaced={paths['perturbed_two_cell_linear_full_ridge']}",
        "--output", str(output),
    ])
    assert pd.read_parquet(output).status.tolist() == ["missing reference definition"]

    displaced = experiments["perturbed_two_cell_linear_full_ridge"]
    zero = replace(displaced, initial=dict(displaced.initial, epsilon=0))
    zero_path = save_result(tmp_path, "zero", zero, np.full_like(signal, 0.02))
    main([
        *args, "--run", f"zero={zero_path}",
        "--run", f"displaced={paths['perturbed_two_cell_linear_full_ridge']}",
        "--output", str(output),
    ])
    rows = pd.read_parquet(output)
    assert dict(zip(rows.run_id, rows.reference_id)) == {"displaced": "zero"}
    np.testing.assert_allclose(rows.growth_s_inv, 0.25, rtol=1e-11)


def test_ridge_displacement_sweep_inputs_and_saved_dynamics(tmp_path):
    n, avg = 64, 0.03
    reference = sim.Simulation(
        grid=sim.Grid(n), model=sim.Taylor(ridge_displacement=True),
        initial=dict(phi_type="two_cell_linear_full_ridge", psi_avg=avg),
    )
    perturbed = replace(
        reference,
        initial=dict(
            reference.initial, phi_type="perturbed_two_cell_linear_full_ridge",
            epsilon=1e-5, seed=0, mode_min=35, mode_max=35,
        ),
    )
    sim.write_sweep(tmp_path, {"ref": reference, "seeded": perturbed})
    inputs = sim.write_inputs(perturbed, tmp_path / "input")
    assert "--ridge-displacement" in sim.command_for_inputs(
        inputs, binary="red-patterns", output=tmp_path / "output",
    )
    with h5py.File(inputs.phi) as f:
        phi = f["phi/values"][:]
        rho = f["phi/rho"][:]
    faces = np.arange(1, n)
    rows = n - faces
    left, right = phi[rows, faces - 1], phi[rows, faces]
    dr = rho[1] - rho[0]
    np.testing.assert_allclose(dr * (left + right), avg, rtol=1e-14)
    assert np.count_nonzero(phi) == 2 * (n - 1)
    assert np.min(phi) == 0
    displacement = 0.5 * reference.grid.dz * (right - left) / (right + left)
    expected = 1e-5 * np.random.default_rng(0).normal() * np.sin(np.pi * 35 * faces / n)
    np.testing.assert_allclose(displacement, expected, atol=1e-18)

    psi = dr * phi.sum(axis=0)
    psi[[0, -1]] += avg / 2
    path = save_result(tmp_path, "seeded", perturbed, np.tile(psi, (6, 1)))
    with h5py.File(path, "r+") as handle:
        handle["coords/rho"][:] = rho
        handle["config/model"].attrs.update(
            flux_mode="ridge_displacement", psi_wall_contribution=avg / 2,
        )
        del handle["fields/psi"]
        handle["fields/phi"][:] = phi
    run = RunData.from_h5(path)
    np.testing.assert_array_equal(run.psi_frame(0), psi)
    np.testing.assert_array_equal(run.load_psi(), np.tile(psi, (6, 1)))
    assert {"--ridge-displacement", f"--N={n}"} <= set(cli_args_from_run_h5(path))
    data = read_modal_run(path)
    mismatched = data | {"model": data["model"] | {"flux_mode": "upwind"}}
    with pytest.raises(ValueError, match="different dynamics: flux_mode"):
        validate_pair(data, mismatched)


def test_known_spectra_peaks_and_slopes():
    n, length = 192, 0.07
    z = (np.arange(n) + 0.5) * length / n
    profile = 0.3 + 0.15 * np.cos(2 * np.pi * 9 * z / length)
    bands = find_bands(z, profile, initial_mean=0.3)
    assert bands["prominence"] == pytest.approx(0.03)
    assert bands["band_count"] == 8
    np.testing.assert_allclose(bands["gaps_m"], length / 9, atol=length / n)
    for transform in (cosine_spectrum, fourier_spectrum):
        s = transform(z, profile)
        np.testing.assert_allclose(s.dominant_m, length / 9)
        np.testing.assert_allclose(s.centroid_m, length / 9)
        np.testing.assert_allclose(s.power.sum(), profile.var())
        assert np.isnan(transform(z, np.ones(n)).dominant_m)
        assert np.isnan(transform(z, profile, max_wavelength_m=1e-7).centroid_m)
    t = np.arange(10) * 0.2
    fit = fit_modal_growth(t, -np.exp(-0.35 * t), start_s=0.2, end_s=1.6)
    assert fit["slope_s_inv"] == pytest.approx(-0.35)
    np.testing.assert_allclose(fit["residual"], 0, atol=1e-14)
    for value, expected in [(0, np.nan), (1, 0)]:
        fit = fit_modal_growth(t, np.full_like(t, value), start_s=0, end_s=t[-1])
        np.testing.assert_equal(fit["slope_s_inv"], expected)
    assert np.isnan(find_bands(z, np.zeros(n), initial_mean=0)["mean_spacing_m"])


@pytest.mark.parametrize("n,center,span", [(32, 1110, 20), (128, 1095, 54)])
def test_grid_and_input_specification(tmp_path, n, center, span):
    simulation = sim.Simulation(
        grid=sim.Grid(n, center, span),
        initial={"phi_type": "linear_full_ridge", "psi_avg": 0.04},
        model=sim.Convolution(),
        store_fields=(),
    )
    inputs = sim.write_inputs(simulation, tmp_path)
    args = sim.cli_args(simulation, inputs, binary="red-patterns", output=tmp_path)
    assert "--store=none" in args and "--store=psi" not in args
    with h5py.File(inputs.phi) as f:
        phi, rho, z = (f["phi"][key][:] for key in ("values", "rho", "z"))
        assert f.attrs["format_version"] == 2
        np.testing.assert_allclose(z, (np.arange(n) + 0.5) * 0.07 / n)
        np.testing.assert_allclose((rho[1] - rho[0]) * phi.sum(axis=0), 0.04)
        target = 1115 - 30 * z / 0.07
        np.testing.assert_allclose(
            abs(rho[np.argmax(phi, axis=0)] - target),
            abs(rho[:, None] - target).min(axis=0),
        )


def test_diagnostics_only_and_mismatched_coordinates(tmp_path):
    simulation = sim.Simulation(grid=sim.Grid(32), store_fields=())
    path = save_result(tmp_path, "diag", simulation, np.zeros((8, 32)))
    run = RunData.from_h5(path, load_fields=True)
    assert pattern_measurements(run)["status"] == "diagnostics only"
    metrics = conservation(
        {"rbc_mass_per_area": [0, -0.2], "rbc_volume_per_area": [10, 9]}
    )
    np.testing.assert_array_equal(
        metrics["rbc_mass_per_area"]["scaled_drift"], [0, -0.2]
    )
    assert metrics["rbc_volume_per_area"]["max_abs_drift"] == 0.1
    for axis in ("z", "rho", "time"):
        other = replace(run, **{axis: getattr(run, axis) + 0.01})
        with pytest.raises(ValueError, match=axis):
            compare_fields(run, other)
    for version in (1, 3, None):
        with h5py.File(path, "r+") as f:
            del f.attrs["format_version"]
            if version is not None:
                f.attrs["format_version"] = version
        with pytest.raises(ValueError, match="Regenerate"):
            RunData.from_h5(path)


def test_legacy_input_is_preserved(tmp_path):
    old = tmp_path / "phi.h5"
    with h5py.File(old, "w") as f:
        f["sentinel"] = 3
    with pytest.raises(ValueError, match="Regenerate"):
        sim.write_inputs(sim.Simulation(), tmp_path)
    with h5py.File(old) as f:
        assert f["sentinel"][()] == 3


def test_phi_only_reader_and_explicit_pair(tmp_path):
    base = sim.Simulation(grid=sim.Grid(32), store_fields=("phi",))
    psi = np.full((8, 32), 0.03)
    candidate = psi.copy()
    candidate[-1, 3] += 1e-11
    a = save_result(tmp_path, "a", base, psi)
    b = save_result(tmp_path, "b", base, candidate)
    run = RunData.from_h5(b)
    np.testing.assert_allclose(run.psi_frame(-1), candidate[-1], rtol=1e-13)
    np.testing.assert_allclose(run.load_psi(), candidate, rtol=1e-13)
    assert run.phi is None
    path = tmp_path / "pair.parquet"
    main(
        [
            "compare",
            "--run",
            f"a={a}",
            "--run",
            f"b={b}",
            "--reference",
            "a",
            "--candidate",
            "b",
            "--output",
            str(path),
        ]
    )
    row = pd.read_parquet(path).iloc[0]
    assert row.run_id == "b" and row.reference_id == "a"
    assert row.rmse == pytest.approx(1e-11 / np.sqrt(psi.size), rel=1e-4, abs=0)


def test_repeated_seeds_remain_separate_until_aggregated():
    from red_patterns.plots import sweep_heatmap

    observations = pd.DataFrame(
        {
            "run_id": ["a", "b"],
            "seed": [3, 4],
            "nu": [-1, -1],
            "mu": [-2, -2],
            "rmse": [2, 4],
        }
    )
    settings = dict(x="nu", y="mu", color="rmse")
    chart = sweep_heatmap(observations, **settings).to_dict()
    rows = next(iter(chart["datasets"].values()))
    assert [row["seed"] for row in rows] == [3, 4]
    assert [row["observation"] for row in rows] == [1, 2]
    average = sweep_heatmap(observations, **settings, aggregate="mean").to_dict()
    assert next(iter(average["datasets"].values())) == [
        {"nu": -1, "mu": -2, "rmse": 3, "observations": 2}
    ]


def test_planned_local_metadata_without_output(tmp_path):
    initial = dict(
        phi_type="perturbed_linear_full_ridge",
        psi_avg=0.02,
        epsilon=1e-7,
        mode_min=1,
        mode_max=4,
        seed=23,
    )
    sim.write_inputs(sim.Simulation(initial=initial), tmp_path)
    row = read_local_runs({"pending": tmp_path / "run.h5"}).iloc[0]
    assert row.availability == "missing result file"
    assert row.seed == 23 and row.epsilon == 1e-7
