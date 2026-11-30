import marimo

__generated_with = "0.23.6"
app = marimo.App(width="full")

with app.setup:
    import os
    from dataclasses import replace
    import marimo as mo
    import pandas as pd
    from red_patterns import sim


@app.cell
def _():
    family = mo.ui.dropdown(
        ["Model comparison", "Ridge perturbations"],
        value="Model comparison",
        label="Experiment",
    )
    directory = mo.ui.text(
        value=os.getenv("RP_SWEEP_OUTPUT", "sweeps/model-match"),
        label="Sweep directory",
    )
    mo.vstack([mo.md("# Define a sweep"), family, directory])
    return directory, family


@app.cell
def _(family):
    base = sim.Simulation(
        grid=sim.Grid(n=64), initial=dict(phi_type="linear_full_ridge", psi_avg=0.02)
    )
    experiments = {}
    for nu in (-2e-30, -4e-30):
        for mu in (-2e-37, -4e-37):
            reference = replace(base, model=sim.Taylor(nu, mu))
            name = f"taylor_{nu}_{mu}"
            experiments[name] = reference
            if family.value == "Ridge perturbations":
                for seed in (1, 2):
                    displaced = dict(
                        reference.initial,
                        phi_type="perturbed_linear_full_ridge",
                        seed=seed,
                        epsilon=1e-6,
                        mode_min=1,
                        mode_max=16,
                    )
                    experiments[f"{name}-seed{seed}"] = replace(
                        reference, initial=displaced
                    )
    if family.value == "Model comparison":
        experiments["conv-reference"] = replace(
            base, model=sim.Convolution(sim.NearestNeighborKernel())
        )
    return (experiments,)


@app.cell
def _(experiments):
    _rows = []
    for _id, _simulation in experiments.items():
        _spec = _simulation.specification(_id)
        _rows.append(
            dict(
                run_id=_id,
                model=_spec.variant,
                nu=getattr(_spec, "NU", None),
                mu=getattr(_spec, "MU", None),
                **_spec.phi.params.model_dump(),
            )
        )
    write = mo.ui.run_button(label="Write sweep files")
    mo.vstack([mo.ui.table(pd.DataFrame(_rows), selection=None), write])
    return (write,)


@app.cell
def _(directory, experiments, write):
    mo.stop(
        not write.value
        and not (mo.app_meta().mode == "script" and os.getenv("RP_SWEEP_OUTPUT"))
    )
    sim.write_sweep(directory.value, experiments)
    return


if __name__ == "__main__":
    app.run()
