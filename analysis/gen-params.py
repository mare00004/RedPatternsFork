import marimo

__generated_with = "0.23.6"
app = marimo.App(width="full")

with app.setup:
    import os
    from dataclasses import replace
    from pathlib import Path
    from textwrap import dedent, indent

    import marimo as mo
    import numpy as np
    import pandas as pd

    from red_patterns import sim
    from red_patterns.sweep_jobs import write_sweep_export


@app.cell(hide_code=True)
def _():
    ridge_grid = dedent("""\
        # N sets the simulation resolution. The continuum boundary is -mu = C * nu².
        N = 256
        avg_psi = 0.03
        alpha, beta = 2.0e-5, 7.4e23
        slope = 30.0 / 0.07
        C = beta * avg_psi / (4.0 * alpha * slope)

        # Choose Nx values of nu² and Ny values of -mu. The x bounds extend
        # the rectangle to both sides of the boundary. Use the negative root for nu.
        Nx, Ny = 15, 15
        y_min, y_max = 1.8e-37, 9.0e-37
        x_min, x_max = 0.5**2 * y_min / C, 2.0**2 * y_max / C
        nu_values = -np.sqrt(np.linspace(x_min, x_max, Nx))
        mu_values = -np.linspace(y_min, y_max, Ny)

        # Both runs start with the same mean volume fraction. On the perturbed ridge,
        # epsilon sets the displacement scale and the seed fixes the mode mixture.
        ridge = dict(phi_type="linear_full_ridge", psi_avg=avg_psi)
        perturbed = dict(ridge, phi_type="perturbed_linear_full_ridge",
                         epsilon=1.0e-5, seed=0, mode_min=1, mode_max=100)
        base = sim.Simulation(
            grid=sim.Grid(n=N),
            timing=sim.Timing(duration=30.0, dt=0.005, save_interval=0.1),
            gradient=sim.Gradient.LINEAR_FULL,
            initial=ridge,
        )

        # Each entry in experiments becomes one run. At each (nu, mu), copy the
        # reference and change its initial field. This gives 15 × 15 × 2 = 450 runs.
        experiments = {}
        for i, nu in enumerate(nu_values):
            for j, mu in enumerate(mu_values):
                pair = f"nu{i:02d}-mu{j:02d}"
                ref = replace(base, model=sim.Taylor(nu, mu))
                experiments[f"{pair}-ridge"] = ref
                experiments[f"{pair}-perturbed"] = replace(ref, initial=perturbed)
        """)
    _small_grid = dedent("""\
        # Set the grid and initial ridge once so every model uses the same inputs.
        base = sim.Simulation(
            grid=sim.Grid(n=64),
            initial=dict(phi_type="linear_full_ridge", psi_avg=0.02),
        )
        # Add values to either tuple to expand the sweep. The nested loops create
        # one named Taylor run for every (nu, mu) combination (2 × 2 here).
        experiments = {}
        for nu in (-2e-30, -4e-30):
            for mu in (-2e-37, -4e-37):
                name = f"taylor_{nu}_{mu}"
                ref = replace(base, model=sim.Taylor(nu, mu))
                experiments[name] = ref
        """)
    _model_match = _small_grid + dedent("""
        # Add one convolution run outside the loops. All four Taylor runs share
        # this reference, giving five runs to compare on the same initial ridge.
        experiments["conv-reference"] = replace(
            base, model=sim.Convolution(sim.NearestNeighborKernel())
        )
        """)
    _seed_loop = dedent("""\
        # For this Taylor reference, add one displaced ridge per seed. Change the
        # seeds for more realizations, epsilon for the displacement scale, or
        # mode_min and mode_max for the mode range. Four pairs of coefficients
        # with one reference and two seeds each give 12 runs.
        for seed in (1, 2):
            displaced = dict(ref.initial, phi_type="perturbed_linear_full_ridge",
                             seed=seed, epsilon=1e-6, mode_min=1, mode_max=16)
            experiments[f"{name}-seed{seed}"] = replace(ref, initial=displaced)
        """)
    _linear_gradient = dedent("""\
        # The low density is at the upper wall (z = 0.07 m).
        # The high density is at the lower wall (z = 0).
        # Each pair is in kg/m³. Add pairs to expand the sweep.
        wall_densities = [(1070.0, 1130.0), (1080.0, 1120.0), (1060.0, 1140.0)]
        base = sim.Simulation(grid=sim.Grid(n=64), gradient=sim.Gradient.LINEAR)
        experiments = {
            f"linear-{low:g}-{high:g}": replace(base, gradient_low=low, gradient_high=high)
            for low, high in wall_densities
        }
        """)
    examples = {
        "Taylor ridge stability": ridge_grid,
        "Model comparison": _model_match,
        "Ridge perturbations": _small_grid + indent(_seed_loop, "        "),
        "Linear gradient densities": _linear_gradient,
    }
    example = mo.ui.dropdown(
        list(examples),
        value="Model comparison" if mo.app_meta().mode == "script" else "Taylor ridge stability",
        label="Load starting example",
    )
    mo.vstack([mo.md("# Generate a parameter sweep"), example])
    return example, examples


@app.cell(hide_code=True)
def _(example, examples):
    initial_code = examples[example.value] + (
        "\n# Click Preview sweep to inspect the runs, then choose a directory"
        " and click Export.\n"
    )
    editable = mo.app_meta().mode == "edit"
    editor = mo.ui.code_editor(
        value=initial_code, language="python", disabled=not editable,
        min_height=350, label="Sweep definition",
    ).form(submit_button_label="Preview sweep")
    mo.vstack([
        mo.md(
            "Edit or paste Python below. Define `experiments` as a dictionary mapping "
            "each run ID to a `sim.Simulation`. The editor provides `sim`, `np`, and `replace`."
            if editable else
            "Open `uv run marimo edit analysis/gen-params.py` to edit or paste a sweep definition."
        ),
        editor,
    ])
    return editable, editor, initial_code


@app.cell(hide_code=True)
def _(editable, editor, initial_code):
    # Only an edit session accepts Python supplied by the browser.
    _code = editor.value if editable else initial_code
    mo.stop(_code is None, mo.md("Select **Preview sweep** to validate the definition."))
    _namespace = {"sim": sim, "np": np, "replace": replace}
    try:
        exec(compile(_code, "<sweep definition>", "exec"), _namespace)
        if "experiments" not in _namespace:
            raise ValueError("Assign the simulations to a dictionary named experiments.")
        specifications = sim.sweep_specifications(_namespace["experiments"])
    except Exception as _error:
        if mo.app_meta().mode == "script":
            raise
        mo.stop(True, mo.callout(f"{type(_error).__name__}: {_error}", kind="danger"))

    _rows = pd.json_normalize([s.model_dump(mode="json") for s in specifications])
    mo.vstack([
        mo.md(f"**{len(specifications)} runs**"),
        mo.ui.table(_rows, selection=None),
    ])
    return (specifications,)


@app.cell(hide_code=True)
def _(example, specifications):
    _default_dir = {
        "Taylor ridge stability": "sweeps/taylor-ridge-15x15",
        "Model comparison": "sweeps/model-match",
        "Ridge perturbations": "sweeps/ridge-perturbations",
        "Linear gradient densities": "sweeps/linear-gradient",
    }[example.value]
    _parent = mo.ui.file_browser(
        initial_path=Path.cwd(), selection_mode="directory", multiple=False,
        restrict_navigation=False, label="Base directory",
    )
    _path = mo.ui.text(
        value=os.getenv("RP_SWEEP_OUTPUT", _default_dir), full_width=True,
        label="Sweep directory (absolute or relative to the base directory)",
    )
    export_form = mo.md("{parent}\n\n{path}").batch(parent=_parent, path=_path).form(
        submit_button_label=f"Export {len(specifications)} runs",
    )
    export_form
    return (export_form,)


@app.cell(hide_code=True)
def _(export_form, specifications):
    if mo.app_meta().mode == "script":
        _output = os.getenv("RP_SWEEP_OUTPUT")
        mo.stop(not _output)
        _directory = Path(_output)
    else:
        mo.stop(export_form.value is None)
        _selected = export_form.value["parent"]
        _base = Path(_selected[0].path) if _selected else Path.cwd()
        _path = export_form.value["path"].strip()
        mo.stop(not (_path or _selected), mo.md("Choose a directory for the sweep."))
        _directory = _base / Path(_path).expanduser()

    _runs, _queue = write_sweep_export(_directory, specifications)
    mo.md(f"Wrote **{len(specifications)} runs** to `{_runs}` and the queue to `{_queue}`.")
    return


if __name__ == "__main__":
    app.run()
