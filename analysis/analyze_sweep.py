import marimo

__generated_with = "0.23.6"
app = marimo.App(width="full")

with app.setup:
    import os
    from pathlib import Path
    import marimo as mo
    import pandas as pd
    from red_patterns.tables import read_condor_sweep, summarize_patterns, compare_runs
    from red_patterns.measurements import (
        MAX_WAVELENGTH_M,
        compare_fields,
        find_bands,
        conservation,
    )
    from red_patterns.plots import (
        sweep_heatmap,
        comparison_figure,
        field_figure,
        conservation_figure,
    )
    from red_patterns.runs import RunData


@app.cell
def _():
    source = mo.ui.text(
        value=os.getenv("RP_TABLE", os.getenv("RP_SWEEP", "")),
        label="Condor directory or result Parquet file",
        full_width=True,
    )
    refresh = mo.ui.run_button(label="Refresh results")
    mo.vstack([mo.md("# Explore sweep results"), source, refresh])
    return refresh, source


@app.cell
def _(refresh, source):
    refresh.value
    mo.stop(not source.value, mo.md("Choose a sweep directory or a Parquet table."))
    _path = Path(source.value)
    saved = pd.read_parquet(_path) if _path.is_file() else None
    runs = read_condor_sweep(_path) if saved is None else None
    return runs, saved


@app.cell
def _(runs, saved):
    _refs = (
        []
        if runs is None or runs.empty
        else runs.loc[runs.model == "convolution", "run_id"].tolist()
    )
    analysis = mo.ui.dropdown(
        ["Patterns", "Compare"] if _refs else ["Patterns"],
        value="Patterns",
        label="Measurement",
    )
    reference = mo.ui.dropdown(
        _refs, value=_refs[0] if _refs else None, label="Convolution reference"
    )
    prominence = mo.ui.number(start=0, value=0.1, label="Prominence / initial mean")
    cutoff = mo.ui.number(
        start=1e-8, value=MAX_WAVELENGTH_M, label="Maximum wavelength (m)"
    )
    frame = mo.ui.number(value=-1, step=1, label="Saved frame")
    mo.hstack(
        [analysis, reference, frame, prominence, cutoff]
    ) if saved is None else mo.md("Loaded saved measurements.")
    return analysis, cutoff, frame, prominence, reference


@app.cell
def _(analysis, cutoff, frame, prominence, reference, runs, saved):
    if saved is not None:
        table = saved
    elif analysis.value == "Compare":
        table = compare_runs(runs, reference.value)
    else:
        table = summarize_patterns(
            runs,
            frame=int(frame.value),
            prominence_fraction=prominence.value,
            max_wavelength_m=cutoff.value,
        )
    mo.ui.table(table, selection=None)
    return (table,)


@app.cell
def _(table):
    mo.stop(table.empty, mo.md("No results for this selection."))
    _columns = [
        c
        for c in table
        if c != "run_spec"
        and pd.api.types.is_scalar(next(iter(table[c].dropna()), None))
    ]
    _metrics = list(table.select_dtypes("number"))
    mo.stop(not _metrics, mo.md("No numeric measurements available."))
    x = mo.ui.dropdown(
        _columns,
        value=next((c for c in ("nu", "NU") if c in table), "run_id"),
        label="X",
    )
    y = mo.ui.dropdown(
        _columns,
        value=next((c for c in ("mu", "MU") if c in table), "status"),
        label="Y",
    )
    color = mo.ui.dropdown(
        _metrics,
        value=next(
            (c for c in ("rmse", "band_count", "growth_s_inv") if c in _metrics),
            _metrics[0],
        ),
        label="Color",
    )
    tips = mo.ui.multiselect(
        _columns,
        value=[c for c in ("run_id", "reference_id", "seed", "status") if c in table],
        label="Tooltips",
    )
    group = mo.ui.dropdown(
        ["Individual observations", "mean", "median"],
        value="Individual observations",
        label="Aggregation",
    )
    filter_col = mo.ui.dropdown(_columns, value="status", label="Filter column")
    mo.vstack([mo.hstack([x, y, color, group]), mo.hstack([filter_col, tips])])
    return color, filter_col, group, tips, x, y


@app.cell
def _(filter_col, table):
    values = mo.ui.multiselect(
        table[filter_col.value].dropna().astype(str).unique().tolist(),
        label="Include values (empty selects all)",
    )
    values
    return (values,)


@app.cell
def _(color, filter_col, group, table, tips, values, x, y):
    view = (
        table[table[filter_col.value].astype(str).isin(values.value)]
        if values.value
        else table
    )
    mo.stop(view.empty, mo.md("The filter has no matches."))
    mo.stop(
        group.value != "Individual observations" and color.value in (x.value, y.value),
        mo.md("Choose a color quantity distinct from the grouped axes."),
    )
    chart = mo.ui.altair_chart(
        sweep_heatmap(
            view,
            x=x.value,
            y=y.value,
            color=color.value,
            tooltips=tips.value,
            aggregate=None if group.value == "Individual observations" else group.value,
        ),
        chart_selection=False,
        legend_selection=False,
    )
    chart
    return chart, view


@app.cell
def _(chart, view):
    _selected = chart.apply_selection(view)
    mo.stop(_selected.empty, mo.md("Select a cell to inspect its observations."))
    run_id = mo.ui.dropdown(
        _selected.run_id.unique().tolist(),
        value=_selected.run_id.iloc[0],
        label="Inspect matching run or pair",
    )
    mo.vstack([run_id, mo.ui.table(_selected, selection=None)])
    return (run_id,)


@app.cell
def _(run_id, table):
    _row = table[table.run_id == run_id.value].iloc[0]
    _path = _row.get("run_path", _row.get("perturbed_path"))
    mo.stop(not _path or not Path(_path).is_file(), mo.md(str(_row["status"])))
    _run = RunData.from_h5(_path)
    _ref = _row.get("reference_path", _row.get("equilibrium_path"))
    if (
        isinstance(_ref, str)
        and Path(_ref).is_file()
        and {"phi", "psi"}.intersection(_run.fields)
    ):
        try:
            _plot = comparison_figure(compare_fields(RunData.from_h5(_ref), _run))
        except (ValueError, KeyError) as _error:
            _plot = mo.md(str(_error))
    elif {"phi", "psi"}.intersection(_run.fields):
        _i = int(_row.get("frame", -1))
        _psi = _run.load_psi()
        _bands = find_bands(
            _run.z,
            _psi[_i],
            initial_mean=_psi[0].mean(),
            prominence_fraction=_row.get("prominence_fraction", 0.1),
        )
        _plot = field_figure(
            _run, _psi, _i, _bands, _run.phi_frame(_i) if "phi" in _run.fields else None
        )
    else:
        _plot = conservation_figure(_run.time, conservation(_run.read_diagnostics()))
    _plot
    return


if __name__ == "__main__":
    app.run()
