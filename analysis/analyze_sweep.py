import marimo

__generated_with = "0.23.6"
app = marimo.App(width="full")

with app.setup:
    import os
    from pathlib import Path
    import marimo as mo
    import pandas as pd
    from red_patterns.tables import read_condor_sweep, summarize_patterns, compare_runs
    from red_patterns.measurements import MAX_WAVELENGTH_M, compare_fields
    from red_patterns.plots import sweep_heatmap, comparison_figure
    from red_patterns.runs import RunData
    from red_patterns.single_run_view import app as single_run_view


@app.cell
def _():
    _preset = os.getenv("RP_TABLE") or os.getenv("RP_SWEEP")
    _path = Path(_preset).expanduser().resolve() if _preset else None
    _default = _path if _path is not None and _path.exists() else None
    source = mo.ui.file_browser(
        initial_path=_default.parent if _default else Path.cwd(),
        value=_default,
        selection_mode="all",
        filetypes=[".parquet"],
        multiple=False,
        restrict_navigation=False,
        label="Condor directory or result Parquet file",
    )
    refresh = mo.ui.run_button(label="Refresh results")
    mo.vstack([mo.md("# Explore sweep results"), source, refresh])
    return refresh, source


@app.cell
def _(refresh, source):
    refresh.value
    _selection = source.value
    mo.stop(not _selection, mo.md("Choose a sweep directory or a Parquet table."))
    _path = _selection[0].path
    _is_directory = _selection[0].is_directory
    mo.stop(
        _is_directory and not (_path / "runs.jsonl").is_file(),
        mo.md("Choose the sweep directory that contains `runs.jsonl`."),
    )
    saved = None if _is_directory else pd.read_parquet(_path)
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
    mo.accordion({"Sweep measurements": mo.ui.table(table, selection=None)})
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
def _(chart, view, x):
    mo.stop(
        not chart.selections.get("cell", {}).get(x.value),
        mo.md("Click a heatmap cell to inspect its run."),
    )
    selected = chart.apply_selection(view)
    mo.stop(selected.empty, mo.md("This cell has no matching runs."))
    run_id = mo.ui.dropdown(
        selected.run_id.unique().tolist(),
        value=selected.run_id.iloc[0],
        label="Inspect matching run or pair",
    )
    run_id
    return run_id, selected


@app.cell
async def _(run_id, selected):
    _row = selected[selected.run_id == run_id.value].iloc[0]
    _path = _row.get("run_path", _row.get("perturbed_path"))
    mo.stop(
        not isinstance(_path, (str, Path)) or not Path(_path).is_file(),
        mo.md(str(_row["status"])),
    )
    _settings = {
        key: _row[key]
        for key in ("frame", "prominence_fraction", "max_wavelength_m")
        if key in _row and pd.notna(_row[key])
    }
    if "frame" in _settings:
        _settings["frame"] = int(_settings["frame"])
    _settings.update(histogram=True, show_conservation=False)
    _details = await single_run_view.embed(
        defs={"run_path": _path, "view_settings": _settings}
    )
    _outputs = [_details.output]
    _ref = _row.get("reference_path", _row.get("equilibrium_path"))
    if isinstance(_ref, (str, Path)) and Path(_ref).is_file():
        try:
            _run = _details.defs["result"]
            if {"phi", "psi"}.intersection(_run.fields):
                _outputs.append(
                    comparison_figure(compare_fields(RunData.from_h5(_ref), _run))
                )
        except (ValueError, KeyError) as _error:
            _outputs.append(mo.md(str(_error)))
    mo.vstack(_outputs)
    return


if __name__ == "__main__":
    app.run()
