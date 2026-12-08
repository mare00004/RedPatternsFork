import marimo

__generated_with = "0.25.2"
app = marimo.App(width="full")

with app.setup:
    import os
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from red_patterns.runs import RunData
    from red_patterns import measurements as measure, plots


@app.cell
def _():
    run_path = os.getenv("RP_RUN", "")
    return (run_path,)


@app.cell
def _():
    view_settings = {}
    return (view_settings,)


@app.cell
def _(run_path):
    mo.stop(not run_path)
    result = RunData.from_h5(run_path)
    return (result,)


@app.cell
def _(result, view_settings):
    _saved = mo.md(f"Saved `{result.path}`")
    mo.stop(
        not {"psi", "phi"}.intersection(result.fields),
        mo.vstack([_saved, mo.md("This run has no saved ψ or φ field.")]),
    )
    psi = result.load_psi()
    amplitude_floor = (
        100 * np.finfo(float).eps * np.sqrt(len(result.z)) * np.max(abs(psi))
    )
    _frame = view_settings.get("frame", -1)
    if not -result.n_saved <= _frame < result.n_saved:
        _frame = -1
    time_slider = mo.ui.slider(
        steps=result.time.tolist(),
        value=float(result.time[_frame]),
        show_value=True,
        disabled=result.n_saved == 1,
        label="Saved time (s)",
        full_width=True,
    )
    mo.vstack([_saved, time_slider])
    return amplitude_floor, psi, time_slider


@app.cell
def _(result, time_slider):
    frame = int(np.searchsorted(result.time, time_slider.value))
    return (frame,)


@app.cell
def _(frame, result):
    mo.stop("face_flux" not in result.fields)
    _figures = plots.face_field_figures(
        result, frame, "face_flux", "Face flux", "m⁴ kg⁻¹ s⁻¹"
    )
    mo.hstack(_figures, widths="equal", align="start")
    return


@app.cell
def _(frame, result):
    mo.stop("face_velocity" not in result.fields)
    _figures = plots.face_field_figures(
        result, frame, "face_velocity", "Face velocity", "m s⁻¹"
    )
    mo.hstack(_figures, widths="equal", align="start")
    return


@app.cell
def _(result, view_settings):
    prominence = mo.ui.number(
        start=0,
        value=view_settings.get("prominence_fraction", 0.1),
        label="Prominence / initial full-tube mean ψ",
    )
    cutoff = mo.ui.number(
        start=1e-8,
        value=view_settings.get("max_wavelength_m", measure.MAX_WAVELENGTH_M),
        label="Maximum band wavelength (m)",
    )
    rbc_colors = mo.ui.checkbox(value=True, label="Use custom RBC colors for ψ")
    histogram = mo.ui.checkbox(
        value=view_settings.get("histogram", False), label="Show spacing histogram"
    )
    mode = mo.ui.slider(
        1, len(result.z) - 1, value=1, show_value=True, label="DCT growth mode"
    )
    interval = mo.ui.range_slider(
        steps=result.time.tolist(),
        show_value=True,
        disabled=result.n_saved == 1,
        label="Fit interval (s)",
    )
    return cutoff, histogram, interval, mode, prominence, rbc_colors


@app.cell
def _(prominence, psi, result):
    _initial_mean = psi[0].mean()
    bands = [
        measure.find_bands(
            result.z,
            profile,
            initial_mean=_initial_mean,
            prominence_fraction=prominence.value,
        )
        for profile in psi
    ]
    return (bands,)


@app.cell
def _(cutoff, psi, result):
    cosine = measure.cosine_spectrum(result.z, psi, max_wavelength_m=cutoff.value)
    fourier = measure.fourier_spectrum(result.z, psi, max_wavelength_m=cutoff.value)
    return cosine, fourier


@app.cell
def _(bands, cosine, fourier, frame, prominence, psi, result):
    _power, _ax = plt.subplots(layout="constrained")
    plots.mode_power(_ax, cosine, fourier, frame)
    _ax.set_title(f"Power at {result.time[frame]:g} s")
    mo.vstack(
        [
            prominence,
            plots.snapshot_figure(result, psi, frame, bands[frame]),
            mo.accordion({"Power spectrum at the selected time": _power}),
        ]
    )
    return


@app.cell
def _(bands, cosine, cutoff, fourier, frame, psi, rbc_colors, result):
    _overview = plots.evolution_figure(
        result,
        psi,
        cosine,
        fourier,
        [band["mean_spacing_m"] for band in bands],
        frame,
        rbc_colors=rbc_colors.value,
    )
    mo.vstack([mo.hstack([cutoff, rbc_colors], justify="start"), _overview])
    return


@app.cell
def _(amplitude_floor, cosine, frame, interval, mode, result):
    _coefficients = cosine.coefficients[:, mode.value - 1]
    _start, _end = interval.value
    _fit = measure.fit_modal_growth(
        result.time,
        _coefficients,
        start_s=_start,
        end_s=_end,
        amplitude_floor=amplitude_floor,
    )
    _rates = plots.growth_rate_figure(
        result.time, _coefficients, amplitude_floor, _fit, mode.value, frame
    )
    _details = plots.growth_figure(_fit)
    _details.axes[0].set_xlim(_rates.axes[0].get_xlim())
    mo.vstack(
        [
            mo.hstack([mode, interval], justify="start"),
            _rates,
            mo.accordion({"Log-amplitude fit and residuals": _details}),
        ]
    )
    return


@app.cell
def _(bands, frame, histogram, result):
    _gaps = plots.gap_figure(bands[frame], histogram=histogram.value)
    _gaps.set_size_inches(12 if histogram.value else 6, 3.5)
    _gaps.suptitle(f"Nearest-neighbor band spacing at {result.time[frame]:g} s")
    mo.vstack([histogram, _gaps, mo.accordion({"Band measurements": bands[frame]})])
    return


@app.cell
def _(result, view_settings):
    mo.stop(not view_settings.get("show_conservation", True))
    _metrics = measure.conservation(result.read_diagnostics())
    _diagnostics = plots.conservation_figure(result.time, _metrics)
    _diagnostics.suptitle("Conservation diagnostics")
    _diagnostics
    return


if __name__ == "__main__":
    app.run()
