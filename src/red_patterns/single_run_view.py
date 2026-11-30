import marimo

__generated_with = "0.23.6"
app = marimo.App(width="full")

with app.setup:
    import os
    import marimo as mo
    import numpy as np
    from red_patterns.runs import RunData
    from red_patterns import measurements as measure, plots


@app.cell
def _():
    run_path = os.getenv("RP_RUN", "")
    return (run_path,)


@app.cell
def _(run_path):
    mo.stop(not run_path)
    run = RunData.from_h5(run_path)
    return (run,)


@app.cell
def _(run):
    mo.stop(
        not {"psi", "phi"}.intersection(run.fields),
        mo.md("This run has no saved ψ or φ field. Conservation diagnostics are shown below."),
    )
    psi = run.load_psi()
    time_slider = mo.ui.slider(
        steps=run.time.tolist(),
        value=float(run.time[-1]),
        show_value=True,
        disabled=run.n_saved == 1,
        label="Saved time (s)",
        full_width=True,
    )
    rbc_colors = mo.ui.checkbox(value=True, label="Use custom RBC colors for ψ")
    prominence = mo.ui.number(
        start=0, value=0.1, label="Prominence / initial full-tube mean ψ"
    )
    cutoff = mo.ui.number(
        start=1e-8, value=measure.MAX_WAVELENGTH_M, label="Maximum band wavelength (m)"
    )
    histogram = mo.ui.checkbox(label="Show spacing histogram")
    mo.vstack([
        time_slider,
        mo.hstack([rbc_colors, prominence, cutoff, histogram], justify="start"),
    ])
    return cutoff, time_slider, histogram, prominence, psi, rbc_colors


@app.cell
def _(run, time_slider):
    frame = int(np.searchsorted(run.time, time_slider.value))
    return (frame,)


@app.cell
def _(prominence, psi, run):
    _initial_mean = psi[0].mean()
    bands = [
        measure.find_bands(
            run.z,
            profile,
            initial_mean=_initial_mean,
            prominence_fraction=prominence.value,
        )
        for profile in psi
    ]
    return (bands,)


@app.cell
def _(frame, run):
    phi = run.phi_frame(frame) if "phi" in run.fields else None
    return (phi,)


@app.cell
def _(bands, frame, phi, psi, rbc_colors, run):
    plots.field_figure(run, psi, frame, bands[frame], phi, rbc_colors=rbc_colors.value)
    return


@app.cell
def _(bands, frame, histogram):
    mo.vstack(
        [
            plots.gap_figure(bands[frame], histogram.value),
            mo.accordion({"Band measurements": bands[frame]}),
        ]
    )
    return


@app.cell
def _(cutoff, psi, run):
    cosine = measure.cosine_spectrum(run.z, psi, max_wavelength_m=cutoff.value)
    fourier = measure.fourier_spectrum(run.z, psi, max_wavelength_m=cutoff.value)
    return cosine, fourier


@app.cell
def _(bands, cosine, fourier, frame, run):
    plots.spectral_figure(
        run.time, cosine, fourier, [b["mean_spacing_m"] for b in bands], frame
    )
    return


@app.cell
def _(cosine, run):
    mode = mo.ui.slider(1, len(cosine.modes), value=1, label="DCT growth mode")
    interval = mo.ui.range_slider(
        0,
        run.n_saved - 1,
        value=[0, run.n_saved - 1],
        label="Fit interval (saved frames)",
    )
    mo.hstack([mode, interval])
    return interval, mode


@app.cell
def _(cosine, interval, mode, psi, run):
    _start, _end = run.time[interval.value]
    _floor = 100 * np.finfo(float).eps * np.sqrt(len(run.z)) * np.max(abs(psi))
    fit = measure.fit_modal_growth(
        run.time,
        cosine.coefficients[:, mode.value - 1],
        start_s=_start,
        end_s=_end,
        amplitude_floor=_floor,
    )
    plots.growth_figure(fit)
    return


@app.cell
def _(run):
    totals = measure.conservation(run.read_diagnostics())
    plots.conservation_figure(run.time, totals)
    return


if __name__ == "__main__":
    app.run()
