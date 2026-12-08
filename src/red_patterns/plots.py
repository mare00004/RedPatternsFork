"""Scientific figures operating on supplied measurements and physical coordinates."""

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .runs import get_rbc_cmap


def _time_mesh(ax, time, y, values, **kwargs):
    if len(time) == 1:
        # A lone time sample has no neighboring centers to define its width.
        time = [time[0] - 0.25, time[0] + 0.25]
        values = np.repeat(values, 2, axis=1)
    return ax.pcolormesh(time, y, values, shading="nearest", **kwargs)


def psi_map(ax, time, z, psi, **kwargs):
    image = _time_mesh(ax, time, z, np.asarray(psi).T, **kwargs)
    ax.set(xlabel="Time (s)", ylabel="Height (m)")
    return image


def band_profile(ax, z, profile, bands):
    ax.plot(z, profile)
    ax.scatter(
        bands["positions_m"], bands["heights"], color="tab:red", label="Band centers"
    )
    ax.set(xlabel="Height (m)", ylabel="RBC volume fraction")
    return ax


def phi_map(ax, run, phi):
    im = ax.pcolormesh(run.z, run.rho, phi, shading="nearest")
    ax.set(xlabel="Height (m)", ylabel="Cell density (kg/m³)")
    ax.figure.colorbar(im, ax=ax, label="φ (m³/kg)")


def field_figure(run, psi, frame, bands, phi=None, *, rbc_colors=False):
    fig, axes = plt.subplots(
        1, 2 if phi is None else 3, figsize=(13, 3.7), layout="constrained"
    )
    colors = dict(cmap=get_rbc_cmap(), vmin=0.0, vmax=1.0) if rbc_colors else {}
    im = psi_map(axes[0], run.time, run.z, psi, **colors)
    fig.colorbar(im, label="ψ")
    axes[0].axvline(run.time[frame], color="white", ls="--")
    band_profile(axes[1], run.z, psi[frame], bands)
    axes[1].set_title(f"{bands['band_count']} bands at {run.time[frame]:g} s")
    if phi is not None:
        phi_map(axes[2], run, phi)
    return fig


def snapshot_figure(run, psi, frame, bands):
    has_phi = "phi" in run.fields
    fig, (axes,) = plt.subplots(
        1, 2 if has_phi else 1, squeeze=False, figsize=(12, 3.5), layout="constrained"
    )
    if has_phi:
        phi_map(axes[0], run, run.phi_frame(frame))
        axes[0].set_title(f"φ(ρ, z) at {run.time[frame]:g} s")
    band_profile(axes[-1], run.z, psi[frame], bands)
    axes[-1].set_title(f"{bands['band_count']} bands at {run.time[frame]:g} s")
    axes[-1].legend()
    return fig


def face_field_figures(run, frame, field, label, units):
    values = run.field_frame(field, frame)
    z_face = run.z_face
    limit = np.max(np.abs(values[np.isfinite(values)]), initial=0.0) or 1.0
    field_fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    image = ax.pcolormesh(
        z_face,
        run.rho,
        values,
        shading="nearest",
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit,
    )
    ax.set(
        xlabel="Face height (m)",
        ylabel="Cell density (kg/m³)",
        title=f"{label} at {run.time[frame]:g} s",
    )
    field_fig.colorbar(image, ax=ax, label=units)

    phi_fig, phi_ax = plt.subplots(figsize=(6, 4), layout="constrained")
    phi_map(phi_ax, run, run.phi_frame(frame))
    phi_ax.set_title(f"φ with {label.lower()} arrows at {run.time[frame]:g} s")
    density_indices = np.linspace(0, len(run.rho) - 1, min(12, len(run.rho)), dtype=int)
    face_indices = np.linspace(0, len(z_face) - 1, min(16, len(z_face)), dtype=int)
    arrow_z = z_face[face_indices]
    samples = values[np.ix_(density_indices, face_indices)]
    # Scale the longest possible arrow to the spacing between sampled faces.
    arrow_length = 0.9 * np.min(np.diff(arrow_z))
    horizontal = np.ma.masked_invalid(np.ma.masked_equal(samples, 0))
    horizontal = (horizontal / limit) * arrow_length
    phi_ax.quiver(
        arrow_z,
        run.rho[density_indices],
        horizontal,
        np.zeros_like(samples),
        angles="xy",
        scale_units="xy",
        scale=1,
        pivot="middle",
        color="white",
        edgecolor="black",
        linewidth=0.35,
        width=0.005,
    )
    return field_fig, phi_fig


def gap_figure(bands, histogram=False):
    fig, axes = plt.subplots(
        1, 2 if histogram else 1, squeeze=False, layout="constrained"
    )
    ax = axes[0, 0]
    ax.scatter(bands["gap_midpoints_m"], bands["gaps_m"])
    ax.set(xlabel="Gap midpoint (m)", ylabel="Neighboring band spacing (m)")
    if histogram:
        if len(bands["gaps_m"]):
            axes[0, 1].hist(bands["gaps_m"], bins="auto", density=True)
        axes[0, 1].set(xlabel="Spacing (m)", ylabel="Probability density (1/m)")
    return fig


def mode_power(power, cosine, fourier, frame):
    for name, spectrum in (("DCT-II", cosine), ("FFT", fourier)):
        selected = spectrum.selected
        power.plot(
            spectrum.wavelength_m[selected],
            spectrum.power[frame, selected],
            ".-",
            label=name,
        )
    power.set(xlabel="Wavelength (m)", ylabel="Power per mode")
    power.legend()


def cosine_map(amplitudes, time, cosine):
    amplitudes.set(xlabel="Time (s)", ylabel="Cosine mode")
    return _time_mesh(amplitudes, time, cosine.modes, abs(cosine.coefficients.T))


def wavelength_trace(trace, time, cosine, fourier, spacing):
    trace.plot(time, cosine.dominant_m, label="DCT dominant")
    trace.plot(time, cosine.centroid_m, label="DCT characteristic (centroid)")
    trace.plot(time, fourier.dominant_m, ls=":", label="FFT dominant")
    trace.plot(time, spacing, label="Mean band spacing")
    trace.set(xlabel="Time (s)", ylabel="Length (m)")
    trace.legend()


def spectral_figure(time, cosine, fourier, spacing, frame):
    fig, (power, amplitudes, trace) = plt.subplots(
        1, 3, figsize=(14, 4), layout="constrained"
    )
    mode_power(power, cosine, fourier, frame)
    fig.colorbar(cosine_map(amplitudes, time, cosine), label="|DCT coefficient|")
    wavelength_trace(trace, time, cosine, fourier, spacing)
    amplitudes.axvline(time[frame], color="white", ls="--")
    trace.axvline(time[frame], color="gray", ls="--")
    power.set_title(f"Power at {time[frame]:g} s")
    return fig


def _time_panels(time, rows):
    # Reserve the same margins in both figures so time coordinates line up
    # through the overview, its colorbars, and the separate growth panel.
    height = 2.85 * rows
    fig, axes = plt.subplots(rows, figsize=(12, height), sharex=True, squeeze=False)
    fig.patch.set_in_layout(True)  # Preserve the common width in marimo's tight crop.
    fig.subplots_adjust(
        left=0.1, right=0.86, top=1 - 0.28 / height, bottom=0.46 / height, hspace=0.55
    )
    axes = axes[:, 0]
    if len(time) == 1:
        axes[0].set_xlim(time[0] - 0.5, time[0] + 0.5)
        axes[0].set_xticks(time)
    else:
        axes[0].set_xlim(time[0], time[-1])
    for ax in axes:
        ax.tick_params(axis="x", labelbottom=True)
        ax.set_xlabel("Time (s)")
    return fig, axes


def evolution_figure(run, psi, cosine, fourier, spacing, frame, *, rbc_colors):
    fig, (field, trace, modes) = _time_panels(run.time, 3)
    colors = dict(cmap=get_rbc_cmap(), vmin=0.0, vmax=1.0) if rbc_colors else {}
    field_im = psi_map(field, run.time, run.z, psi, **colors)
    field.set_title("RBC volume fraction ψ(z, t)")
    wavelength_trace(trace, run.time, cosine, fourier, spacing)
    trace.set_title("Dominant and characteristic wavelengths")
    mode_im = cosine_map(modes, run.time, cosine)
    modes.set_title("Cosine mode amplitudes")
    for ax, im, label in ((field, field_im, "ψ"), (modes, mode_im, "|DCT coefficient|")):
        fig.colorbar(im, cax=ax.inset_axes([1.02, 0, 0.018, 1]), label=label)
    for ax, color in ((field, "white"), (trace, "gray"), (modes, "white")):
        ax.axvline(run.time[frame], color=color, ls="--")
    return fig


def growth_rate_figure(time, coefficients, amplitude_floor, fit, mode, frame):
    fig, (ax,) = _time_panels(time, 1)
    log_amplitude = np.full(len(time), np.nan)
    amplitudes = abs(coefficients)
    np.log(amplitudes, out=log_amplitude, where=amplitudes > amplitude_floor)
    rates = np.diff(log_amplitude) / np.diff(time)
    rates[np.signbit(coefficients[1:]) != np.signbit(coefficients[:-1])] = np.nan
    ax.plot((time[1:] + time[:-1]) / 2, rates, ".-", label="Between saved frames")
    if np.isfinite(fit["slope_s_inv"]):
        ax.hlines(
            fit["slope_s_inv"], fit["start_s"], fit["end_s"],
            ls="--", color="tab:orange", label="Fitted growth rate",
        )
    if not np.isfinite(rates).any():
        ax.text(
            0.5, 0.5, "No resolved frame-to-frame rate", ha="center", transform=ax.transAxes
        )
    ax.axvline(time[frame], color="gray", ls="--")
    ax.set(ylabel="Growth rate (s⁻¹)", title=f"DCT growth rate · mode {mode}")
    ax.legend()
    return fig


def growth_figure(fit):
    fig, (trace, residual) = plt.subplots(2, sharex=True, layout="constrained")
    trace.plot(fit["time_s"], fit["log_amplitude"], ".", label="Measured")
    trace.plot(fit["time_s"], fit["fitted"], label="Fit")
    trace.set(
        ylabel="Log amplitude", title=f"{fit['slope_s_inv']:.4g} s⁻¹ · {fit['status']}"
    )
    trace.legend()
    residual.axhline(0, color="gray", lw=1)
    residual.plot(fit["time_s"], fit["residual"], ".-")
    residual.set(xlabel="Time (s)", ylabel="Log residual")
    return fig


def conservation_figure(time, metrics):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    for (name, measure), ax in zip(metrics.items(), axes):
        unit = "kg/m²" if "mass" in name else "m³/m²"
        ax[0].plot(time, measure["total"])
        ax[0].set(ylabel=f"{name.replace('_', ' ')} ({unit})", xlabel="Time (s)")
        ax[1].plot(time, measure["scaled_drift"])
        label = (
            f"Absolute drift ({unit})"
            if measure["drift_kind"] == "absolute"
            else "Relative drift"
        )
        ax[1].set(
            ylabel=label,
            xlabel="Time (s)",
            title=f"Maximum |drift| = {measure['max_abs_drift']:.3g}",
        )
    return fig


def comparison_figure(pair, frame=-1):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    a, b, delta = (pair[name] for name in ("reference", "candidate", "difference"))
    limits = {"vmin": min(a.min(), b.min()), "vmax": max(a.max(), b.max())}
    for field, ax, name in zip((a, b), axes[0], ("Reference", "Candidate")):
        im = psi_map(ax, pair["time"], pair["z"], field, **limits)
        fig.colorbar(im, label="ψ")
        ax.axvline(pair["time"][frame], color="white", ls="--")
        ax.set_title(name)
        axes[1, 1].plot(pair["z"], field[frame], label=name)
    bound = np.max(np.abs(delta)) or np.finfo(float).eps
    im = psi_map(
        axes[1, 0],
        pair["time"],
        pair["z"],
        delta,
        cmap="RdBu_r",
        vmin=-bound,
        vmax=bound,
    )
    fig.colorbar(im, label="Δψ")
    axes[1, 0].set_title("Candidate minus reference")
    axes[1, 1].set(
        xlabel="Height (m)", ylabel="ψ", title=f"Profiles at {pair['time'][frame]:g} s"
    )
    axes[1, 1].legend()
    return fig


def sweep_heatmap(table, *, x, y, color, tooltips=None, filters=None, aggregate=None):
    """Return a selectable map. Repeated observations occupy separate panels."""
    data = table.copy()
    for col, values in (filters or {}).items():
        data = data[data[col].isin(values)]
    keys = list(dict.fromkeys([x, y]))
    if tooltips is None:
        tooltips = [
            c for c in ("run_id", "reference_id", "seed", "status", color) if c in data
        ]
    if aggregate is not None:
        if aggregate not in ("mean", "median"):
            raise ValueError("Choose mean or median aggregation")
        data = data.groupby(keys, as_index=False, dropna=False).agg(
            **{color: (color, aggregate), "observations": ("run_id", "size")}
        )
        tooltips = [*keys, color, "observations"]
    data = data[list(dict.fromkeys([*keys, color, *tooltips]))].copy()
    repeats = data.groupby(keys, dropna=False).cumcount() + 1
    selection = alt.selection_point(fields=keys, name="cell", toggle=False)
    coefficient_axes = {"nu", "mu", "NU", "MU"}
    chart = (
        alt.Chart(data)
        .mark_rect(strokeWidth=1)
        .encode(
            x=alt.X(
                x, type="ordinal",
                axis=alt.Axis(format=".2e") if x in coefficient_axes else alt.Undefined,
            ),
            y=alt.Y(
                y, type="ordinal",
                axis=alt.Axis(format=".2e") if y in coefficient_axes else alt.Undefined,
            ),
            color=alt.Color(color, type="quantitative"),
            stroke=alt.condition(
                selection, alt.value("#202020"), alt.value("#ffffff"), empty=False
            ),
            tooltip=[
                alt.Tooltip(
                    col,
                    type="quantitative"
                    if pd.api.types.is_numeric_dtype(data[col])
                    else "nominal",
                )
                for col in tooltips
            ],
        )
        .add_params(selection)
    )
    if len(repeats) and repeats.max() > 1:
        data["observation"] = repeats
        chart = chart.facet(column=alt.Column("observation:O", title="Observation"))
    return chart
