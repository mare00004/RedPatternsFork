"""Full-tube measurements in metres, seconds and volume fraction."""

from dataclasses import dataclass

import numpy as np
from scipy.fft import dct, rfft
from scipy.signal import find_peaks

from .dct_dispersion import fit_log_mode

MAX_WAVELENGTH_M = 0.07 / 6


def find_bands(z, profile, *, initial_mean, prominence_fraction=0.1):
    """Detect maxima on the raw profile. Gaps are ordered from bottom to top."""
    z, profile = np.asarray(z, dtype=float), np.asarray(profile, dtype=float)
    prominence = prominence_fraction * initial_mean
    if (
        z.ndim != 1
        or profile.shape != z.shape
        or np.any(np.diff(z) <= 0)
        or not np.all(np.isfinite(profile))
        or not np.all(np.isfinite(z))
        or not np.isfinite(prominence)
        or prominence < 0
    ):
        raise ValueError(
            "Need a finite profile, increasing z and nonnegative prominence."
        )
    peaks, _ = find_peaks(profile, prominence=prominence)
    positions = z[peaks]
    gaps = np.diff(positions)
    return {
        "band_count": len(peaks),
        "positions_m": positions,
        "heights": profile[peaks],
        "gaps_m": gaps,
        "gap_midpoints_m": (positions[:-1] + positions[1:]) / 2,
        "mean_spacing_m": gaps.mean() if gaps.size else np.nan,
        "spacing_std_m": gaps.std() if gaps.size else np.nan,
        "prominence": prominence,
    }


@dataclass
class Spectrum:
    modes: np.ndarray
    wavelength_m: np.ndarray
    coefficients: np.ndarray
    power: np.ndarray
    selected: np.ndarray
    dominant_m: np.ndarray
    centroid_m: np.ndarray


def _spectrum(z, psi, max_wavelength_m, transform):
    z, field = np.asarray(z, dtype=float), np.asarray(psi, dtype=float)
    n = len(z)
    if (
        n < 2
        or field.shape[-1] != n
        or not np.all(np.isfinite(field))
        or not np.all(np.isfinite(z))
        or z[-1] <= z[0]
        or not np.allclose(np.diff(z), (z[-1] - z[0]) / (n - 1), rtol=1e-9, atol=0)
    ):
        raise ValueError(
            "Spectrum requires finite profiles on a uniform increasing grid."
        )
    if not max_wavelength_m > 0:
        raise ValueError("Maximum wavelength must be positive.")
    length = n * (z[-1] - z[0]) / (n - 1)
    centered = field - field.mean(axis=-1, keepdims=True)
    if transform == "dct":
        coefficients = dct(centered, type=2, norm="ortho", axis=-1)[..., 1:]
        modes = np.arange(1, n)
        wavelength = 2 * length / modes
        power = coefficients**2 / n
    else:
        coefficients = rfft(centered, axis=-1)[..., 1:]
        modes = np.arange(1, coefficients.shape[-1] + 1)
        wavelength = length / modes
        power = 2 * np.abs(coefficients / n) ** 2
        if n % 2 == 0:
            power[..., -1] /= 2
    selected = wavelength <= max_wavelength_m * (1 + 1e-12)
    weights = power[..., selected]
    total = weights.sum(axis=-1)
    dominant = np.full(field.shape[:-1], np.nan)
    centroid = dominant.copy()
    if selected.any():
        wavelengths = wavelength[selected]
        floor = (100 * np.finfo(float).eps * np.max(np.abs(field), axis=-1)) ** 2
        resolved = total > floor
        dominant = np.where(resolved, wavelengths[np.argmax(weights, axis=-1)], np.nan)
        np.divide(
            total, (weights / wavelengths).sum(axis=-1), out=centroid, where=resolved
        )
    return Spectrum(
        modes, wavelength, coefficients, power, selected, dominant, centroid
    )


def cosine_spectrum(z, psi, *, max_wavelength_m=MAX_WAVELENGTH_M):
    """Orthonormal DCT-II. Power per mode sums to spatial variance."""
    return _spectrum(z, psi, max_wavelength_m, "dct")


def fourier_spectrum(z, psi, *, max_wavelength_m=MAX_WAVELENGTH_M):
    """Periodic real FFT with one-sided power and an undoubled Nyquist bin."""
    return _spectrum(z, psi, max_wavelength_m, "fft")


def fit_modal_growth(time, coefficients, *, start_s, end_s, amplitude_floor=0.0):
    time, values = np.asarray(time, dtype=float), np.asarray(coefficients, dtype=float)
    if values.shape != time.shape or time.ndim != 1 or end_s < start_s:
        raise ValueError(
            "Need matching coefficients and times and an ordered interval."
        )
    if (
        not np.isfinite([start_s, end_s, amplitude_floor]).all()
        or amplitude_floor < 0
        or not np.isfinite(values).all()
        or not np.isfinite(time).all()
        or np.any(np.diff(time) <= 0)
    ):
        raise ValueError(
            "Need finite coefficients, increasing saved times and a nonnegative floor."
        )
    window = (time >= start_s) & (time <= end_s)
    t, c = time[window], values[window]
    line = np.full(len(t), np.nan)
    used = np.abs(c) > amplitude_floor
    slope = np.nan
    if len(t) < 5:
        status = "fewer than five saved frames"
    elif used.all() and np.all(c == c[0]):
        slope, status = 0.0, "constant resolved amplitude"
        line[:] = np.log(abs(c[0]))
    else:
        fit = fit_log_mode(c, t, amplitude_floor=amplitude_floor, empirical=True)
        status, slope, used = fit.status, fit.rate, fit.used_samples
        line = np.where(used, fit.log_fitted, np.nan)
    logs = np.full_like(c, np.nan)
    np.log(np.abs(c), out=logs, where=used)
    return {
        "time_s": t,
        "log_amplitude": logs,
        "fitted": line,
        "residual": logs - line,
        "slope_s_inv": slope,
        "status": status,
        "start_s": start_s,
        "end_s": end_s,
    }


def conservation(totals):
    result = {}
    for name, values in totals.items():
        values = np.asarray(values, dtype=float)
        drift = values - values[0]
        relative = values[0] != 0
        scaled = drift / abs(values[0]) if relative else drift
        result[name] = {
            "total": values,
            "drift": drift,
            "scaled_drift": scaled,
            "drift_kind": "relative" if relative else "absolute",
            "max_abs_drift": float(np.max(np.abs(scaled))),
        }
    return result


def compare_fields(reference, candidate):
    """Compare full marginal fields. The difference is candidate minus reference."""
    for coord in ("time", "rho", "z"):
        if not np.array_equal(getattr(reference, coord), getattr(candidate, coord)):
            raise ValueError(f"Mismatched {coord} grid")
    for run in (reference, candidate):
        if not len(run.time) or run.time[0] != 0 or run.time[-1] != run.config.run.T:
            raise ValueError("Incomplete run: expected saved initial and final frames")
    a, b = reference.load_psi(), candidate.load_psi()
    if a.shape != b.shape or a.shape != (len(reference.time), len(reference.z)):
        raise ValueError("Incompatible marginal field dimensions")
    delta = b - a
    norm = np.linalg.norm(a)
    return {
        "reference": a,
        "candidate": b,
        "difference": delta,
        "time": reference.time,
        "z": reference.z,
        "rmse": float(np.sqrt(np.mean(delta**2))),
        "relative_l2": float(np.linalg.norm(delta) / norm) if norm else np.nan,
        "relative_l2_status": "ok" if norm else "zero reference norm",
    }


def pattern_measurements(
    run, *, frame=-1, prominence_fraction=0.1, max_wavelength_m=MAX_WAVELENGTH_M
):
    """Measure one frame and the conservation history for the same run."""
    row = {}
    for name, measurement in conservation(run.read_diagnostics()).items():
        row[name + "_max_abs_drift"] = measurement["max_abs_drift"]
        row[name + "_drift_kind"] = measurement["drift_kind"]
    if not {"phi", "psi"}.intersection(run.fields):
        return row | {"status": "diagnostics only"}
    profile = run.psi_frame(frame)
    bands = find_bands(
        run.z,
        profile,
        initial_mean=run.psi_frame(0).mean(),
        prominence_fraction=prominence_fraction,
    )
    row.update(bands, time_s=run.time[frame])
    for name, transform in (("dct", cosine_spectrum), ("fft", fourier_spectrum)):
        spectrum = transform(run.z, profile, max_wavelength_m=max_wavelength_m)
        row[name + "_dominant_m"] = float(spectrum.dominant_m)
        row[name + "_centroid_m"] = float(spectrum.centroid_m)
    return row | {"status": "ok"}
