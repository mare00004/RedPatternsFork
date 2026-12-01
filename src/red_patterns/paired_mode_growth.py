"""Central-difference cosine response and conservative early-prefix fits."""

import numpy as np
from scipy.fft import dct

from .dct_dispersion import fit_log_mode, validate_pair


def paired_response(positive, negative, epsilon):
    """Subtract matching saved frames, preserving float64 before subtraction."""
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and strictly positive.")
    # Reuse operator/grid validation, but discard fixed-equilibrium diagnostics:
    # neither member of this pair is an unperturbed equilibrium reference.
    _, notes = validate_pair(positive, negative)
    incomplete = [note for note in notes if note.startswith(("Missing ", "Saved convolution"))]
    if incomplete:
        raise ValueError("Cannot verify paired dynamics: " + " ".join(incomplete))
    if not np.array_equal(positive["time"], negative["time"]):
        raise ValueError("The ±epsilon runs must have identical saved times; no interpolation is applied.")
    if positive["run"].get("DT") != negative["run"].get("DT"):
        raise ValueError("The ±epsilon runs must use identical solver DT.")
    for run in (positive, negative):
        if run["rho"] is None:
            raise ValueError("Missing rho grid; cannot verify the paired experiment.")
    delta = (np.asarray(positive["psi"], dtype=np.float64)
             - np.asarray(negative["psi"], dtype=np.float64)) / (2 * epsilon)
    coefficients = dct(delta, type=2, norm="ortho", axis=1)
    # Conservative floating-point cancellation scale, not a physical noise model.
    scale = max(np.max(np.abs(positive["psi"])), np.max(np.abs(negative["psi"])))
    floor = 100 * np.finfo(float).eps * np.sqrt(delta.shape[1]) * scale / epsilon
    return delta, coefficients, float(floor)


def _certified_prefix_end(values, time, floor, minimum, tolerance, empirical):
    """Find an initial range whose residual checks provably pass."""
    amplitude = np.abs(values)
    invalid = np.flatnonzero((amplitude <= floor) | (np.sign(values) != np.sign(values[0])))
    stop = int(invalid[0]) if invalid.size else len(values)
    if stop <= minimum or not np.isfinite(floor) or floor < 0:
        return minimum
    t, a = time[:stop], amplitude[:stop]
    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(a)) or np.any(np.diff(t) <= 0):
        return minimum
    # The bound assumes every sample enters the regression and every prefix
    # has resolved variation. Leave marginal cases to fit_log_mode.
    precision = max(floor, 100 * np.finfo(float).eps * a.max())
    if a.min() <= precision or np.ptp(a[:minimum]) <= precision:
        return minimum
    y = np.log(a)
    if np.ptp(y[:minimum]) == 0:
        return minimum
    # Least squares on any prefix has SSE <= that of *any* fixed line on
    # that prefix. Try the full secant and the initial trend so a late bend
    # doesn't force individual checks of the entire linear segment.
    # sqrt(SSE) also bounds the largest absolute residual in strict mode.
    elapsed = t - t[0]

    def squared_error_bound(endpoint):
        line = y[0] + (elapsed / elapsed[endpoint]) * (y[endpoint] - y[0])
        return np.cumsum((y - line) ** 2)[minimum - 1:]

    counts = np.arange(minimum, stop + 1)
    bound = np.sqrt(np.minimum(squared_error_bound(-1), squared_error_bound(minimum - 1)))
    # Fall back to direct checks near a floating-point decision boundary.
    bound += 128 * np.finfo(float).eps * max(1., np.abs(y).max()) * np.sqrt(counts)
    if empirical:
        bound /= np.sqrt(counts - 2)
    uncertain = np.flatnonzero(~(bound < tolerance))
    if uncertain.size:
        return max(minimum, int(counts[uncertain[0]]) - 1)
    return stop


def early_prefix(values, time, *, floor=0., min_samples=8, log_tolerance=0.05,
                 empirical=False):
    """Extend the initial contiguous prefix until its first log-linear failure.

    Every prefix must remain above the floor, retain one sign and have maximum
    absolute log residual <= log_tolerance. No late-window search or saturation
    model is used. A successful prefix is a diagnostic, not proof of linearity.
    Empirical mode uses sqrt(SSE/(n-2)) instead of the maximum: the residual
    standard deviation accounts for the fitted intercept and slope. It preserves
    uncertain slope estimates. Sign changes and the precision floor still stop
    either method.
    """
    values, time = np.asarray(values, dtype=float), np.asarray(time, dtype=float)
    if min_samples < 5 or log_tolerance <= 0 or not np.isfinite(log_tolerance):
        raise ValueError("Need at least five samples and a positive finite log tolerance.")
    if values.ndim != 1 or values.shape != time.shape or len(time) < min_samples:
        return {"fit": None, "count": 0, "reason": f"Need at least {min_samples} matching saved samples."}
    best = None
    count = 0
    reason = "All saved frames pass; no departure from log-linearity was detected."
    start = _certified_prefix_end(values, time, floor, min_samples, log_tolerance, empirical)
    for end in range(start, len(time) + 1):
        v = values[:end]
        if np.any(np.abs(v) <= floor) or np.any(np.sign(v) != np.sign(v[0])):
            reason = "Stopped at a noise-floor sample or a sign change."
            break
        fit = fit_log_mode(v, time[:end], amplitude_floor=floor, empirical=empirical)
        if not np.all(np.isfinite(fit.log_fitted)):
            reason = "Initial prefix is constant or unresolved."
            break
        errors = np.log(np.abs(v)) - fit.log_fitted
        residual = np.sqrt(np.sum(errors**2) / (len(errors) - 2)) if empirical else np.max(np.abs(errors))
        if residual > log_tolerance:
            metric = "log residual standard deviation" if empirical else "max |log residual|"
            reason = f"Next prefix exceeds {metric} = {log_tolerance:g}."
            break
        best, count = fit, end
    return {"fit": best, "count": count, "reason": reason}
