# /// script
# requires-python = ">=3.12"
# dependencies = ["marimo>=0.23.6", "matplotlib>=3.10", "numpy>=2.0"]
# ///

import marimo

__generated_with = "0.23.6"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    return mo, np, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Taylor FVM Jacobian

    The state is physical $\varphi_{ji}$ per unit density. Its marginal is $\psi_i=\Delta\rho\sum_j \varphi_{ji}$.
    Clamped ghost cells, zero boundary fluxes; rates are in s⁻¹ before time stepping.
    """)
    return


@app.cell
def _():
    # Edit these parameters and rerun the notebook.
    n = 64
    length = 0.07
    psi0 = 0.02
    nu = -4e-30
    mu = -4e-37
    beta = 7.4e23
    ridge_alpha = 2e-5
    return beta, length, mu, n, nu, psi0, ridge_alpha


@app.cell
def _(length, n, np):
    h = length / n
    rho = np.linspace(1085.0, 1115.0, n)
    z = (np.arange(n) + 0.5) * h
    z_face = np.arange(n + 1) * h
    percoll_face = 1115.0 - 30.0 * z_face / length
    return h, percoll_face, rho, z


@app.cell
def _(h, mu, n, np, nu):
    def interaction(psi):
        """Taylor first/third derivatives at interior faces, as in the CUDA flux."""
        face = np.arange(1, n)
        a = psi[np.clip(face - 2, 0, n - 1)]
        b = psi[face - 1]
        c = psi[face]
        d = psi[np.clip(face + 1, 0, n - 1)]
        first = (a - 27 * b + 27 * c - d) / (24 * h)
        third = (d - 3 * c + 3 * b - a) / h**3
        return nu * first + mu * third

    return (interaction,)


@app.cell
def _(beta, interaction, percoll_face, rho):
    def velocity(u, alpha=0.0):
        psi = (rho[1] - rho[0]) * u.sum(axis=0)
        return (
            -alpha * (rho[:, None] - percoll_face[1:-1])
            - beta * interaction(psi)
        )

    return (velocity,)


@app.cell
def _(h, n, np, velocity):
    def rhs(u, alpha=0.0):
        v = velocity(u, alpha)
        upstream = np.where(v > 0, u[:, :-1], u[:, 1:])
        flux = np.zeros((n, n + 1))
        flux[:, 1:-1] = v * upstream
        return -np.diff(flux, axis=1) / h

    return (rhs,)


@app.cell
def _(beta, h, interaction, mu, n, np, nu, rho, velocity):
    def jacobian_action(base, q, alpha=0.0):
        """Apply DF(base) to q without constructing the full N² × N² matrix."""
        v = velocity(base, alpha)
        if beta != 0 and (nu != 0 or mu != 0):
            if np.any((v == 0) & (base[:, :-1] != base[:, 1:])):
                raise ValueError("No classical Jacobian at a zero-velocity population jump")

        upstream = np.where(v > 0, base[:, :-1], base[:, 1:])
        q_upstream = np.where(v > 0, q[:, :-1], q[:, 1:])
        delta_v = -beta * interaction((rho[1] - rho[0]) * q.sum(axis=0))
        delta_flux = np.zeros((n, n + 1))
        delta_flux[:, 1:-1] = upstream * delta_v + v * q_upstream
        return -np.diff(delta_flux, axis=1) / h

    return (jacobian_action,)


@app.cell
def _(n, np, psi0, rho):
    weights = np.exp(-0.5 * ((rho - 1100.0) / 4.0) ** 2)
    weights /= (rho[1] - rho[0]) * weights.sum()
    homogeneous = np.broadcast_to(psi0 * weights[:, None], (n, n)).copy()

    # Nearest-bin LINEAR_FULL ridge: class j occupies cell N - 1 - j.
    occupied = n - 1 - np.arange(n)
    ridge = np.zeros((n, n))
    ridge[np.arange(n), occupied] = psi0 / (rho[1] - rho[0])
    return homogeneous, occupied, ridge


@app.cell
def _(beta, h, interaction, length, mu, n, np, nu, psi0, z):
    # Assemble the marginal Jacobian directly from its face stencil.
    marginal_matrix = np.zeros((n, n))
    for _i in range(n):
        _direction = np.zeros(n)
        _direction[_i] = 1.0
        _flux = np.zeros(n + 1)
        _flux[1:-1] = -beta * psi0 * interaction(_direction)
        marginal_matrix[:, _i] = -np.diff(_flux) / h

    modes = np.arange(n)
    k = modes * np.pi / length
    k_discrete = 2 / h * np.sin(modes * np.pi / (2 * n))
    continuum = beta * psi0 * (-nu * k**2 + mu * k**4)
    discrete = beta * psi0 * (
        -nu * k_discrete**2 * (1 + h**2 * k_discrete**2 / 24)
        + mu * k_discrete**4
    )
    cosines = np.cos(z[:, None] * k)
    measured = np.sum(cosines * (marginal_matrix @ cosines), axis=0)
    measured /= np.sum(cosines**2, axis=0)
    return continuum, cosines, discrete, marginal_matrix, measured, modes


@app.cell
def _(continuum, discrete, measured, modes, plt):
    _fig, _ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    _ax.plot(modes, continuum, label="Continuum cosine closure")
    _ax.plot(modes, discrete, "--", label="Discrete formula")
    _ax.plot(modes, measured, ".", label="Jacobian on cosines")
    _ax.axhline(0, color="grey", lw=0.7)
    _ax.set(xlabel="Cosine mode", ylabel="Growth rate [s⁻¹]", title="Homogeneous state, α = 0")
    _ax.legend()
    _fig
    return


@app.cell
def _(h, jacobian_action, n, np, occupied, ridge, ridge_alpha):
    # The ridge has empty upstream cells: its Jacobian is pure transport.
    _r = occupied[:, None]
    _i = np.arange(n)[None, :]
    _outflow = np.where(
        _i < _r,
        _r / (n - 1) - (_i + 1) / n,
        np.where(_i > _r, _i / n - _r / (n - 1), 0.0),
    )
    ridge_rates = -ridge_alpha * 30 / h * _outflow

    # Independently assemble one density block from Jacobian actions.
    ridge_class = n // 3
    ridge_block = np.zeros((n, n))
    for _i in range(n):
        _q = np.zeros_like(ridge)
        _q[ridge_class, _i] = 1.0
        ridge_block[:, _i] = jacobian_action(ridge, _q, ridge_alpha)[ridge_class]
    return ridge_block, ridge_class, ridge_rates


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    The ridge has one neutral mass mode per class. Its discrete transport spectrum
    and the continuum displacement branch describe different perturbations.
    """)
    return


@app.cell
def _(continuum, length, modes, plt, ridge_alpha, ridge_rates):
    _fig, _axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    _axes[0].hist(ridge_rates[ridge_rates < 0], bins=40)
    _axes[0].set(xlabel="Eigenvalue [s⁻¹]", ylabel="Count", title="Ridge: fixed class masses")
    _axes[1].plot(modes[1:], continuum[1:] - ridge_alpha * 30 / length)
    _axes[1].axhline(0, color="grey", lw=0.7)
    _axes[1].set(xlabel="Displacement mode", ylabel="Growth rate [s⁻¹]", title="Continuum ridge")
    _fig
    return


@app.cell
def _(homogeneous, jacobian_action, np, occupied, psi0, rhs, ridge, ridge_alpha):
    _rng = np.random.default_rng(42)
    homogeneous_q = _rng.normal(size=homogeneous.shape)
    homogeneous_q -= homogeneous_q.mean(axis=1, keepdims=True)
    homogeneous_q /= np.max(np.abs(homogeneous_q))

    # Add population in empty ridge cells, taking it from the occupied cell.
    ridge_q = _rng.uniform(0.1, 1.0, ridge.shape)
    ridge_q[np.arange(len(occupied)), occupied] = 0
    ridge_q[np.arange(len(occupied)), occupied] = -ridge_q.sum(axis=1)
    ridge_q /= np.max(np.abs(ridge_q))

    amplitudes = psi0 * np.logspace(-1, -12, 23)
    fd_results = []
    for _name, _base, _q, _alpha in [
        ("Homogeneous", homogeneous, homogeneous_q, 0.0),
        ("Ridge", ridge, ridge_q, ridge_alpha),
    ]:
        _action = jacobian_action(_base, _q, _alpha)
        _norm = np.linalg.norm(_action)
        _f0 = rhs(_base, _alpha)
        _forward_errors = []
        _centered_errors = []
        for _eps in amplitudes:
            _fp = rhs(_base + _eps * _q, _alpha)
            _fm = rhs(_base - _eps * _q, _alpha)
            _forward_errors.append(np.linalg.norm((_fp - _f0) / _eps - _action) / _norm)
            _centered_errors.append(np.linalg.norm((_fp - _fm) / (2 * _eps) - _action) / _norm)
        fd_results.append((_name, _forward_errors, _centered_errors))
    return amplitudes, fd_results, homogeneous_q, ridge_q


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    Forward ridge perturbations preserve nonnegativity and class masses.
    Centered differences allow negative populations and can cancel quadratic terms.
    """)
    return


@app.cell
def _(amplitudes, fd_results, np, plt):
    _fig, _axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for _ax, (_name, _forward, _centered) in zip(_axes, fd_results):
        _ax.loglog(amplitudes, _forward, "o-", label="Forward difference")
        _ax.loglog(amplitudes, np.maximum(_centered, 1e-18), "s-", label="Centered difference")
        _ax.set(xlabel="ε in U = U₀ + εq", ylabel="Relative Jacobian error", title=_name)
        _ax.legend()
    _fig
    return


@app.cell
def _(
    cosines,
    discrete,
    homogeneous,
    homogeneous_q,
    jacobian_action,
    marginal_matrix,
    mo,
    np,
    rhs,
    ridge,
    ridge_alpha,
    ridge_block,
    ridge_class,
    ridge_q,
    ridge_rates,
):
    # Small numerical checks belong here, alongside the calculations.
    _scale = np.max(np.abs(discrete))
    np.testing.assert_allclose(
        marginal_matrix @ cosines, cosines * discrete, atol=_scale * 2e-12
    )
    np.testing.assert_allclose(
        np.linalg.eigvalsh(marginal_matrix), np.sort(discrete), atol=_scale * 2e-12
    )
    np.testing.assert_allclose(rhs(ridge, ridge_alpha), 0, atol=1e-14)
    np.testing.assert_allclose(
        np.sort_complex(np.linalg.eigvals(ridge_block)),
        np.sort(ridge_rates[ridge_class]),
        atol=1e-12,
    )
    for _base, _q, _alpha in [
        (homogeneous, homogeneous_q, 0.0), (ridge, ridge_q, ridge_alpha)
    ]:
        np.testing.assert_allclose(
            jacobian_action(_base, _q, _alpha).sum(axis=1), 0, atol=1e-12
        )

    mo.ui.table([
        {"Check": "Homogeneous spectrum and cosine eigenvectors", "Result": "Passed"},
        {"Check": "Ridge equilibrium and transport block spectrum", "Result": "Passed"},
        {"Check": "Conservation of each density class", "Result": "Passed"},
        {"Check": "Largest homogeneous rate [s⁻¹]", "Result": float(discrete.max())},
        {"Check": "Largest ridge rate at fixed masses [s⁻¹]", "Result": float(ridge_rates[ridge_rates < 0].max())},
    ], selection=None)
    return


if __name__ == "__main__":
    app.run()
