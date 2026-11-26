# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo",
#     "matplotlib",
#     "numpy",
# ]
# ///

import marimo

__generated_with = "0.25.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt

    return mo, np, plt


@app.cell
def _(mo):
    mo.md(r"""
    # Gaussian Process Prior: Sampling from a Multivariate Normal

    A **Gaussian Process (GP)** is a probability distribution over *functions*.
    Before seeing any data, the GP prior is fully characterised by:

    - A **mean function** $m(x)$ — here we use $m(x) = 0$
    - A **kernel (covariance) function** $k(x, x')$ — encoding how similar function
      values at two inputs should be

    Drawing from a GP prior amounts to drawing from a multivariate normal with covariance matrix $K$ based on the kernel $k$:

    $$\mathbf{f} \sim \mathcal{N}\!\bigl(\mathbf{0},\, K\bigr), \qquad K_{ij} = k(x_i, x_j)$$

    ## Three kernels

    As illustration, consider the following three kernels:

    | Kernel | Formula | Character |
    |---|---|---|
    | **Squared Exponential** | $\sigma^2 \exp\!\left(-\dfrac{d^2}{2\ell^2}\right)$ | Smooth, infinitely differentiable |
    | **Matérn 3/2** | $\sigma^2\!\left(1+\dfrac{\sqrt{3}\,d}{\ell}\right)\exp\!\left(-\dfrac{\sqrt{3}\,d}{\ell}\right)$ | Rougher, once-differentiable |
    | **Periodic** | $\sigma^2\exp\!\left(-\dfrac{2\sin^2(\pi d/p)}{\ell^2}\right)$ | Repeating with period $p$ |

    where $d = |x - x'|$. If $x$ measures age, then the correlation between two ages depends on how far apart they are, and on the chosen kernel. If $x$ denotes calendar time, then the same kernels describe how strongly function values at two time points are related as a function of their temporal separation. To model business cycles one can choose a periodic kernel with $p$ set to the expected cycle length, while the length scale $\ell$ controls how similar successive cycles are.

    The hyperparameters control the qualitative behaviour of samples:

    - **Length scale** $\ell$: large $\ell$ → slowly varying (smooth); small $\ell$ → rapidly varying (wiggly)
    - **Output variance** $\sigma^2$: controls the amplitude (vertical scale) of the functions
    - **Period** $p$: only used by the Periodic kernel

    The left panel shows the **covariance matrix** $K$ as a heatmap; the right panel shows
    **samples** drawn from $\mathcal{N}(0, K)$.
    """)
    return


@app.cell
def _(mo):
    kernel_dropdown = mo.ui.dropdown(
        options=["Squared Exponential", "Matérn 3/2", "Periodic"],
        value="Squared Exponential",
        label="Kernel",
    )
    ell_slider = mo.ui.slider(
        0.1, 3.0, value=1.0, step=0.1,
        label=r"Length scale $\ell$"
    )
    sigma_slider = mo.ui.slider(
        0.1, 3.0, value=1.0, step=0.1,
        label=r"Output variance $\sigma^2$"
    )
    period_slider = mo.ui.slider(
        0.5, 5.0, value=2.0, step=0.5,
        label=r"Period $p$ (Periodic kernel only)"
    )
    n_samples_slider = mo.ui.slider(
        2, 10, value=5, step=1,
        label="Number of GP samples"
    )


    return (
        ell_slider,
        kernel_dropdown,
        n_samples_slider,
        period_slider,
        sigma_slider,
    )


@app.cell
def _(
    ell_slider,
    kernel_dropdown,
    mo,
    n_samples_slider,
    period_slider,
    sigma_slider,
):

    _period_row = [period_slider] if kernel_dropdown.value == "Periodic" else []

    mo.vstack([
        kernel_dropdown,
        mo.hstack([ell_slider, sigma_slider], gap=3),
        *_period_row,
        n_samples_slider,
    ])
    return


@app.cell
def _(
    ell_slider,
    kernel_dropdown,
    mo,
    n_samples_slider,
    np,
    period_slider,
    plt,
    sigma_slider,
):
    _ell    = ell_slider.value
    _sig2   = sigma_slider.value
    _p      = period_slider.value
    _nsamp  = n_samples_slider.value
    _kernel = kernel_dropdown.value

    # Input grid for GP samples (smooth curves)
    _N  = 80
    _x  = np.linspace(-5, 5, _N)

    # Smaller grid for covariance matrix heatmap
    _Nhm = 30
    _xhm = np.linspace(-5, 5, _Nhm)

    def _build_K(xa, xb, kernel, ell, sig2, p):
        d = np.abs(xa[:, None] - xb[None, :])
        if kernel == "Squared Exponential":
            return sig2 * np.exp(-d**2 / (2 * ell**2))
        elif kernel == "Matérn 3/2":
            r = np.sqrt(3) * d / ell
            return sig2 * (1 + r) * np.exp(-r)
        else:  # Periodic
            return sig2 * np.exp(-2 * np.sin(np.pi * d / p)**2 / ell**2)

    _K   = _build_K(_x,   _x,   _kernel, _ell, _sig2, _p)
    _Khm = _build_K(_xhm, _xhm, _kernel, _ell, _sig2, _p)

    # Jitter for numerical stability of Cholesky
    _K   += 1e-6 * np.eye(_N)
    _Khm += 1e-6 * np.eye(_Nhm)

    # Draw samples: f = L z,  z ~ N(0, I),  K = L Lᵀ
    _rng  = np.random.default_rng(42)
    _L    = np.linalg.cholesky(_K)
    _samp = (_L @ _rng.standard_normal((_N, _nsamp))).T   # (_nsamp, _N)

    # Figure: covariance matrix heatmap + GP samples
    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Left: K heatmap
    _im = _ax1.imshow(_Khm, cmap="Blues", aspect="auto", vmin=0, vmax=_sig2)
    _fig.colorbar(_im, ax=_ax1, label="k(x, x')")
    _nticks   = 5
    _idx      = np.linspace(0, _Nhm - 1, _nticks, dtype=int)
    _tlabels  = [f"{_xhm[i]:.1f}" for i in _idx]
    _ax1.set_xticks(_idx)
    _ax1.set_xticklabels(_tlabels)
    _ax1.set_yticks(_idx)
    _ax1.set_yticklabels(_tlabels)
    _ax1.set_xlabel("x'")
    _ax1.set_ylabel("x")
    _ax1.set_title("Covariance matrix K\n(" + _kernel + r", $\ell=" + str(_ell) + r"$, $\sigma^2=" + str(_sig2) + "$)")

    # Right: samples
    _std    = np.sqrt(np.diag(_K))
    _colors = plt.cm.tab10(np.linspace(0, 1, _nsamp))
    _ax2.fill_between(_x, -2*_std, 2*_std,
                      alpha=0.12, color="steelblue", label=r"$\pm 2\sigma$ (prior)")
    _ax2.axhline(0, color="k", lw=0.8, ls="--", label="mean = 0")
    for _i, _s in enumerate(_samp):
        _ax2.plot(_x, _s, color=_colors[_i], lw=1.5, alpha=0.85,
                  label="sample " + str(_i + 1) if _i < 5 else None)
    _ylim = max(2.5, 3.5 * float(np.sqrt(_sig2)))
    _ax2.set_ylim(-_ylim, _ylim)
    _ax2.set_xlabel("x")
    _ax2.set_ylabel("f(x)")
    _period_txt = (", $p=" + str(_p) + "$") if _kernel == "Periodic" else ""
    _ax2.set_title(
        "GP prior samples\n"
        + r"$\ell=" + str(_ell) + r"$, $\sigma^2=" + str(_sig2) + "$"
        + _period_txt
    )
    _ax2.legend(fontsize=7, ncol=2, loc="upper right")
    _fig.suptitle(_kernel + " kernel", fontsize=13, fontweight="bold")
    _fig.tight_layout()

    # Kernel description callout
    _descs = {
        "Squared Exponential": (
            "The squared exponential (SE) kernel produces **infinitely smooth** functions. "
            "The covariance matrix decays smoothly away from the diagonal. "
            "Large $\\ell$ → all points are highly correlated → very slowly varying functions. "
            "Small $\\ell$ → correlations drop quickly → rapidly wiggling functions."
        ),
        "Matérn 3/2": (
            "The Matérn 3/2 kernel produces functions that are **once differentiable** — "
            "rougher than SE. The covariance decays faster, so nearby points "
            "remain correlated but distant points decouple more sharply. "
            "This is often a more realistic prior for physical processes."
        ),
        "Periodic": (
            "The periodic kernel produces functions that **repeat exactly** with period $p$. "
            "The covariance matrix shows periodic bands off the diagonal — "
            "points separated by a multiple of $p$ have the same covariance as adjacent points. "
            "Adjust $\\ell$ to control smoothness within each period."
        ),
    }
    mo.vstack([_fig, mo.callout(mo.md(_descs[_kernel]), kind="info")])
    return


if __name__ == "__main__":
    app.run()
