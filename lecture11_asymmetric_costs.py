# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo",
#     "matplotlib",
#     "numpy",
#     "scipy",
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
    from matplotlib.colors import ListedColormap
    from scipy.special import expit as sigmoid

    return ListedColormap, mo, np, plt, sigmoid


@app.cell
def _(mo):
    mo.md(r"""
    # Neural Network Classification with Asymmetric Costs

    A hospital is experimenting with a new treatment. In the past years the treatment was offered to 300 patients. For each patient, the hospital recorded two covariates: a health score $x_1$ and an age-related index $x_2$, as well as whether the operation succeeded ($y=1$) or failed ($y=0$).

    Based on these data, the hospital wants to create a decision rule: depending on a patient's covariates, decide whether to offer the treatment. The rule should account not only for predictive accuracy, but also for the fact that the two possible mistakes have different consequences.

    A small neural network is trained to predict who should receive the operation. The analysis takes into account the costs of two types of error. The cost of treating someone who does not benefit from the treatment, $c_{FP}$, may be different from the cost of withholding the treatment from someone who would benefit, $c_{FN}$.

    ## Two types of error

    | Error | Description | Cost |
    |---|---|---|
    | **False positive (FP)** | Treat someone who would NOT benefit | $c_{FP}$ |
    | **False negative (FN)** | Withhold from someone who WOULD benefit | $c_{FN}$ |

    ## Optimal decision threshold

    Given the network's predicted probability of succesful treatment, $\hat{p}(x_1,x_2)$, the cost-minimising rule is
    to **treat** if $\hat{p}(x_1,x_2) > p^*$ where

    $$p^* = \frac{c_{FP}}{c_{FP} + c_{FN}}$$

    - Raising $c_{FP}$ increases $p^*$ → conservative (smaller green region)
    - Raising $c_{FN}$ lowers $p^*$ → aggressive (larger green region)

    ## Asymmetric training loss

    We can also let the costs enter the **training objective** through a weighted cross-entropy loss:

    $$\mathcal{L} = -\frac{1}{n}\sum_i \bigl[c_{FN}\,y_i \ln p_i + c_{FP}(1-y_i)\ln(1-p_i)\bigr]$$

    Use the sliders to adjust the cost ratio and observe how the decision frontier shifts.
    The network is retrained from scratch for each setting.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Two strategies — alternative, not complementary

    Both strategies account for the cost asymmetry **exactly once**.
    Applying both simultaneously (asymmetric loss *and* asymmetric threshold) double-counts
    the cost ratio and produces a frontier that is too conservative when $c_{FP} > c_{FN}$
    and too aggressive when $c_{FN} > c_{FP}$.

    ### Approach A — symmetric loss, cost-adjusted threshold

    Train the network with standard (symmetric) cross-entropy to estimate $P(y=1\mid x)$
    as accurately as possible. Apply the cost-optimal threshold only at decision time:

    $$p^* = \frac{c_{FP}}{c_{FP} + c_{FN}}$$

    | | |
    |---|---|
    | **Pro** | Estimation and decision are cleanly separated: costs change → shift $p^*$, no retraining |
    | **Pro** | Network outputs calibrated probabilities, useful for other analyses |
    | **Con** | Gradients are largest near $p=0.5$; if the true boundary sits near a very small or large $p^*$, learning there is slow |
    | **Con** | With severe class imbalance the minority class is under-represented in the gradient signal |

    ### Approach B — asymmetric loss, standard threshold

    Train with the weighted cross-entropy loss using the actual costs, then apply a fixed threshold of 0.5:

    $$\mathcal{L} = -\frac{1}{n}\sum_i \bigl[c_{FN}\,y_i \ln p_i + c_{FP}(1-y_i)\ln(1-p_i)\bigr]$$

    | | |
    |---|---|
    | **Pro** | Gradient mass is concentrated near the economically relevant boundary during training |
    | **Pro** | Better with class imbalance or a small model that cannot fit the full probability surface |
    | **Pro** | Extends naturally to multi-class via a full $K\!\times\!K$ cost matrix |
    | **Con** | Cost change requires retraining the entire network |
    | **Con** | Network outputs are not calibrated probabilities |

    In theory (infinite data, perfectly flexible model) both strategies yield identical decision
    boundaries. The figures below compare them in practice on the same 300-patient dataset.
    """)
    return


@app.cell
def _(np, sigmoid):
    # Dataset and symmetric training — no slider dependency, so this cell runs ONCE.
    _rng = np.random.default_rng(42)
    _n   = 300
    _x1  = _rng.standard_normal(_n)
    _x2  = _rng.standard_normal(_n)
    X_data = np.column_stack([_x1, _x2])
    y_data = (_rng.random(_n) < sigmoid(1.5*_x1 - 1.0*_x2 + 0.5*_x1*_x2 - 0.3)).astype(float)

    # Train with symmetric loss (c_FP = c_FN = 1) to estimate P(y=1|x)
    _r  = np.random.default_rng(0)
    _nh = 8
    sym_W1 = _r.normal(0, np.sqrt(2 / 2),   (2, _nh))
    sym_b1 = np.zeros((1, _nh))
    sym_W2 = _r.normal(0, np.sqrt(2 / _nh), (_nh, 1))
    sym_b2 = np.zeros((1, 1))

    _yv = y_data.reshape(-1, 1)
    _lr = 0.05
    _lam = 1e-3

    for _ep in range(2000):
        _Z1 = X_data @ sym_W1 + sym_b1
        _A1 = np.maximum(0, _Z1)
        _A2 = sigmoid(_A1 @ sym_W2 + sym_b2)
        # Symmetric gradient: c_FP = c_FN = 1 reduces to standard cross-entropy
        _dZ2 = -(
            _yv / np.clip(_A2, 1e-12, None)
            - (1 - _yv) / np.clip(1 - _A2, 1e-12, None)
        ) * _A2 * (1 - _A2) / _n
        _dW2 = _A1.T @ _dZ2 + 2*_lam*sym_W2
        _db2 = _dZ2.sum(axis=0, keepdims=True)
        _dZ1 = (_dZ2 @ sym_W2.T) * (_Z1 > 0)
        _dW1 = X_data.T @ _dZ1 + 2*_lam*sym_W1
        _db1 = _dZ1.sum(axis=0, keepdims=True)
        sym_W1 -= _lr * _dW1
        sym_b1 -= _lr * _db1
        sym_W2 -= _lr * _dW2
        sym_b2 -= _lr * _db2
    return X_data, sym_W1, sym_W2, sym_b1, sym_b2, y_data


@app.cell
def _(mo):
    cfp_slider = mo.ui.slider(
        0.5, 5.0, value=1.0, step=0.5,
        label=r"$c_{FP}$ — cost of false positive (treating a non-benefiter)"
    )
    cfn_slider = mo.ui.slider(
        0.5, 5.0, value=1.0, step=0.5,
        label=r"$c_{FN}$ — cost of false negative (withholding from a benefiter)"
    )
    mo.vstack([cfp_slider, cfn_slider])
    return cfn_slider, cfp_slider


@app.cell
def _(
    ListedColormap,
    X_data,
    cfn_slider,
    cfp_slider,
    mo,
    np,
    plt,
    sigmoid,
    sym_W1,
    sym_W2,
    sym_b1,
    sym_b2,
    y_data,
):
    _cfp    = cfp_slider.value
    _cfn    = cfn_slider.value
    _thresh = _cfp / (_cfp + _cfn)
    _n      = X_data.shape[0]
    _yv     = y_data.reshape(-1, 1)

    # Shared decision grid
    _res     = 150
    _g1      = np.linspace(X_data[:, 0].min() - 0.5, X_data[:, 0].max() + 0.5, _res)
    _g2      = np.linspace(X_data[:, 1].min() - 0.5, X_data[:, 1].max() + 0.5, _res)
    _G1, _G2 = np.meshgrid(_g1, _g2)
    _Xg      = np.column_stack([_G1.ravel(), _G2.ravel()])

    # ── Approach A: use the one-time symmetric weights, apply threshold p* ───────
    _A2a  = sigmoid(np.maximum(0, _Xg @ sym_W1 + sym_b1) @ sym_W2 + sym_b2)
    _dec_A = (_A2a.ravel() >= _thresh).reshape(_res, _res)

    # ── Approach B: retrain with asymmetric loss, apply threshold 0.5 ───────────
    _r   = np.random.default_rng(0)
    _nh  = 8
    _W1b = _r.normal(0, np.sqrt(2 / 2),   (2, _nh))
    _b1b = np.zeros((1, _nh))
    _W2b = _r.normal(0, np.sqrt(2 / _nh), (_nh, 1))
    _b2b = np.zeros((1, 1))
    _lr  = 0.05
    _lam = 1e-3

    for _ep in range(2000):
        _Z1b = X_data @ _W1b + _b1b
        _A1b = np.maximum(0, _Z1b)
        _A2b = sigmoid(_A1b @ _W2b + _b2b)
        _dZ2b = -(
            _cfn * _yv / np.clip(_A2b, 1e-12, None)
            - _cfp * (1 - _yv) / np.clip(1 - _A2b, 1e-12, None)
        ) * _A2b * (1 - _A2b) / _n
        _dW2b = _A1b.T @ _dZ2b + 2*_lam*_W2b
        _db2b = _dZ2b.sum(axis=0, keepdims=True)
        _dZ1b = (_dZ2b @ _W2b.T) * (_Z1b > 0)
        _dW1b = X_data.T @ _dZ1b + 2*_lam*_W1b
        _db1b = _dZ1b.sum(axis=0, keepdims=True)
        _W1b -= _lr * _dW1b
        _b1b -= _lr * _db1b
        _W2b -= _lr * _dW2b
        _b2b -= _lr * _db2b

    _A2bg  = sigmoid(np.maximum(0, _Xg @ _W1b + _b1b) @ _W2b + _b2b)
    _dec_B = (_A2bg.ravel() >= 0.5).reshape(_res, _res)

    # ── Figure: side-by-side ─────────────────────────────────────────────────────
    _cmap = ListedColormap(["#ffcccc", "#ccffcc"])
    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(14, 6))

    for _ax, _dec, _ttl, _sub in [
        (_ax1, _dec_A,
         "Approach A: symmetric loss",
         r"threshold $p^* = " + f"{_thresh:.2f}" + "$"),
        (_ax2, _dec_B,
         "Approach B: asymmetric loss",
         r"threshold = 0.5"),
    ]:
        _ax.contourf(_G1, _G2, _dec.astype(float),
                     levels=[-0.5, 0.5, 1.5], cmap=_cmap, alpha=0.6)
        _ax.contour(_G1, _G2, _dec.astype(float),
                    levels=[0.5], colors="k", linewidths=2)
        for _cls, _m, _cl in [(1, "o", "Success (y=1)"), (0, "s", "Failure (y=0)")]:
            _mask = y_data == _cls
            _ax.scatter(X_data[_mask, 0], X_data[_mask, 1], marker=_m,
                        c="green" if _cls == 1 else "red",
                        edgecolors="k", s=22, alpha=0.65, label=_cl)
        _ax.set_xlabel(r"$x_1$ (health score)")
        _ax.set_ylabel(r"$x_2$ (age index)")
        _ax.set_title(_ttl + "\n" + _sub, fontsize=10)
        _ax.legend(fontsize=8, loc="upper right")

    _fig.suptitle(
        r"$c_{FP}=" + str(_cfp) + r"$,  $c_{FN}=" + str(_cfn) + "$",
        fontsize=12, fontweight="bold"
    )
    _fig.tight_layout()

    _pct_A = 100.0 * _dec_A.mean()
    _pct_B = 100.0 * _dec_B.mean()
    _msg = (
        "| | Approach A | Approach B |\n"
        + "|---|---|---|\n"
        + "| Training loss | symmetric | asymmetric ($c_{FP}="
        + str(_cfp) + r", c_{FN}=" + str(_cfn) + r"$) |" + "\n"
        + "| Decision threshold | $p^* = " + f"{_thresh:.2f}" + "$ | 0.5 |\n"
        + "| Green (treat) region | " + f"{_pct_A:.1f}%" + " | " + f"{_pct_B:.1f}%" + " |\n\n"
        + "With balanced classes and sufficient model capacity the two frontiers nearly coincide. "
        + "The gap grows under **class imbalance** or with a **smaller network**, "
        + "where B's amplified gradient signal for the costly error type gives it an edge."
    )
    mo.vstack([_fig, mo.callout(mo.md(_msg), kind="info")])
    return


if __name__ == "__main__":
    app.run()
