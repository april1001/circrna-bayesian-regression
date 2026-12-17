TEST_LINE_1
    indented_line
TEST_LINE_3"""Bayesian linear regression of circRNA circularization yield.

This script reproduces the experimental-data analysis (Part 1) of the
ISYE 6420 course project. It takes raw electropherogram traces, converts
them into a percentage yield per sample, and fits two Bayesian regression
models with a Gibbs sampler:

    M0:  y = b0 + error                                  (intercept only)
    M1:  y = b0 + b1*Mg + b2*GTP + b3*Temp + b4*Time + error

Batches 1-3 are used for fitting (12 condition means) and batch 4 is held
out for retrospective prediction assessment (4 condition means).

Usage
-----
    python circrna_bayesian_regression.py
    python circrna_bayesian_regression.py --raw path/to/raw.csv --output results/

Inputs
------
Raw_Electropherogram_Data.csv
    Long-format traces with columns: sample_id, batch, sample_type
    ('ladder' or 'experimental'), point_index, signal.
Appendix_A_Sample_Data.csv
    Sample metadata with columns: sample_id, batch, condition, replicate,
    and the four experimental factors listed in FEATURES.

Outputs
-------
sample_responses.csv         Per-sample integrated areas and yields.
regression_input.csv         Condition means used for modelling.
regression_results.csv       Model comparison metrics for all five cases.
regression_coefficients.csv  Posterior summaries of the M1 coefficients.
Figure_1.png / .pdf          Model comparison (DIC and held-out RMSE).
Figure_A1.png / .pdf         Representative electropherogram with regions.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.signal import find_peaks

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent

# The four standardized covariates used in model M1.
FEATURES = ["MgCl2_mM_total", "GTP_mM", "circ_temp_C", "circ_time_min"]

# Point indices of the region boundaries on the batch-1 coordinate system.
# Element 0 is the lower bound of the total analysis region; elements 1 and 2
# bracket the target product; element 3 is reserved for the upper bound.
PRIMARY_REGION = [188, 378, 409, 438]

# Alternative (wider) target region, used as a sensitivity check on the
# response definition.
WIDER_REGION = [188, 352, 409, 446]

# Number of ladder peaks expected in every batch; used to align batches.
N_LADDER_PEAKS = 7

# Prior hyperparameters.
INTERCEPT_PRIOR_MEAN = 50.0   # percentage points
INTERCEPT_PRIOR_SD = 15.0     # percentage points
SLOPE_PRIOR_MEAN = 0.0
SLOPE_PRIOR_SD = 10.0         # percentage points per standard deviation
TAU_PRIOR_SHAPE = 2.0
TAU_PRIOR_RATE = 50.0         # implies a prior mean residual SD near 5 pp

# Gibbs sampler settings.
N_CHAINS = 4
N_WARMUP = 1000
N_DRAWS = 4000


# --------------------------------------------------------------------------
# Signal processing
# --------------------------------------------------------------------------

def integrate(x: np.ndarray, y: np.ndarray, lo: float, hi: float) -> float:
    """Integrate the trace y(x) between lo and hi by the trapezoidal rule.

    The bounds rarely fall on sampled points, so the signal is linearly
    interpolated at lo and hi before integration.
    """
    grid = np.r_[lo, x[(x > lo) & (x < hi)], hi]
    trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return trapezoid(np.interp(grid, x, y), grid)


def find_ladder_anchors(raw: pd.DataFrame) -> dict[int, np.ndarray]:
    """Locate the ladder peaks in each batch.

    Electrophoretic migration shifts slightly between batches, so region
    boundaries defined on batch 1 cannot be applied directly to the others.
    The ladder peaks provide common landmarks for mapping between batches.
    """
    anchors: dict[int, np.ndarray] = {}
    for batch, trace in raw.loc[raw.sample_type == "ladder"].groupby("batch"):
        trace = trace.sort_values("point_index")
        signal = trace.signal.to_numpy()
        peaks, _ = find_peaks(signal, prominence=0.025 * signal.max(), distance=6)
        if len(peaks) != N_LADDER_PEAKS:
            raise ValueError(
                f"Batch {batch}: found {len(peaks)} ladder peaks, "
                f"expected {N_LADDER_PEAKS}"
            )
        anchors[batch] = trace.point_index.to_numpy()[peaks]
    return anchors


def prepare(raw_path: Path, metadata_path: Path):
    """Convert raw traces into the condition-level dataset used for modelling.

    Steps
    -----
    1. Locate ladder peaks per batch and use them to map region boundaries
       from the batch-1 coordinate system onto each batch.
    2. Integrate the target region and the total analysis region per sample.
    3. Express the response as a percentage, y = 100 * A_target / A_total.
    4. Average the two replicates of each condition, giving 16 condition means.
    5. Label batches 1-3 as the fitting set and batch 4 as the assessment set.
    """
    raw = pd.read_csv(raw_path)
    meta = pd.read_csv(
        metadata_path,
        usecols=["sample_id", "batch", "condition", "replicate", *FEATURES],
    )

    anchors = find_ladder_anchors(raw)

    rows = []
    experimental = raw.loc[raw.sample_type == "experimental"]
    for sample_id, trace in experimental.groupby("sample_id"):
        trace = trace.sort_values("point_index")
        x = trace.point_index.to_numpy()
        signal = np.maximum(trace.signal.to_numpy(), 0)  # clip negative baseline
        batch = trace.batch.iloc[0]

        # Map the region boundaries onto this batch's coordinate system.
        primary = np.interp(PRIMARY_REGION, anchors[1], anchors[batch])
        wider = np.interp(WIDER_REGION, anchors[1], anchors[batch])

        total = integrate(x, signal, primary[0], x[-1])
        target = integrate(x, signal, primary[1], primary[2])
        wide_target = integrate(x, signal, wider[1], wider[2])

        rows.append(
            dict(
                sample_id=sample_id,
                A_target=target,
                A_total=total,
                y_percent=100 * target / total,
                wider_percent=100 * wide_target / total,
            )
        )

    samples = meta.merge(pd.DataFrame(rows), on="sample_id", validate="one_to_one")
    assert len(samples) == 32, f"expected 32 samples, got {len(samples)}"

    groups = samples.groupby(["batch", "condition"])
    assert (groups.size() == 2).all(), "every condition must have two replicates"
    assert (groups[FEATURES].nunique() == 1).all().all(), (
        "replicates of a condition must share the same factor settings"
    )

    data = groups[FEATURES + ["y_percent", "wider_percent"]].mean().reset_index()
    data["analysis_set"] = np.where(data.batch < 4, "fitting", "assessment")
    assert len(data) == 16, f"expected 16 condition means, got {len(data)}"

    return raw, anchors, samples, data


# --------------------------------------------------------------------------
# Gibbs sampler
# --------------------------------------------------------------------------

def gibbs(
    X: np.ndarray,
    y: np.ndarray,
    seed: int = 6420,
    slope_sd: float = SLOPE_PRIOR_SD,
    burn: int = N_WARMUP,
    draws: int = N_DRAWS,
):
    """Sample the posterior of a Gaussian linear model by Gibbs sampling.

    The model is y | b, tau ~ N(X b, 1/tau) with independent normal priors on
    the coefficients and a Gamma prior on the residual precision. Both full
    conditionals are available in closed form, so each draw is exact:

        b   | tau, y ~ N(V (tau X'y + Q m), V),  V = (tau X'X + Q)^-1
        tau | b, y   ~ Gamma(a + n/2, rate = b_rate + SSR/2)

    Returns
    -------
    beta : array, shape (chains, draws, p)
    tau  : array, shape (chains, draws)
    """
    n, p = X.shape

    prior_mean = np.r_[INTERCEPT_PRIOR_MEAN, np.full(p - 1, SLOPE_PRIOR_MEAN)]
    prior_sd = np.r_[INTERCEPT_PRIOR_SD, np.full(p - 1, slope_sd)]
    prior_precision = np.diag(1 / prior_sd**2)

    shape, rate = TAU_PRIOR_SHAPE, TAU_PRIOR_RATE
    XtX, Xty = X.T @ X, X.T @ y

    beta = np.empty((N_CHAINS, draws, p))
    tau = np.empty((N_CHAINS, draws))

    for chain in range(N_CHAINS):
        rng = np.random.default_rng(seed + chain)
        t = rng.gamma(shape, 1 / rate)  # initial draw from the prior

        for step in range(burn + draws):
            # Draw the coefficients given the current precision.
            cov = np.linalg.inv(t * XtX + prior_precision)
            mean = cov @ (t * Xty + prior_precision @ prior_mean)
            coeff = rng.multivariate_normal(mean, cov)

            # Draw the precision given the current coefficients.
            resid = y - X @ coeff
            t = rng.gamma(shape + n / 2, 1 / (rate + resid @ resid / 2))

            if step >= burn:
                beta[chain, step - burn] = coeff
                tau[chain, step - burn] = t

    return beta, tau


def rhat(draws: np.ndarray) -> np.ndarray:
    """Gelman-Rubin convergence diagnostic.

    Compares the variance between chains with the variance within chains.
    Values close to 1 indicate that the chains have mixed.
    """
    n = draws.shape[1]
    within = draws.var(axis=1, ddof=1).mean(axis=0)
    between = n * draws.mean(axis=1).var(axis=0, ddof=1)
    return np.sqrt(((n - 1) * within / n + between / n) / within)


# --------------------------------------------------------------------------
# Model fitting and comparison
# --------------------------------------------------------------------------

def regression_check(
    name: str,
    X: np.ndarray,
    X_test: np.ndarray,
    y: np.ndarray,
    y_test: np.ndarray,
    slope_sd: float = SLOPE_PRIOR_SD,
    seed: int = 6520,
):
    """Fit one model and compute fitting and predictive performance measures.

    Metrics
    -------
    DIC  Deviance information criterion, 2 E[D(theta)|y] - D(E[theta]|y).
         Smaller is better; pD is the effective number of parameters.
    LI   Laud-Ibrahim score for a replicate experiment. Smaller is better.
    holdout_rmse      Root mean squared error on the held-out batch.
    holdout_coverage  Held-out points inside their 95% predictive interval.
    ppc_sd_tail       Posterior predictive tail probability for the SD.
    """
    beta, tau = gibbs(X, y, seed=seed, slope_sd=slope_sd)
    beta_flat = beta.reshape(-1, X.shape[1])
    tau_flat = tau.ravel()

    fitted = beta_flat @ X.T
    predicted = beta_flat @ X_test.T

    # Deviance of each posterior draw, and of the posterior mean.
    deviance = len(y) * np.log(2 * np.pi / tau_flat) + tau_flat * np.sum(
        (fitted - y) ** 2, axis=1
    )
    deviance_at_mean = len(y) * np.log(2 * np.pi / tau_flat.mean()) + tau_flat.mean() * np.sum(
        (X @ beta_flat.mean(0) - y) ** 2
    )
    p_dic = deviance.mean() - deviance_at_mean

    # Posterior predictive draws for the held-out batch and the fitting set.
    rng = np.random.default_rng(seed + 50)
    noise_test = rng.normal(size=predicted.shape) / np.sqrt(tau_flat[:, None])
    noise_fit = rng.normal(size=fitted.shape) / np.sqrt(tau_flat[:, None])
    pred_draws = predicted + noise_test
    rep_draws = fitted + noise_fit

    lower, upper = np.quantile(pred_draws, [0.025, 0.975], axis=0)
    slope_ci = np.quantile(beta_flat[:, 1:], [0.025, 0.975], axis=0)

    mle = np.linalg.lstsq(X, y, rcond=None)[0]
    sigma = 1 / np.sqrt(tau_flat)

    row = dict(
        model=name,
        fitting_RMSE=np.sqrt(np.mean((fitted.mean(0) - y) ** 2)),
        DIC=deviance.mean() + p_dic,
        pD=p_dic,
        LI=np.sqrt(
            np.sum((fitted.mean(0) - y) ** 2 + fitted.var(0) + np.mean(1 / tau_flat))
        ),
        holdout_rmse=np.sqrt(np.mean((predicted.mean(0) - y_test) ** 2)),
        holdout_coverage=int(np.sum((lower <= y_test) & (y_test <= upper))),
        ppc_sd_tail=np.mean(rep_draws.std(axis=1, ddof=1) >= y.std(ddof=1)),
        max_rhat=max(np.max(rhat(beta)), rhat(tau)),
        slope_intervals_excluding_zero=int(
            np.sum((slope_ci[0] > 0) | (slope_ci[1] < 0))
        ),
        mle_sigma=np.sqrt(np.mean((y - X @ mle) ** 2)),
        posterior_sigma_mean=sigma.mean(),
        sigma_lower95=np.quantile(sigma, 0.025),
        sigma_upper95=np.quantile(sigma, 0.975),
    )

    if X.shape[1] > 1:
        # How much the data shrank the slope variances relative to the prior.
        var_reduction = 1 - beta_flat[:, 1:].var(axis=0, ddof=1) / slope_sd**2
        corr = np.corrcoef(beta_flat[:, 1:], rowvar=False)
        row.update(
            min_variance_reduction=var_reduction.min(),
            max_variance_reduction=var_reduction.max(),
            max_abs_slope_correlation=np.abs(
                corr[np.triu_indices(X.shape[1] - 1, 1)]
            ).max(),
        )

    coefficients = pd.DataFrame(
        dict(
            parameter=["Intercept", *FEATURES][: X.shape[1]],
            MLE=mle,
            posterior_mean=beta_flat.mean(0),
            posterior_SD=beta_flat.std(0, ddof=1),
            lower95=np.quantile(beta_flat, 0.025, axis=0),
            upper95=np.quantile(beta_flat, 0.975, axis=0),
        )
    )
    return row, coefficients


def regression(data: pd.DataFrame, out: Path) -> pd.DataFrame:
    """Fit all five cases and write the comparison tables.

    Cases
    -----
    M0               Intercept only.
    M1               Four standardized covariates.
    M1 prior SD 5    Narrower slope prior (sensitivity check).
    M1 prior SD 20   Wider slope prior (sensitivity check).
    M1 wider region  Alternative target region (response-definition check).
    """
    train = data[data.batch < 4]
    test = data[data.batch == 4]

    # Standardize using the fitting set only, so the held-out batch is not
    # used in any way before assessment.
    center = train[FEATURES].mean()
    scale = train[FEATURES].std(ddof=1)
    X = np.column_stack([np.ones(len(train)), (train[FEATURES] - center) / scale])
    X_test = np.column_stack([np.ones(len(test)), (test[FEATURES] - center) / scale])

    y = train.y_percent.to_numpy()
    y_test = test.y_percent.to_numpy()
    y_wide = train.wider_percent.to_numpy()
    y_wide_test = test.wider_percent.to_numpy()

    cases = [
        ("M0", X[:, :1], X_test[:, :1], y, y_test, SLOPE_PRIOR_SD, 6420),
        ("M1", X, X_test, y, y_test, SLOPE_PRIOR_SD, 6520),
        ("M1 prior SD 5", X, X_test, y, y_test, 5.0, 6520),
        ("M1 prior SD 20", X, X_test, y, y_test, 20.0, 6520),
        ("M1 wider region", X, X_test, y_wide, y_wide_test, SLOPE_PRIOR_SD, 6520),
    ]

    rows = []
    for case in cases:
        row, coefficients = regression_check(*case)
        rows.append(row)
        if case[0] == "M1":
            coefficients.to_csv(out / "regression_coefficients.csv", index=False)

    result = pd.DataFrame(rows)

    # Prior predictive check: what fraction of simulated responses fall
    # outside the feasible 0-100% range under the M1 prior alone.
    rng = np.random.default_rng(6420)
    prior_beta = rng.normal(
        np.r_[INTERCEPT_PRIOR_MEAN, np.zeros(len(FEATURES))],
        np.r_[INTERCEPT_PRIOR_SD, np.full(len(FEATURES), SLOPE_PRIOR_SD)],
        size=(20000, len(FEATURES) + 1),
    )
    prior_tau = rng.gamma(TAU_PRIOR_SHAPE, 1 / TAU_PRIOR_RATE, size=20000)
    prior_y = prior_beta @ X.T + rng.normal(size=(20000, len(y))) / np.sqrt(
        prior_tau[:, None]
    )
    result["prior_predictive_outside_fraction_M1"] = np.mean(
        (prior_y < 0) | (prior_y > 100)
    )

    result.to_csv(out / "regression_results.csv", index=False)
    print(result.to_string(index=False), flush=True)
    return result


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

def figures(result: pd.DataFrame, raw: pd.DataFrame, anchors: dict, out: Path) -> None:
    """Draw the two figures belonging to the experimental-data analysis."""
    sns.set_theme(style="whitegrid", context="talk")
    blue, teal, coral, gray = "#4b5aa5", "#239d92", "#ef684e", "#aeb5c0"

    def save(fig: plt.Figure, name: str) -> None:
        for suffix in ("png", "pdf"):
            fig.savefig(out / f"{name}.{suffix}", dpi=300, bbox_inches="tight")
        plt.close(fig)

    # Figure 1: model comparison on the fitting set and the held-out batch.
    comparison = result[result.model.isin(["M0", "M1"])]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    panels = [
        ("DIC", "(a) Fitting-set DIC", "DIC"),
        ("holdout_rmse", "(b) Last-batch prediction", "RMSE (pp)"),
    ]
    for ax, (column, title, ylabel) in zip(axes, panels):
        sns.barplot(
            data=comparison,
            x="model",
            y=column,
            hue="model",
            palette={"M0": blue, "M1": teal},
            legend=False,
            ax=ax,
        )
        for bars in ax.containers:
            ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set(title=title, xlabel="", ylabel=ylabel)
        ax.set_ylim(0, comparison[column].max() * 1.2)
    sns.despine()
    fig.tight_layout()
    save(fig, "Figure_1")

    # Figure A1: a representative trace with the target region shaded.
    trace = raw.loc[raw.sample_id == "B1_1-1"].sort_values("point_index")
    x = trace.point_index.to_numpy()
    signal = trace.signal.to_numpy()
    bounds = np.interp(PRIMARY_REGION, anchors[1], anchors[1])

    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(x, signal, color=blue, lw=1.2, label="Exported signal")
    shaded = np.r_[bounds[1], x[(x > bounds[1]) & (x < bounds[2])], bounds[2]]
    ax.fill_between(
        shaded,
        0,
        np.interp(shaded, x, np.maximum(signal, 0)),
        color=teal,
        alpha=0.30,
        label="Target region",
    )
    for i, bound in enumerate(bounds):
        is_target_edge = i in (1, 2)
        ax.axvline(
            bound,
            color=coral if is_target_edge else gray,
            ls="-." if is_target_edge else "--",
            lw=1,
        )
    ax.set(
        xlabel="Exported point index",
        ylabel="Signal",
        title="Representative electropherogram",
    )
    ax.legend(loc="upper right")
    sns.despine()
    fig.tight_layout()
    save(fig, "Figure_A1")


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bayesian regression of circRNA circularization yield"
    )
    parser.add_argument("--raw", type=Path, default=ROOT / "Raw_Electropherogram_Data.csv")
    parser.add_argument("--metadata", type=Path, default=ROOT / "Appendix_A_Sample_Data.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "regression_results")
    args = parser.parse_args()

    out = args.output
    out.mkdir(parents=True, exist_ok=True)

    raw, anchors, samples, data = prepare(args.raw, args.metadata)
    samples.to_csv(out / "sample_responses.csv", index=False)
    data.to_csv(out / "regression_input.csv", index=False)

    result = regression(data, out)
    figures(result, raw, anchors, out)

    print(f"All outputs written to {out}", flush=True)


if __name__ == "__main__":
    main()
