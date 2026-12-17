# Bayesian regression of circRNA circularization yield

Bayesian linear regression of circular RNA (circRNA) circularization yield on
four reaction factors, fitted with a Gibbs sampler. This is the
experimental-data analysis of an ISYE 6420 course project, extracted as a
standalone, reproducible script.

## Question

Does including the reaction factors improve prediction of circRNA yield, and
are the individual factor effects resolved by the available data?

## Data

Electropherograms from circRNA samples across four batches. Each batch
contains four experimental conditions with two replicates per condition
(32 samples). All reactions started from a common pooled material.

The response is the percentage of the integrated non-negative signal falling
in a target region:

```
y = 100 * A_target / A_total
```

Region boundaries are defined on the batch-1 coordinate system and mapped onto
each batch using ladder peaks as anchors. Replicates are averaged, giving 16
condition means.

| Set | Batches | Condition means |
|---|---|---|
| Fitting | 1-3 | 12 |
| Assessment | 4 | 4 |

## Models

```
M0:  y = b0 + error
M1:  y = b0 + b1*Mg + b2*GTP + b3*Temp + b4*Time + error
```

Covariates are standardized on the fitting set, so the slopes are comparable
and the intercept is the yield at average conditions.

Likelihood and priors:

```
y_i | b, tau ~ N(x_i' b, 1/tau)
b0           ~ N(50, 15^2)
b_j          ~ N(0, 10^2),  j = 1..4
tau          ~ Gamma(2, 50)
```

The Gaussian likelihood approximates a bounded response. Observed yields lie
between 26% and 41%, far from both bounds; a prior predictive check reports
the fraction of simulated responses outside 0-100%.

## Inference

The model is conjugate, so both full conditionals are available in closed form
and the posterior is sampled by Gibbs sampling:

```
b   | tau, y ~ N(V (tau X'y + Q m), V),   V = (tau X'X + Q)^-1
tau | b, y   ~ Gamma(a + n/2, rate = b_rate + SSR/2)
```

Four chains, 1,000 warm-up draws discarded, 4,000 retained per chain.
Convergence is checked with the Gelman-Rubin diagnostic.

## Assessment

| Measure | Data used | Direction |
|---|---|---|
| DIC | Fitting set | Lower is better |
| Laud-Ibrahim (LI) | Fitting set | Lower is better |
| RMSE | Held-out batch 4 | Lower is better |
| 95% predictive interval coverage | Held-out batch 4 | Nominal 4/4 |

Sensitivity is assessed by varying the slope prior SD (5, 10, 20) and by
re-running the analysis on a wider target region.

## Usage

```bash
pip install numpy pandas scipy matplotlib seaborn
python circrna_bayesian_regression.py
```

Optional arguments:

```bash
python circrna_bayesian_regression.py \
    --raw Raw_Electropherogram_Data.csv \
    --metadata Appendix_A_Sample_Data.csv \
    --output regression_results
```

Runtime is a few seconds on a laptop.

### Input files

`Raw_Electropherogram_Data.csv` - long-format traces with columns
`sample_id`, `batch`, `sample_type` (`ladder` or `experimental`),
`point_index`, `signal`.

`Appendix_A_Sample_Data.csv` - sample metadata with columns `sample_id`,
`batch`, `condition`, `replicate`, `MgCl2_mM_total`, `GTP_mM`,
`circ_temp_C`, `circ_time_min`.

### Outputs

| File | Contents |
|---|---|
| `sample_responses.csv` | Per-sample integrated areas and yields |
| `regression_input.csv` | Condition means used for modelling |
| `regression_results.csv` | Model comparison metrics, all five cases |
| `regression_coefficients.csv` | Posterior summaries of the M1 coefficients |
| `Figure_1.png` / `.pdf` | DIC and held-out RMSE |
| `Figure_A1.png` / `.pdf` | Representative electropherogram with regions |

## Results

| Metric | M0 | M1 |
|---|---|---|
| Fitting RMSE (pp) | 3.90 | 3.32 |
| DIC | 70.64 | 76.42 |
| LI | 21.60 | 23.42 |
| Last-batch RMSE (pp) | 5.92 | 3.41 |
| Last-batch 95% PI coverage | 4/4 | 4/4 |

M1 reduced the last-batch RMSE by 42.5%, while DIC and LI favored M0; the
effective parameter count rose from 1.82 to 5.84. All four slope credible
intervals included zero, and this did not change when the slope prior SD was
set to 5 or 20.

## Limitations

The dataset is small and was analyzed retrospectively. Condition and batch are
fully confounded: each condition appears in only one batch, so the slopes
absorb batch effects. The held-out batch sits in a low-Mg, high-temperature
corner of the design space, making its assessment an extrapolation rather than
an ordinary prediction test. Averaging replicates discards information about
measurement error.

These data are therefore insufficient to establish which model predicts
better, or to resolve the individual factor effects. Separating batch from
condition, and collecting time-course observations, would address both gaps.

## References

Puttaraju, M., and M. D. Been. 1992. "Group I Permuted Intron-Exon (PIE)
Sequences Self-Splice to Produce Circular Exons." *Nucleic Acids Research*
20: 5357-5364.
# circrna-bayesian-regression
Bayesian linear regression of circRNA circularization yield, fitted with a Gibbs sampler
