# Conformal prediction under covariate shift

**When does weighted conformal prediction work, and what does it cost?** A reproducible simulation study on synthetic data, the diabetes data and California housing.

![Four shifts with the same effective sample size give very different shares of infinite intervals; a closed-form tail formula matches the observed share](figures/families.png)

> [!NOTE]
> This is a measurement study of an existing method (Tibshirani, Barber, Candes and Ramdas, 2019), not a new method. Status: version 0.2, complete, not maintained as a library. Read the [5-page report](report/report.pdf) for the full argument.

## What this is, and why it matters

A 90% prediction interval stops covering 90% of outcomes when test inputs drift away from the data it was calibrated on. In this study coverage fell to 67% at a two standard deviation shift, and the interval width did not change, so nothing warned the user. Weighted conformal prediction repairs this by reweighting calibration points, and it pays by returning infinite intervals for some test points.

## Quick start

Requires Python 3.12.

```bash
pip install -r requirements.txt
pytest
python src/experiment_real.py   # diabetes data, under a minute
```

Pre-flight check on your own inputs (no labels needed):

```python
from diagnostics import shift_report  # with src/ on your Python path
print(shift_report(x_cal, x_test))
```

It reports whether a shift is detectable, the predicted share of infinite intervals, and the calibration size needed to cut that to 1%. It cannot see a change in the outcome relation, and it can badly underestimate infinite intervals when the weight tail outgrows what a tree can extrapolate.

## Findings

Numbers are means over repetitions. Target coverage is 90%. Coverage counts an infinite interval as covering.

| Finding | Evidence | Data |
| --- | --- | --- |
| Split conformal fails quietly under shift | 67% coverage at a 2 sd mean shift | [summary.csv](results/summary/summary.csv) |
| Weighting with a good ratio restores coverage, at a price | 92% coverage, 9% infinite intervals (n = 1,000) | [summary.csv](results/summary/summary.csv) |
| **My earlier rule of thumb measured the wrong quantity.** Effective sample size does not set the price; it is a loose ceiling (9 / ESS) | Same effective size 25 at n = 1,000: 7.1%, 0.1% and 0% infinite across three shift families. The old threshold held in every family I tried, but a constructed case has effective size 98 and 6.9% infinite | [summary_families.csv](results/summary/summary_families.csv), [summary_ess_counterexample.csv](results/summary/summary_ess_counterexample.csv) |
| The tail of the weights does (this follows from the definition and is in Ying et al., 2024) | Closed form within 0.74 points of observed in 50 settings | [summary_families.csv](results/summary/summary_families.csv) |
| A small tail error in the estimated ratio can be worse than no weighting | 80% against 89% coverage on California | [summary_california.csv](results/summary/summary_california.csv) |
| A boosted ratio must be cross-fitted | 100% infinite against 4% (20 inputs, n = 200) | [summary_highdim.csv](results/summary/summary_highdim.csv) |
| Clipping weights helps a wrong tail and hurts a right one | 80% to 89%, against 92% to 84% | [summary_clipping.csv](results/summary/summary_clipping.csv) |
| Quantile-regression scores (CQR) help the noisiest inputs | Noisiest group, no shift: 84% against 61% | [summary_cqr.csv](results/summary/summary_cqr.csv) |
| A regional split looked like a changed relation but was mostly a model extrapolating in location | South to north: 66% split with a location-aware model, 87% without | [summary_region_model.csv](results/summary/summary_region_model.csv) |
| On diabetes, weighting repairs real undercoverage, increasingly by refusing | Tilt 1.0: 86.8% to 91.8% with 9% infinite; tilt 2.0: 82.5% to 93.7% with 55% infinite | [summary_real.csv](results/summary/summary_real.csv) |

> [!IMPORTANT]
> Limits: Gaussian synthetic inputs, shift families chosen by me, mostly resampled real-data shifts, no dataset with real dates, marginal coverage only. Section 10 of the report lists them all.

## Repository layout

| Path | Contents |
| --- | --- |
| [report/](report/) | The report (`report.md`, `report.pdf`) and the script that builds the PDF |
| [src/](src/) | One script per experiment, plus `diagnostics.py` |
| [tests/](tests/) | Tests for the diagnostics |
| [results/raw/](results/raw/) | Every repetition of every experiment, one CSV each |
| [results/summary/](results/summary/) | Cell means and standard errors, one CSV each |
| [figures/](figures/) | Figures used in the report |
| [drafts/](drafts/) | Interview questions, a LinkedIn post and a personal statement draft |
| [archive/v0.1/](archive/v0.1/) | Version 0.1 summary, kept for history; it states the effective-size rule that later versions revise |

## Reproduce everything

Each script writes its raw CSV, summary CSV and figure to the folders above. Seeds are fixed. Run from the repository root.

| Script | Question | Time |
| --- | --- | --- |
| `src/experiment.py` | Split against weighted conformal, mean shift | 1 min |
| `src/experiment_misspecified.py` | A ratio model that misses a variance shift | 1 min |
| `src/experiment_real.py` | Diabetes data | under 1 min |
| `src/experiment_calsize.py` | Calibration size against infinite intervals | 2 min |
| `src/experiment_families.py` | Four shift families at equal effective size | 3 min |
| `src/experiment_highdim.py` | Many inputs, estimated ratios | 10 min |
| `src/experiment_california.py` | California housing, controlled and regional shift (downloads data once) | 10 min |
| `src/experiment_clipping.py` | Weight clipping | 5 min |
| `src/experiment_cqr.py` | CQR against absolute residuals | 5 min |
| `src/experiment_diagnostics.py` | Accuracy of the pre-flight estimates | 5 min |
| `src/experiment_region_model.py` | California regional split, model with and without location | 3 min |
| `src/experiment_ess_counterexample.py` | Two-weight case with effective size 98 | 1 min |
| `src/experiment_noise_check.py` | Is a 93% against 95% gap noise? | 8 min |

Times are rough, on a laptop CPU. To redraw the families figure without rerunning: `python src/experiment_families.py --plot-only`. To rebuild the report PDF: `python report/make_report_pdf.py`.

## Status, licence and authorship

Version 0.3, complete. MIT licence ([LICENSE](LICENSE)). Written largely with an AI coding assistant (Claude). I checked the results against the CSV files and am responsible for the claims.

## References

- Tibshirani, Barber, Candes and Ramdas (2019). Conformal prediction under covariate shift. NeurIPS 32.
- Romano, Patterson and Candes (2019). Conformalized quantile regression. NeurIPS 32.
- Lei and Candes (2021). Conformal inference of counterfactuals and individual treatment effects. JRSS B 83(5).
