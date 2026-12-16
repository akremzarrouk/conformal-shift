# Conformal prediction under covariate shift

A small, reproducible study of what happens to conformal prediction intervals when test inputs drift away from the training data, and how much weighted conformal prediction fixes it.

Author: Akrem Zarrouk. Version 0.1 (December 2026).

## Question

Split conformal prediction promises that, for example, 90% of future outcomes fall inside the interval. That promise assumes the test data come from the same distribution as the calibration data. In real systems inputs drift. This study measures:

1. How far split conformal coverage falls as the shift grows.
2. Whether weighted conformal prediction (Tibshirani, Barber, Candes and Ramdas, 2019) restores 90% coverage, using the true likelihood ratio and an estimated one.
3. What it costs: wider intervals, and intervals that become infinite when the shift is large.

## Design

- Data: 5 inputs, standard normal for training and calibration. Test inputs are shifted along the first input by 0 to 2 standard deviations. The outcome is non-linear and its noise grows with the first input, so the shifted region is also harder to predict.
- Model: gradient boosted trees (scikit-learn `HistGradientBoostingRegressor`) trained on 2,000 points.
- Factorial design: 5 shift levels x 2 calibration sizes (200, 1,000) x 3 methods, 50 repetitions per cell, 1,000 test points each.
- Methods:
  - Split conformal with absolute residual scores.
  - Weighted conformal with the true density ratio (an oracle, as an upper reference).
  - Weighted conformal with a ratio estimated by logistic regression that separates calibration inputs from unlabeled test inputs. It never sees test labels.

## Results

![Coverage, width and infinite intervals](coverage_width.png)

| Shift | Method | Coverage (n=200) | Coverage (n=1000) | Infinite intervals (n=200) | Infinite intervals (n=1000) |
| --- | --- | --- | --- | --- | --- |
| 0.0 | Split | 0.901 | 0.899 | 0% | 0% |
| 1.0 | Split | 0.837 | 0.830 | 0% | 0% |
| 2.0 | Split | 0.676 | 0.671 | 0% | 0% |
| 1.0 | Weighted, estimated ratio | 0.902 | 0.896 | 0.6% | 0% |
| 2.0 | Weighted, estimated ratio | 0.931 | 0.922 | 30.3% | 9.4% |

Full numbers: `summary.csv` (cell means) and `results.csv` (every repetition).

## Findings

1. **Split conformal fails quietly under shift.** At a 2 standard deviation shift, intervals cover only 67% of outcomes instead of 90%, and their width does not change, so nothing warns the user. A larger calibration set does not help.
2. **Weighted conformal restores coverage.** With either ratio, mean coverage is between 89.5% and 93.3% at every shift level (`summary.csv`), so never far below the 90% target.
3. **An estimated ratio works almost as well as the true one** in this setting. A simple logistic regression on unlabeled test inputs was enough.
4. **The price is width and, under large shift, uninformative intervals.** At the largest shift, median finite intervals are 40% to 65% wider than at no shift. Because a few calibration points carry almost all the weight, 30% of test points get an infinite interval with 200 calibration points, falling to 9% with 1,000. In practice an infinite interval is an honest message: "the model has not seen data like this." Larger calibration sets reduce how often that happens.

## Follow-up: a misspecified ratio model

`experiment_misspecified.py` changes the kind of shift: test inputs become more spread out along the first input, instead of moving. The true ratio now depends on the square of that input, which linear logistic regression cannot represent. 30 repetitions per cell, 1,000 calibration points.

![Coverage under variance shift](coverage_misspecified.png)

| Test spread | Split | Weighted, true ratio | Weighted, linear logistic | Weighted, boosted classifier |
| --- | --- | --- | --- | --- |
| 1.0 (no shift) | 0.898 | 0.898 | 0.899 | 0.902 |
| 1.5 | 0.826 | 0.907 | 0.827 | 0.885 |
| 2.0 | 0.751 | 0.919 | 0.751 | 0.905 |
| 2.5 | 0.685 | 0.931 | 0.686 | 0.923 |

5. **A misspecified ratio model gives no protection at all** (in the chart, the split conformal line is hidden under the linear logistic line). Because the spread grows symmetrically, linear logistic regression sees no difference between calibration and test inputs. It returns a flat ratio, and its coverage is exactly that of plain split conformal: 69% instead of 90%. Weighting is only as good as the ratio model.
6. **A flexible classifier fixes most of it.** Gradient boosted trees recover 89% to 92% coverage. The cost is more infinite intervals (16% to 29% at the two largest shifts, against 6% to 15% with the true ratio), because the estimated weights are noisier.

## Follow-up: real data (diabetes dataset)

`experiment_real.py` uses the diabetes dataset bundled with scikit-learn (442 patients, 10 measurements; target = disease progression after one year). Test patients are drawn from a held-out pool with probability proportional to exp(beta * BMI), so heavier patients are over-represented, as when a model built at one clinic is used at another. Because the sampling is controlled, the true ratio is known. Ridge regression, about 110 calibration patients, 200 random splits per setting, under a minute to run.

![Coverage on real data](coverage_real.png)

| beta | Split | Weighted, true ratio | Weighted, logistic | Infinite intervals (true / logistic) |
| --- | --- | --- | --- | --- |
| 0 | 0.903 | 0.903 | 0.909 | 0% / 0% |
| 1.0 | 0.868 | 0.917 | 0.918 | 7% / 9% |
| 2.0 | 0.825 | 0.933 | 0.937 | 48% / 55% |

7. **The same failure appears on real data.** Split conformal drops to 83% at the strongest shift, and the spread across splits widens: some splits cover far less.
8. **With small calibration sets, weighted conformal keeps its promise mostly by refusing.** At beta 2, about half the test patients get an infinite interval. That is honest (the model has seen too few heavy patients), but it is not useful. This makes the practical question sharp: how many calibration points does a given shift require? That is the natural next experiment.

## Follow-up: how much calibration data does a shift need?

`experiment_calsize.py` keeps the synthetic mean-shift setup, uses the true ratio, and grows the calibration set from 100 to 5,000 points (20 repetitions each, about 1.5 minutes).

![Infinite intervals by calibration size](calsize.png)

| Calibration size | Shift 1.0 | Shift 1.5 | Shift 2.0 |
| --- | --- | --- | --- |
| 100 | 2.9% | 22.4% | 42.9% |
| 200 | 0.4% | 9.1% | 31.1% |
| 1,000 | 0% | 0.9% | 8.8% |
| 5,000 | 0% | 0% | 1.5% |

(Share of test points with an infinite interval. Coverage stays at 0.89 to 0.96 throughout.)

9. **A simple rule of thumb fits these numbers.** For this Gaussian shift, importance weights shrink the calibration set to an effective size of about n x exp(-shift^2) (Kish's effective sample size). Infinite intervals fall below about 1.5% once that effective size reaches roughly 75 to 100: 200 points at shift 1.0, 1,000 at shift 1.5, 5,000 at shift 2.0. In practice: estimate the effective sample size from the fitted weights before trusting weighted intervals. This rule is checked on one synthetic family only; testing it on other shifts is open work.

## A reusable check: `diagnostics.py`

The findings above become a pre-flight check that needs only the inputs (no labels): `shift_report(x_cal, x_test)` says whether a shift is detectable, whether a linear ratio model is enough, and the effective calibration size, with plain warnings. `python diagnostics.py` runs it on four cases:

| Case | AUC linear | AUC boosted | Effective size (of 1,000) | Warnings |
| --- | --- | --- | --- | --- |
| No shift | 0.52 | 0.48 | 979 | none |
| Mean shift 1.0 | 0.77 | 0.71 | 380 | none |
| Mean shift 2.0 | 0.92 | 0.89 | 74 | small effective size |
| Spread x2 | 0.53 | 0.63 | 3 | linear ratio misspecified; small effective size |

Caveat: classifiers flatten extreme ratios, so under strong shift the estimated effective size is optimistic (74 estimated vs about 18 in theory for the mean shift of 2.0). `pytest` runs its two tests.

## Limits of this version

- Synthetic data with a known, simple (Gaussian mean) shift. The logistic ratio estimator is correctly specified here, which flatters it.
- One model class and one score function.
- Coverage is marginal (averaged over test points), not conditional on the input.

## Next steps

1. Done in version 0.1: misspecified ratio estimation (see the follow-up above). Next: a diagnostic that warns when the ratio model is too simple, for example comparing classifier accuracy against chance.
2. A real dataset with natural drift, for example data split by time.
3. Ratio clipping and its effect on infinite intervals versus coverage.
4. Conformalized quantile regression scores, which adapt width to the input.

## Run it

```
pip install numpy scikit-learn matplotlib
python experiment.py
```

Runs in about 30 seconds on a laptop CPU. Every repetition uses a fixed seed, so results are reproducible.

## Reference

Tibshirani, R. J., Barber, R. F., Candes, E. J. and Ramdas, A. (2019). Conformal prediction under covariate shift. Advances in Neural Information Processing Systems 32.
