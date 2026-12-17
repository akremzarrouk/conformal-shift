# When does weighted conformal prediction work, and what does it cost?

Akrem Zarrouk. BSc Data Science and Business Analytics, University of London / LSE. December 2026.

## Abstract

Split conformal prediction loses its coverage when test inputs drift away from calibration inputs. Weighted conformal prediction can restore it. I measured when it does, what it costs, and how it fails, on synthetic shifts and two real datasets. The cost is infinite intervals. Their share is set by the upper tail of the importance weights. The effective sample size, which I had previously proposed as a rule of thumb, is only a loose ceiling on it: the old threshold held in every shift family I tested, but I could construct a case where it fails. The failures I found come from the estimated ratio: a model that misses the shift, a model that extrapolates wrongly in the tail, and a flexible model that scores its own training points. A regional test on California looked like a changed price relation, but a rerun showed it was mostly the prediction model extrapolating in location, so I do not claim to have measured a changed relation on real data. I did not develop a new method.

## 1. Background

Split conformal prediction takes a fitted model and n held-out calibration points, computes a score for each (here the absolute residual), and uses the ceil((n+1)(1-alpha))-th smallest score as the interval half-width. If calibration and test points are exchangeable, coverage is at least 1-alpha, on average over calibration and test draws. Throughout, alpha = 0.1.

Under covariate shift the input distribution changes from P to Q while the distribution of y given x stays fixed. Tibshirani, Barber, Candes and Ramdas (2019) restore the guarantee by weighting calibration point i by w(x_i), where w = dQ/dP. The test point gets weight w(x), placed on an infinite score. The guarantee needs the true w, up to a constant, and Q must not put mass where P has none.

A direct consequence of this definition is used below. The quantile is infinite exactly when the calibration weights cannot reach 1-alpha of the total:

    interval at x is infinite  iff  w(x) > alpha / (1 - alpha) * sum_i w(x_i)

With alpha = 0.1 and w normalised to mean 1 under P, the sum is about n, so a test point is lost when its weight exceeds about n/9. The expected share of infinite intervals is therefore close to Q(w(X) > n/9), a property of the tail of w.

This is not new. Ying, Guo, Khamaru and Hung (2024, version 1, Section 3) state the same event in p-value form (the interval is infinite exactly when the test point's weighted p-value is at most alpha) and, in their Remark 2, lower-bound the probability of a finite interval using weights truncated at n alpha / (2(1 - alpha)), which is of the same order as n/9. I did not find in that version an effective-size comparison or closed forms for specific shift families, but I read it only in part, and later versions have a new title and may differ. What I add is a measurement: how well the n/9 tail formula matches simulations across shift families, and how it compares with the effective-size rule.

## 2. Setup

Models are scikit-learn histogram gradient boosted trees (ridge regression for the diabetes data). Synthetic inputs are five standard normals; the outcome is non-linear in three of them and its noise standard deviation is 0.3 + 0.4|x0|, so a shift along x0 also moves test points to a noisier region. Seeds are fixed and every repetition is written to a CSV file. Coverage counts an infinite interval as covering, so it should always be read next to the share of infinite intervals.

## 3. The problem, and the fix when the ratio is right

Under a mean shift of two standard deviations along x0, split conformal covers 67.6% (n = 200) and 67.1% (n = 1,000) instead of 90%, with unchanged width. Weighted conformal with a logistic ratio covers 93.1% and 92.2% (standard errors 0.7 points each; split: 0.5 and 0.3). The price is that 30.3% and 9.4% of intervals are infinite (`summary.csv`, 50 repetitions). The 93.1% at n = 200 is a noisy estimate: a 400-repetition rerun with fresh seeds (`summary_noise_check.csv`) gives 94.4% for both the true and the logistic ratio, with standard error 0.25 points, and the sampling path of Section 6 gives the same. The 93.1% here and the 95.2% in Section 6 (true ratio, 100 repetitions) each sit about 1.8 standard errors from that value, in opposite directions.

The same pattern appears on the diabetes data (442 patients; ridge model; test patients resampled toward high BMI; 200 repetitions; `summary_real.csv`). Split conformal covers 86.8%, 85.8% and 82.5% at tilts of 1.0, 1.5 and 2.0 (standard error 0.6 to 1.4 points). Weighted conformal with a logistic ratio covers 91.8%, 93.0% and 93.7%, but with 9.2%, 33.3% and 55.4% infinite intervals. Because infinite intervals count as covering, the finite intervals alone cover about 91%, 90% and 86%. The repair is therefore real at a tilt of 1.0 and increasingly bought by refusing to predict at larger tilts. With a pool of about 110 patients the "true" ratio is only approximate (see Limits).

## 4. The effective sample size is the wrong quantity, but a loose ceiling

Version 0.1 of this study proposed that infinite intervals fall below about 1.5% once the effective calibration size, n * exp(-shift^2) for a Gaussian mean shift, reaches 75 to 100. To test it, I matched four shift families on the same theoretical effective size n / E_Q[w] and used the true ratio (`summary_families.csv`, 100 repetitions per setting; standard errors in brackets, in points).

| Effective size 25 | n = 200 | n = 1,000 | n = 5,000 |
| --- | --- | --- | --- |
| Mean shift, one input | 8.3% (0.2) | 7.1% (0.1) | 5.6% (0.1) |
| Mean shift, five inputs | 8.0% (0.2) | 7.1% (0.2) | 5.4% (0.1) |
| Variance shift | 0.8% (0.0) | 0.1% (0.0) | 0.0% (0.0) |
| Truncation (bounded weights) | 0% | 0% | 0% |

Share of infinite intervals. If the effective size set the price, each column would show one value. It does not: the effective size is too pessimistic for every family except the Gaussian mean shift it was built on. A variance shift with spread 2.0 has infinite E_Q[w], so a theoretical effective size of zero, yet only 5.9% of intervals are infinite at n = 1,000 (coverage 91.4%).

**What survives.** The old threshold, read as a sufficient condition, was not contradicted by any setting I ran. Across the 20 settings with theoretical effective size 100 or 200, the largest infinite share is 1.43% (mean shift, n = 5,000, effective size 100). The threshold is close to the edge, though: in `summary_diagnostics.csv` a mean shift of 2.0 at n = 5,000 has effective size 91.6 and 1.56% infinite. A short argument shows why it cannot be a guarantee. By Markov's inequality, Q(w > n/9) <= 9 E_Q[w] / n = 9 / ESS, taking the sum of calibration weights as about n. This ceiling held in all 44 settings with finite E_Q[w] (the observed share was at most 23% of it), but it only reaches 1.5% when the effective size is 600, and it is vacuous when E_Q[w] is infinite.

**A constructed counterexample.** Take n = 1,000 and a rare subgroup with mass 0.08 under Q and weight 1.05 n / 9; every other point shares one weight so that the mean weight under P is 1. The effective size is 98, the Markov ceiling 9.2%, and 6.9% of intervals are infinite (se 0.13, 500 repetitions, `summary_ess_counterexample.csv`). The subgroup is lost whenever the calibration set contains at most one of its (very rare) members. This is a constructed case, not something I observed in data, but it shows that the effective size, a second-moment quantity, cannot bound a tail event.

![Same effective size, different outcomes (the two mean-shift lines coincide); tail formula against observation, colours as on the left](../figures/families.png)

The tail formula of section 1, evaluated in closed form, matches the observed share in all 50 settings, with a mean absolute gap of 0.08 percentage points and a largest gap of 0.74 points. This is expected, since it follows from the definition. Its practical use is in planning: given unlabeled test inputs and a fitted ratio, the calibration size needed to keep infinite intervals at 1% is about 9 times the 99th percentile of the test weights (weights normalised to calibration mean 1). It is only as good as the fitted tail: on California at tilt 1.5, a 200-point pilot predicted 6.4% infinite intervals at n = 1,000 (6.1% observed) but 1.1% at n = 5,000 (0.07% observed).

With the true ratio, only the length of a mean shift matters, not the number of inputs. With an estimated logistic ratio, a larger dimension costs something at small n: at n = 200 the infinite share for a shift of length 1.5 is 10.3% in 5 dimensions and 16.0% in 50, against 9.6% with the true ratio (`summary_highdim.csv`, 30 repetitions).

## 5. How estimated ratios fail

**The model cannot see the shift.** When test inputs spread out symmetrically, linear logistic regression returns a nearly flat ratio. Coverage then equals split conformal: 68.6% against 68.5% at spread 2.5 (`summary_misspecified.csv`). A boosted classifier recovers 92%.

**The model is wrong only in the tail.** On California housing I resampled test blocks with probability proportional to exp(1.5 z), where z is median income in standard deviations, capped at 3. Logistic regression on raw inputs does not know about the cap; 1.7% of blocks lie beyond 3 standard deviations, some as far as 5.9 (`summary_california_income.csv`). Coverage with n = 1,000 falls to 80.3%, below the 89.4% of no weighting at all. The same classifier given the capped income covers 90.1% (`summary_california.csv`, 50 repetitions). The logistic model was nearly right almost everywhere, and still did harm, because on average the largest single calibration point held 23% of the total calibration weight (2% with the capped input).

**The model scores its own training points.** A boosted classifier fitted on calibration plus test inputs and evaluated on the same inputs separates them too well. In 20 dimensions with n = 200, every interval is infinite. Cross-fitting, so that no point is scored by a model that saw it, brings this to 4.1% with 89.8% coverage (`summary_highdim.csv`). On the variance shift at spread 2.0 (n = 1,000, 30 repetitions), cross-fitting reduces infinite intervals from 16.2% to 3.0% at about the same coverage (91.2%). That is not purely an improvement: the true ratio gives 5.7% infinite intervals in the same runs (91.9% coverage), so the cross-fitted ratio is missing part of the tail, the same limit of tree-based ratios noted in Section 9. Version 0.1 attributed the cost to noisier weights; most of it was self-scoring.

## 6. Ratio clipping

Capping the weights at a quantile of the calibration weights removes infinite intervals, and it gives up the guarantee (`summary_clipping.csv`). This differs from Wang and Goel (2026), who clip inside a fitted ratio estimator and correct the resulting bias by raising the coverage target; they do not study infinite intervals or the coverage of the points that clipping affects most. Their approach is the principled alternative to what I measured here.

| Setting | No clipping: coverage / infinite | Cap at 0.99 quantile | Coverage of the hard points at 0.99 |
| --- | --- | --- | --- |
| Mean shift 2, n = 200 | 95.2% (0.4) / 30.0% | 88.4% (0.8) / 4.0% | 77.3% |
| Mean shift 2, n = 1,000 | 92.1% (0.5) / 8.7% | 84.4% (0.4) / 0% | 44.5% |
| Variance shift 2, n = 1,000 | 92.0% (0.4) / 5.8% | 83.9% (0.3) / 0% | 28.2% |
| California, wrong tail, n = 1,000 | 80.3% (1.7) / 6.3% | 89.3% (0.5) / 0% | 93.4% |

"Hard points" are those whose interval is infinite without clipping. Where the ratio is correct, clipping turns "I do not know" into confident intervals that miss many of the hard cases (22.7% at n = 200, 55.5% and 71.8% in the two n = 1,000 rows, against a target of 10%), and the overall average hides how badly. Where the ratio tail is wrong, clipping repairs it. From inputs alone it is not obvious which case one is in.

![Coverage and infinite intervals against the clipping level](../figures/clipping.png)

## 7. Intervals that adapt to the input

Conformalized quantile regression (CQR; Romano, Patterson and Candes, 2019) calibrates the score max(lo(x) - y, y - hi(x)) around two quantile models. The weights, and therefore the infinite intervals, are the same as with absolute residuals (`summary_cqr.csv`, 50 repetitions, n = 1,000).

At synthetic shift 2.0 with weighting, both scores cover 92% to 93%. CQR's finite intervals are narrower on average (4.45 against 4.89) and it covers the noisiest inputs, |x0| > 2, better (91.9% against 89.3%). Without shift, both under-cover that group, but CQR much less (83.8% against 61.4%), although overall coverage is 90% for both.

![Coverage by group for the two scores](../figures/cqr.png)

On California the picture is mixed. With no shift, CQR improves coverage of high-income blocks (89.4% against 84.4%) with wider intervals. Under an income tilt of 1.0, weighted CQR covers 92.1% of the high-income group but 88.4% of the low group. A marginal guarantee can be met while groups differ.

## 8. A regional split: a changed relation, or a model that extrapolates?

I split California at latitude 36, trained and calibrated on one side and tested on the other (`summary_california.csv`, `summary_region_model.csv`, 50 repetitions). In my first design the prediction model used all eight inputs, including latitude and longitude, and only the ratio model left location out. Split coverage was 66.0% (south to north) and 29.4% (north to south), against 90.3% for a random split. Weighting with a ratio fitted on all inputs makes 99.8% and 99.3% of intervals infinite, because location separates the two sides almost perfectly. Weighting without location gave finite intervals and coverage of 71.2% and 32.2%.

I first read this as a price relation that differs between the regions. That reading was not supported, because a tree model trained in the south has never seen latitudes above 36 and may simply extrapolate. A reviewer raised this, and I reran the experiment with the same seeds and splits but with the prediction model fitted without location:

| Direction | Model | Split | Weighted without location | Median absolute error |
| --- | --- | --- | --- | --- |
| South to north | with location | 66.0% (0.6) | 71.2% (0.8) | 0.53 |
| South to north | without location | 87.3% (0.2) | 89.8% (0.4) | 0.43 |
| North to south | with location | 29.4% (0.3) | 32.2% (1.0) | 1.00 |
| North to south | without location | 88.7% (0.2) | 86.8% (1.1) | 0.37 |

Standard errors in brackets; errors in units of $100,000. Most of the failure disappears when the model cannot use location, so it was mainly extrapolation, not a changed relation. What is left is small and mixed: to the north, split is 2.7 points under target and weighting closes it (89.8%); to the south, split is 1.3 points under and weighting is 3.2 points under (se 1.1). I cannot say from these runs whether that remainder is a changed relation, a missing location input or noise. What the experiment does show is that a model failing outside its training region produces undercoverage that looks like a changed relation, that weighting cannot repair it (location has no overlap), and that the weighted intervals gave no warning. I have not measured a changed input-outcome relation on real data.

## 9. A pre-flight check

`diagnostics.py` uses inputs only and reports whether a shift is detectable, whether a linear ratio is enough, the predicted share of infinite intervals, the calibration size needed to reduce it to 1%, and whether one calibration point dominates.

It also estimates the effective sample size. Version 0.1 applied Kish's formula to the calibration weights and blamed its optimism on classifiers flattening extreme ratios. That was wrong: the optimism appears with the true ratio too, because a finite calibration sample rarely contains the large weights. Estimating n * mean_cal(w) / mean_test(w) instead uses the test inputs, which do contain them. At mean shift 2.0 and n = 1,000 the theoretical value is 18, the median Kish estimate is 48 and the median test-side estimate is 20 (`summary_diagnostics.csv`, true ratio).

The check has a clear blind spot. For the variance shift with spread 2.0 and n = 5,000, it predicts 0.01% infinite intervals while the true ratio gives 3.1%. Tree-based ratios are bounded and cannot extrapolate the tail.

## 10. Limits

- All theory-matched comparisons use Gaussian inputs. The families were chosen by me; others may behave differently.
- The controlled real-data shifts are resampling from a finite pool, so the "true" ratio is exact only in the limit of a large pool. This matters most for the diabetes data (about 110 pool patients).
- California housing has no dates, so no time split was tested. The geographic split turned out to test model extrapolation (Section 8), so a real changed relation has not been measured here.
- Coverage is marginal. Group results are reported only for the CQR comparison.
- Literature check: I read Ying et al. (2024, version 1) and Wang and Goel (2026) only in part and not in their later versions or appendices in full. Check the equation references before relying on them.
- Weighted conformal's guarantee assumes a known ratio. With an estimated ratio, coverage can be lower by an amount that depends on the ratio error (Lei and Candes, 2021). I did not evaluate that bound.
- Clipping was tried only at calibration quantiles. Other clipping or smoothing rules may do better.
- The cross-fitted classifier uses one fixed set of settings (depth 3, 100 iterations); I did not tune it.
- Standard errors are in the CSV files and in most tables above. Differences of a few tenths of a percentage point should not be read as real. Two coverages for one setting (93.1% in Section 3, 95.2% in Section 6) differ by noise (Section 3).
- The effective-size counterexample in Section 4 is constructed, not observed.

## 11. What I would do next

Test a dataset with real dates; detect a change in y given x using a small labeled test sample (the regional test in Section 8 needs a design in which the model cannot extrapolate); and compare ratio estimators that are fitted for tail accuracy, not classification accuracy.

## Reproducibility

Python 3.12 with the versions in `requirements.txt`. Each `src/experiment_*.py` file writes one CSV of every repetition to `results/raw/` and one of cell means to `results/summary/`, and figures to `figures/`. The code was written largely with an AI coding assistant (Claude); I am responsible for the claims.

## References

- Ying, M., Guo, W., Khamaru, K. and Hung, Y. (2024). Informativeness of weighted conformal prediction. arXiv:2405.06479.
- Wang, J. and Goel, S. (2026). Weight clipping for robust conformal inference under unbounded covariate shifts. arXiv:2605.02072.
- Lei, L. and Candes, E. J. (2021). Conformal inference of counterfactuals and individual treatment effects. Journal of the Royal Statistical Society, Series B, 83(5).
- Romano, Y., Patterson, E. and Candes, E. J. (2019). Conformalized quantile regression. Advances in Neural Information Processing Systems 32.
- Tibshirani, R. J., Barber, R. F., Candes, E. J. and Ramdas, A. (2019). Conformal prediction under covariate shift. Advances in Neural Information Processing Systems 32.
