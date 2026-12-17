"""
Mean shift in several dimensions, with estimated ratios.

With the TRUE ratio only the length of the mean shift matters, not the number
of inputs. An estimated ratio has to find the shift direction among d inputs,
so here the same shift (length 1.5, spread over all d inputs) is repeated for
d = 5, 20 and 50 with a logistic ratio and two boosted-tree ratios: scored on
their own training points (as in experiment_misspecified.py) and cross-fitted.

Run:  python experiment_highdim.py     (a few minutes)
Out:  results/raw, results/summary, figures: results_highdim.csv, summary_highdim.csv
"""

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from experiment import FIGURES, RAW, SUMMARY
from experiment import ALPHA, N_TRAIN, estimated_ratio, split_quantile, weighted_quantiles
from experiment_families import outcome, write_csv
from experiment_misspecified import boosted_ratio, crossfit_boosted_ratio

DIMS = [5, 20, 50]
CAL_SIZES = [200, 1000]
SHIFT = 1.5
REPS = 30
N_TEST = 1000


def main():
    rows = []
    for d in DIMS:
        mu = np.full(d, SHIFT / np.sqrt(d))
        for n in CAL_SIZES:
            for rep in range(REPS):
                rng = np.random.default_rng([21, d, n, rep])
                x_tr = rng.standard_normal((N_TRAIN, d))
                x_ca = rng.standard_normal((n, d))
                x_te = rng.standard_normal((N_TEST, d)) + mu
                model = HistGradientBoostingRegressor(max_iter=200, random_state=rep)
                model.fit(x_tr, outcome(x_tr, rng))
                s = np.abs(outcome(x_ca, rng) - model.predict(x_ca))
                err = np.abs(outcome(x_te, rng) - model.predict(x_te))
                weights = {
                    "split": None,
                    "weighted_oracle": (np.exp(x_ca @ mu - 0.5 * mu @ mu),
                                        np.exp(x_te @ mu - 0.5 * mu @ mu)),
                    "weighted_logistic": (estimated_ratio(x_ca, x_te, x_ca),
                                          estimated_ratio(x_ca, x_te, x_te)),
                    "weighted_boosted": (boosted_ratio(x_ca, x_te, x_ca),
                                         boosted_ratio(x_ca, x_te, x_te)),
                    "weighted_boosted_crossfit": crossfit_boosted_ratio(x_ca, x_te, rep),
                }
                for method, w in weights.items():
                    q = (np.full(N_TEST, split_quantile(s, ALPHA)) if w is None
                         else weighted_quantiles(s, w[0], w[1], ALPHA))
                    rows.append(dict(dim=d, n_cal=n, rep=rep, method=method,
                                     coverage=float(np.mean(err <= q)),
                                     frac_inf=float(np.mean(~np.isfinite(q)))))
            print(f"d={d} n={n} done")
    write_csv(RAW / "results_highdim.csv", rows)

    summary = []
    for d in DIMS:
        for n in CAL_SIZES:
            for method in ["split", "weighted_oracle", "weighted_logistic",
                           "weighted_boosted", "weighted_boosted_crossfit"]:
                r = [x for x in rows if x["dim"] == d and x["n_cal"] == n and x["method"] == method]
                cov = np.array([x["coverage"] for x in r])
                summary.append(dict(
                    dim=d, n_cal=n, method=method, coverage=round(float(cov.mean()), 4),
                    coverage_se=round(float(cov.std(ddof=1) / np.sqrt(len(cov))), 4),
                    frac_inf=round(float(np.mean([x["frac_inf"] for x in r])), 4)))
    write_csv(SUMMARY / "summary_highdim.csv", summary)
    for s in summary:
        print(*s.values())


if __name__ == "__main__":
    main()
