"""
Why did mean shift 2, n = 200 show 93.1% in one table and 95.2% in another?
Same data-generating process, two sampling paths (the one in experiment.py and the
one in experiment_clipping.py), true and logistic ratio, 400 repetitions each.
If all four cells agree, the earlier gap was noise.

Run:  python experiment_noise_check.py   (about 8 minutes)
Out:  results/raw/results_noise_check.csv, results/summary/summary_noise_check.csv
"""

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from experiment import RAW, SUMMARY
from experiment import (ALPHA, DIM, N_TRAIN, N_TEST, sample, oracle_ratio, estimated_ratio,
                        weighted_quantiles)
from experiment_families import draw_test, outcome, ratio, write_csv

N, SHIFT, REPS = 200, 2.0, 400


def main():
    rows = []
    for rep in range(REPS):
        rng = np.random.default_rng([901, rep])                      # path A: experiment.py
        x_tr, y_tr = sample(N_TRAIN, 0.0, rng)
        x_ca, y_ca = sample(N, 0.0, rng)
        m = HistGradientBoostingRegressor(max_iter=200, random_state=rep).fit(x_tr, y_tr)
        s = np.abs(y_ca - m.predict(x_ca))
        x_te, y_te = sample(N_TEST, SHIFT, rng)
        err = np.abs(y_te - m.predict(x_te))
        cells = [("A_true", oracle_ratio(x_ca, SHIFT), oracle_ratio(x_te, SHIFT)),
                 ("A_logistic", estimated_ratio(x_ca, x_te, x_ca), estimated_ratio(x_ca, x_te, x_te))]
        errs = {"A": (s, err)}
        rng = np.random.default_rng([902, rep])                      # path B: experiment_clipping.py
        x_tr = rng.standard_normal((N_TRAIN, DIM))
        m = HistGradientBoostingRegressor(max_iter=200, random_state=rep).fit(x_tr, outcome(x_tr, rng))
        x_ca = rng.standard_normal((N, DIM))
        s_b = np.abs(outcome(x_ca, rng) - m.predict(x_ca))
        x_te = draw_test("mean1d", SHIFT, N_TEST, rng)
        err_b = np.abs(outcome(x_te, rng) - m.predict(x_te))
        errs["B"] = (s_b, err_b)
        cells += [("B_true", ratio("mean1d", SHIFT, x_ca), ratio("mean1d", SHIFT, x_te)),
                  ("B_logistic", estimated_ratio(x_ca, x_te, x_ca), estimated_ratio(x_ca, x_te, x_te))]
        for name, wc, wt in cells:
            sc, er = errs[name[0]]
            q = weighted_quantiles(sc, wc, wt, ALPHA)
            rows.append(dict(path_ratio=name, rep=rep, coverage=float(np.mean(er <= q)),
                             frac_inf=float(np.mean(~np.isfinite(q)))))
    write_csv(RAW / "results_noise_check.csv", rows)
    summary = []
    for name in ("A_true", "A_logistic", "B_true", "B_logistic"):
        r = [v for v in rows if v["path_ratio"] == name]
        c = np.array([v["coverage"] for v in r])
        summary.append(dict(path_ratio=name, reps=len(r), coverage=round(float(c.mean()), 4),
                            coverage_se=round(float(c.std(ddof=1) / np.sqrt(len(c))), 4),
                            frac_inf=round(float(np.mean([v["frac_inf"] for v in r])), 4)))
    write_csv(SUMMARY / "summary_noise_check.csv", summary)
    for s in summary:
        print(*s.values(), sep=" | ")


if __name__ == "__main__":
    main()
