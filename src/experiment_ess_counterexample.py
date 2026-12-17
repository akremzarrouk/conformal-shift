"""
A constructed case where the effective sample size is about 100 and the infinite
share is still large (the v0.1 rule of thumb fails as a sufficient condition).

Two weight values only. n = 1000, alpha = 0.1. A rare subgroup has mass 0.08
under Q and weight W = 1.05 * n / 9; every other point shares one weight so that
the mean weight under P is 1.
    effective size  n / E_Q[w]   (the v0.1 quantity)
    Markov ceiling  P_Q(w > n * alpha / (1 - alpha)) <= E_Q[w] / (n * alpha / (1 - alpha)) = 9 / ESS
The ceiling also holds in every row of summary_families.csv with finite E_Q[w].

Run:  python experiment_ess_counterexample.py   (about 1 minute)
Out:  results/raw/results_ess_counterexample.csv, results/summary/summary_ess_counterexample.csv
"""

import csv

import numpy as np

from experiment import RAW, SUMMARY
from experiment import ALPHA, weighted_quantiles
from experiment_families import write_csv

N, MASS_Q, REPS, N_TEST = 1000, 0.08, 500, 1000


def main():
    t = N * ALPHA / (1 - ALPHA)
    big = 1.05 * N / 9
    p = MASS_Q / big
    small = (1 - MASS_Q) / (1 - p)
    e_q = MASS_Q * big + (1 - MASS_Q) * small
    rows = []
    for rep in range(REPS):
        r = np.random.default_rng([61, rep])
        k = r.binomial(N, p)
        w_cal = np.r_[np.full(k, big), np.full(N - k, small)]
        w_te = np.where(r.random(N_TEST) < MASS_Q, big, small)
        q = weighted_quantiles(r.random(N), w_cal, w_te, ALPHA)
        rows.append(dict(rep=rep, subgroup_points_in_calibration=int(k),
                         frac_inf=float(np.mean(~np.isfinite(q)))))
    write_csv(RAW / "results_ess_counterexample.csv", rows)
    f = np.array([v["frac_inf"] for v in rows])

    fam = list(csv.DictReader(open(SUMMARY / "summary_families.csv")))
    finite_ess = [v for v in fam if float(v["ess_theory"]) > 0]
    ratios = [float(v["frac_inf"]) / (9 / float(v["ess_theory"])) for v in finite_ess]
    summary = [dict(
        weight_big=round(big, 2), weight_small=round(small, 4), mass_big_under_P=round(p, 6),
        effective_size=round(N / e_q, 1), markov_ceiling=round(9 * e_q / N, 4),
        frac_inf_mean=round(float(f.mean()), 4),
        frac_inf_se=round(float(f.std(ddof=1) / np.sqrt(len(f))), 4),
        families_rows_checked=len(finite_ess),
        families_rows_above_ceiling=int(sum(r > 1 for r in ratios)),
        families_max_share_of_ceiling=round(max(ratios), 3),
        ess_needed_for_ceiling_1_5pct=round(9 / 0.015))]
    write_csv(SUMMARY / "summary_ess_counterexample.csv", summary)
    print(summary[0])


if __name__ == "__main__":
    main()
