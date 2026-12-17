"""
How good are the pre-flight estimates in diagnostics.py?

Compares, with the true ratio and with the report's fitted ratio:
    Kish effective size on calibration weights (version 0.1)
    n * mean_cal(w) / mean_test(w)
    predicted share of infinite intervals
against the theoretical effective size and the share obtained with the true
ratio.

Run:  python experiment_diagnostics.py     (a few minutes)
Out:  results/raw, results/summary, figures: results_diagnostics.csv, summary_diagnostics.csv
"""

import numpy as np

from diagnostics import (effective_sample_size, effective_sample_size_from_test,
                         infinite_share, shift_report)
from experiment import FIGURES, RAW, SUMMARY
from experiment import DIM
from experiment_families import draw_test, ratio, write_csv

REPS = 50
CASES = [("mean1d", 1.0), ("mean1d", 2.0), ("variance", 1.3), ("variance", 2.0)]
CAL_SIZES = [200, 1000, 5000]


def theory_fraction(family, a):
    """n_eff / n = 1 / E_test[w]."""
    if family == "mean1d":
        return float(np.exp(-a * a))
    return float(a * np.sqrt(2 - a * a)) if a * a < 2 else 0.0


def main():
    rows = []
    for family, a in CASES:
        for n in CAL_SIZES:
            for rep in range(REPS):
                rng = np.random.default_rng([61, int(10 * a), n, rep])
                x_ca = rng.standard_normal((n, DIM))
                x_te = draw_test(family, a, n, rng)
                w_ca, w_te = ratio(family, a, x_ca), ratio(family, a, x_te)
                report = shift_report(x_ca, x_te, seed=rep)
                rows.append(dict(
                    family=family, param=a, n_cal=n, rep=rep,
                    ess_theory=n * theory_fraction(family, a),
                    kish_true=effective_sample_size(w_ca),
                    test_side_true=effective_sample_size_from_test(w_ca, w_te),
                    kish_fitted=report["effective_sample_size_kish"],
                    test_side_fitted=report["effective_sample_size"],
                    inf_true=infinite_share(w_ca, w_te),
                    inf_fitted=report["predicted_infinite_share"]))
            print(f"{family} {a} n={n} done")
    write_csv(RAW / "results_diagnostics.csv", rows)

    summary = []
    for family, a in CASES:
        for n in CAL_SIZES:
            r = [v for v in rows if (v["family"], v["param"], v["n_cal"]) == (family, a, n)]
            out = dict(family=family, param=a, n_cal=n)
            for key in ["ess_theory", "kish_true", "test_side_true", "kish_fitted",
                        "test_side_fitted"]:
                out[key] = round(float(np.median([v[key] for v in r])), 1)
            for key in ["inf_true", "inf_fitted"]:
                out[key] = round(float(np.mean([v[key] for v in r])), 4)
            summary.append(out)
    write_csv(SUMMARY / "summary_diagnostics.csv", summary)
    for s in summary:
        print(*s.values())


if __name__ == "__main__":
    main()
