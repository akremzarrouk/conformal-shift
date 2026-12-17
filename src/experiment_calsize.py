"""
How many calibration points does a shift require?

Same synthetic setup as experiment.py (mean shift along the first input),
weighted conformal with the true ratio. For each shift we grow the
calibration set and record the share of test points that get an infinite
(useless) interval, plus coverage.

Run:  python experiment_calsize.py   (about 1 minute)
"""

import csv

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor

from experiment import FIGURES, RAW, SUMMARY
from experiment import (ALPHA, N_TEST, N_TRAIN, oracle_ratio, sample,
                        weighted_quantiles)

SHIFTS = [1.0, 1.5, 2.0]
CAL_SIZES = [100, 200, 500, 1000, 2000, 5000]
REPS = 20


def main():
    reps = []
    rng = np.random.default_rng(7)
    out = []
    for shift in SHIFTS:
        for n_cal in CAL_SIZES:
            covs, infs = [], []
            for _ in range(REPS):
                x_tr, y_tr = sample(N_TRAIN, 0.0, rng)
                x_ca, y_ca = sample(n_cal, 0.0, rng)
                x_te, y_te = sample(N_TEST, shift, rng)
                model = HistGradientBoostingRegressor(max_iter=200).fit(x_tr, y_tr)
                s = np.abs(y_ca - model.predict(x_ca))
                q = weighted_quantiles(s, oracle_ratio(x_ca, shift),
                                       oracle_ratio(x_te, shift), ALPHA)
                err = np.abs(y_te - model.predict(x_te))
                reps.append(dict(shift=shift, n_cal=n_cal, rep=len(covs),
                                 coverage=float(np.mean(err <= q)),
                                 frac_inf=float(np.mean(~np.isfinite(q)))))
                covs.append(np.mean(err <= q))
                infs.append(np.mean(~np.isfinite(q)))
            row = dict(shift=shift, n_cal=n_cal,
                       coverage=round(float(np.mean(covs)), 3),
                       frac_inf=round(float(np.mean(infs)), 3))
            print(row)
            out.append(row)

    with open(RAW / "results_calsize.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(reps[0]))
        w.writeheader()
        w.writerows(reps)

    with open(SUMMARY / "summary_calsize.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for shift, colour in zip(SHIFTS, ["#2471a3", "#d68910", "#c0392b"]):
        r = [x for x in out if x["shift"] == shift]
        ax.plot([x["n_cal"] for x in r], [100 * x["frac_inf"] for x in r],
                marker="o", color=colour, label=f"shift {shift}")
    ax.set_xscale("log")
    ax.set_xlabel("Calibration set size (log scale)")
    ax.set_ylabel("Test points with an infinite interval (%)")
    ax.set_title("Weighted conformal: how much calibration data a shift needs")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "calsize.png", dpi=150)


if __name__ == "__main__":
    main()
