"""
Split conformal vs weighted conformal prediction under covariate shift.

A small, reproducible first version of the conformal prediction project.

Question: when the test inputs drift away from the training inputs, does
standard split conformal still give the promised 90% coverage, and how much
does weighted conformal prediction (Tibshirani, Barber, Candes and Ramdas,
2019) recover, with the true likelihood ratio and with an estimated one?

Factorial design:
    shift magnitude  : 0.0, 0.5, 1.0, 1.5, 2.0   (mean shift of test inputs)
    calibration size : 200, 1000
    method           : split, weighted (oracle ratio), weighted (estimated ratio)
    repetitions      : 50 per cell

Metrics: empirical coverage on the test set and mean interval width.

Run:  python experiment.py
Out:  results/raw, results/summary, figures: results.csv, summary.csv, coverage_width.png
"""

import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW, SUMMARY, FIGURES = (ROOT / "results" / "raw", ROOT / "results" / "summary", ROOT / "figures")
for _folder in (RAW, SUMMARY, FIGURES):
    _folder.mkdir(parents=True, exist_ok=True)

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

ALPHA = 0.10              # target miscoverage, so 90% intervals
DIM = 5                   # input dimension
N_TRAIN = 2000            # points used to fit the model
N_TEST = 1000             # test points per cell
SHIFTS = [0.0, 0.5, 1.0, 1.5, 2.0]
CAL_SIZES = [200, 1000]
REPS = 50
SHIFT_DIR = np.zeros(DIM)
SHIFT_DIR[0] = 1.0        # inputs drift along the first coordinate


def true_function(x):
    return 2.0 * np.sin(x[:, 0]) + 0.5 * x[:, 1] - 0.3 * x[:, 2] ** 2


def sample(n, shift, rng):
    x = rng.standard_normal((n, DIM)) + shift * SHIFT_DIR
    # noise grows with |x0|, so the shifted region is harder to predict
    noise_sd = 0.3 + 0.4 * np.abs(x[:, 0])
    y = true_function(x) + noise_sd * rng.standard_normal(n)
    return x, y


def oracle_ratio(x, shift):
    """Density ratio N(shift*e1, I) / N(0, I) evaluated at x."""
    mu = shift * SHIFT_DIR
    return np.exp(x @ mu - 0.5 * mu @ mu)


def estimated_ratio(x_cal, x_test, x_eval):
    """Estimate p_test / p_cal with a probabilistic classifier."""
    x = np.vstack([x_cal, x_test])
    label = np.r_[np.zeros(len(x_cal)), np.ones(len(x_test))]
    clf = LogisticRegression(max_iter=1000).fit(x, label)
    p = np.clip(clf.predict_proba(x_eval)[:, 1], 1e-6, 1 - 1e-6)
    return p / (1 - p) * (len(x_cal) / len(x_test))


def split_quantile(scores, alpha):
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return np.inf
    return np.sort(scores)[k - 1]


def weighted_quantiles(scores, w_cal, w_test, alpha):
    """
    Weighted conformal quantile for every test point at once.

    For test point j the calibration point i gets probability
    w_cal[i] / (sum(w_cal) + w_test[j]) and the test point itself gets the
    rest, placed at +infinity. The quantile is the smallest calibration score
    whose cumulative probability reaches 1 - alpha.
    """
    order = np.argsort(scores)
    s_sorted = scores[order]
    cum_w = np.cumsum(w_cal[order])                      # shape (n_cal,)
    total = cum_w[-1] + w_test                           # shape (n_test,)
    # cumulative probability matrix (n_test, n_cal)
    cum_p = cum_w[None, :] / total[:, None]
    reached = cum_p >= (1 - alpha)
    has = reached.any(axis=1)
    idx = np.argmax(reached, axis=1)
    q = np.where(has, s_sorted[idx], np.inf)
    return q


def finite_median(widths):
    finite = widths[np.isfinite(widths)]
    return np.median(finite) if finite.size else np.inf


def run():
    rows = []
    t0 = time.time()
    for n_cal in CAL_SIZES:
        for rep in range(REPS):
            rng = np.random.default_rng(1000 * n_cal + rep)
            x_tr, y_tr = sample(N_TRAIN, 0.0, rng)
            x_cal, y_cal = sample(n_cal, 0.0, rng)
            model = HistGradientBoostingRegressor(max_iter=200, random_state=rep)
            model.fit(x_tr, y_tr)
            scores = np.abs(y_cal - model.predict(x_cal))

            for shift in SHIFTS:
                x_te, y_te = sample(N_TEST, shift, rng)
                pred = model.predict(x_te)
                err = np.abs(y_te - pred)

                # 1. split conformal
                q = split_quantile(scores, ALPHA)
                rows.append((shift, n_cal, rep, "split",
                             np.mean(err <= q), 2 * q, float(np.isinf(q))))

                # 2. weighted conformal, true likelihood ratio
                q = weighted_quantiles(scores, oracle_ratio(x_cal, shift),
                                       oracle_ratio(x_te, shift), ALPHA)
                rows.append((shift, n_cal, rep, "weighted_oracle",
                             np.mean(err <= q), finite_median(2 * q),
                             np.mean(np.isinf(q))))

                # 3. weighted conformal, estimated likelihood ratio
                #    (uses unlabeled test inputs only, never test labels)
                w_c = estimated_ratio(x_cal, x_te, x_cal)
                w_t = estimated_ratio(x_cal, x_te, x_te)
                q = weighted_quantiles(scores, w_c, w_t, ALPHA)
                rows.append((shift, n_cal, rep, "weighted_estimated",
                             np.mean(err <= q), finite_median(2 * q),
                             np.mean(np.isinf(q))))
        print(f"n_cal={n_cal} done in {time.time() - t0:.1f}s")
    return rows


def summarise(rows):
    import csv

    with open(RAW / "results.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["shift", "n_cal", "rep", "method", "coverage", "width", "share_infinite"])
        wr.writerows(rows)

    data = np.array([(r[0], r[1], r[4], r[5], r[6]) for r in rows])
    methods = np.array([r[3] for r in rows])
    summary = []
    for n_cal in CAL_SIZES:
        for m in ["split", "weighted_oracle", "weighted_estimated"]:
            for shift in SHIFTS:
                sel = (data[:, 0] == shift) & (data[:, 1] == n_cal) & (methods == m)
                cov = data[sel, 2]
                wid = data[sel, 3]
                inf_share = data[sel, 4]
                finite = np.isfinite(wid)
                summary.append((shift, n_cal, m, cov.mean(), cov.std() / np.sqrt(len(cov)),
                                np.median(wid[finite]) if finite.any() else np.inf,
                                inf_share.mean()))
    with open(SUMMARY / "summary.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["shift", "n_cal", "method", "mean_coverage", "se_coverage",
                     "median_width", "share_infinite_width"])
        for s in summary:
            wr.writerow([s[0], s[1], s[2], f"{s[3]:.4f}", f"{s[4]:.4f}",
                         f"{s[5]:.3f}", f"{s[6]:.3f}"])
    return summary


def plot(summary):
    labels = {"split": "Split conformal",
              "weighted_oracle": "Weighted (true ratio)",
              "weighted_estimated": "Weighted (estimated ratio)"}
    colors = {"split": "#c0392b", "weighted_oracle": "#2471a3",
              "weighted_estimated": "#229954"}
    fig, axes = plt.subplots(3, 2, figsize=(10, 9.5), sharex=True)
    for col, n_cal in enumerate(CAL_SIZES):
        for m in labels:
            pts = [s for s in summary if s[1] == n_cal and s[2] == m]
            xs = [p[0] for p in pts]
            axes[0, col].errorbar(xs, [p[3] for p in pts],
                                  yerr=[1.96 * p[4] for p in pts],
                                  marker="o", capsize=3, color=colors[m], label=labels[m])
            axes[1, col].plot(xs, [p[5] for p in pts], marker="o", color=colors[m])
            axes[2, col].plot(xs, [100 * p[6] for p in pts], marker="o", color=colors[m])
        axes[0, col].axhline(1 - ALPHA, color="black", linestyle="--", linewidth=1)
        axes[0, col].set_title(f"Calibration size {n_cal}")
        axes[0, col].set_ylabel("Test coverage")
        axes[1, col].set_ylabel("Median width (finite intervals)")
        axes[2, col].set_ylabel("Infinite intervals (%)")
        axes[2, col].set_xlabel("Shift of test inputs (standard deviations)")
    axes[0, 0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Conformal prediction under covariate shift (target coverage 90%)")
    fig.tight_layout()
    fig.savefig(FIGURES / "coverage_width.png", dpi=150)


if __name__ == "__main__":
    rows = run()
    summary = summarise(rows)
    plot(summary)
    print("shift n_cal method               coverage  width  infinite%")
    for s in summary:
        print(f"{s[0]:4.1f} {s[1]:5d} {s[2]:20s} {s[3]:.3f}    {s[5]:.2f}   {100 * s[6]:.1f}")
