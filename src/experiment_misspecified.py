"""
Follow-up: what if the density-ratio model is wrong?

In experiment.py the shift moves the mean of the inputs, and logistic
regression on the raw inputs is exactly the right ratio model. Here the test
inputs instead become more spread out along the first coordinate (a variance
shift). The true ratio then depends on x0 squared, which a linear logistic
model cannot represent.

Methods compared:
    split                  standard split conformal
    weighted_oracle        weighted conformal with the true ratio
    weighted_logistic      ratio from linear logistic regression (misspecified)
    weighted_boosted       ratio from a gradient boosted classifier (flexible)

Run:  python experiment_misspecified.py
Out:  results/raw, results/summary, figures: summary_misspecified.csv, coverage_misspecified.png
"""

import csv

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from experiment import FIGURES, RAW, SUMMARY
from experiment import (ALPHA, DIM, N_TEST, N_TRAIN, estimated_ratio,
                        split_quantile, true_function, weighted_quantiles)

SCALES = [1.0, 1.5, 2.0, 2.5]     # standard deviation of x0 at test time
N_CAL = 1000
REPS = 30


def sample(n, scale, rng):
    x = rng.standard_normal((n, DIM))
    x[:, 0] *= scale
    noise_sd = 0.3 + 0.4 * np.abs(x[:, 0])
    return x, true_function(x) + noise_sd * rng.standard_normal(n)


def oracle_ratio(x, scale):
    z = x[:, 0]
    return (1 / scale) * np.exp(0.5 * z ** 2 * (1 - 1 / scale ** 2))


def boosted_ratio(x_cal, x_test, x_eval):
    x = np.vstack([x_cal, x_test])
    label = np.r_[np.zeros(len(x_cal)), np.ones(len(x_test))]
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                         random_state=0).fit(x, label)
    p = np.clip(clf.predict_proba(x_eval)[:, 1], 1e-3, 1 - 1e-3)
    return p / (1 - p) * (len(x_cal) / len(x_test))


def crossfit_boosted_ratio(x_cal, x_test, seed):
    """Boosted ratio where no point is scored by a model that trained on it."""
    x = np.vstack([x_cal, x_test])
    label = np.r_[np.zeros(len(x_cal)), np.ones(len(x_test))]
    clf = HistGradientBoostingClassifier(max_iter=100, max_depth=3, random_state=0)
    folds = StratifiedKFold(5, shuffle=True, random_state=seed)
    p = cross_val_predict(clf, x, label, cv=folds, method="predict_proba")[:, 1]
    p = np.clip(p, 1e-6, 1 - 1e-6)
    w = p / (1 - p) * (len(x_cal) / len(x_test))
    return w[: len(x_cal)], w[len(x_cal):]


def main():
    out, reps = [], []
    for scale in SCALES:
        cov = {m: [] for m in ["split", "weighted_oracle", "weighted_logistic", "weighted_boosted",
                                "weighted_boosted_crossfit"]}
        inf = {m: [] for m in cov}
        for rep in range(REPS):
            rng = np.random.default_rng(7000 + rep)
            x_tr, y_tr = sample(N_TRAIN, 1.0, rng)
            x_cal, y_cal = sample(N_CAL, 1.0, rng)
            x_te, y_te = sample(N_TEST, scale, rng)
            model = HistGradientBoostingRegressor(max_iter=200, random_state=rep).fit(x_tr, y_tr)
            scores = np.abs(y_cal - model.predict(x_cal))
            err = np.abs(y_te - model.predict(x_te))

            q = split_quantile(scores, ALPHA)
            cov["split"].append(np.mean(err <= q)); inf["split"].append(0.0)
            for name, wc, wt in [
                ("weighted_oracle", oracle_ratio(x_cal, scale), oracle_ratio(x_te, scale)),
                ("weighted_logistic", estimated_ratio(x_cal, x_te, x_cal), estimated_ratio(x_cal, x_te, x_te)),
                ("weighted_boosted", boosted_ratio(x_cal, x_te, x_cal), boosted_ratio(x_cal, x_te, x_te)),
                ("weighted_boosted_crossfit", *crossfit_boosted_ratio(x_cal, x_te, rep)),
            ]:
                q = weighted_quantiles(scores, wc, wt, ALPHA)
                cov[name].append(np.mean(err <= q))
                inf[name].append(np.mean(np.isinf(q)))
            for m in cov:
                reps.append(dict(test_sd_x0=scale, rep=rep, method=m,
                                 coverage=float(cov[m][-1]), share_infinite=float(inf[m][-1])))
        for m in cov:
            c = np.array(cov[m])
            out.append((scale, m, c.mean(), c.std() / np.sqrt(len(c)), np.mean(inf[m])))
        print(f"scale {scale} done")

    with open(RAW / "results_misspecified.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(reps[0]))
        w.writeheader()
        w.writerows(reps)

    with open(SUMMARY / "summary_misspecified.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["test_sd_x0", "method", "mean_coverage", "se_coverage", "share_infinite"])
        for r in out:
            wr.writerow([r[0], r[1], f"{r[2]:.4f}", f"{r[3]:.4f}", f"{r[4]:.3f}"])

    labels = {"split": "Split conformal", "weighted_oracle": "Weighted (true ratio)",
              "weighted_logistic": "Weighted (linear logistic ratio)",
              "weighted_boosted": "Weighted (boosted classifier ratio)",
              "weighted_boosted_crossfit": "Weighted (boosted, cross-fitted)"}
    colors = {"split": "#c0392b", "weighted_oracle": "#2471a3",
              "weighted_logistic": "#d68910", "weighted_boosted": "#229954",
              "weighted_boosted_crossfit": "#7d3c98"}
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m in labels:
        pts = [r for r in out if r[1] == m]
        ax.errorbar([p[0] for p in pts], [p[2] for p in pts], yerr=[1.96 * p[3] for p in pts],
                    marker="o", capsize=3, color=colors[m], label=labels[m])
    ax.axhline(1 - ALPHA, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("Test spread of the first input (training spread = 1)")
    ax.set_ylabel("Test coverage")
    ax.set_title("Variance shift: when the ratio model is misspecified")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIGURES / "coverage_misspecified.png", dpi=150)

    print("scale method                 coverage  infinite%")
    for r in out:
        print(f"{r[0]:4.1f}  {r[1]:22s} {r[2]:.3f}     {100 * r[4]:.1f}")


if __name__ == "__main__":
    main()
