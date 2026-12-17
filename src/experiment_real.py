"""
Real-data check: the diabetes dataset bundled with scikit-learn (442 patients,
10 measurements, target = disease progression after one year).

Shift: the test patients are drawn from a held-out pool with probability
proportional to exp(beta * bmi), where bmi is standardised. Heavier patients
become over-represented, as when a model built at one clinic is used at
another. Because we control the sampling, the true density ratio is known up
to a constant: w(x) = exp(beta * bmi). The constant cancels in weighted
conformal, so the oracle method is exact.

Each repetition: random split into train (50%), calibration (25%) and pool
(25%); a ridge model is fitted on train; 300 test patients are resampled from
the pool with the shifted probabilities.

Run:  python experiment_real.py   (under a minute)
"""

import csv

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LogisticRegression, RidgeCV

from experiment import FIGURES, RAW, SUMMARY
from experiment import split_quantile, weighted_quantiles, finite_median

ALPHA = 0.1
BETAS = [0.0, 0.5, 1.0, 1.5, 2.0]
REPS = 200
N_TEST = 300
BMI = 2  # column index of body mass index


def logistic_ratio(x_cal, x_pool_test, x_eval):
    x = np.vstack([x_cal, x_pool_test])
    label = np.r_[np.zeros(len(x_cal)), np.ones(len(x_pool_test))]
    clf = LogisticRegression(max_iter=1000).fit(x, label)
    p = np.clip(clf.predict_proba(x_eval)[:, 1], 1e-6, 1 - 1e-6)
    return p / (1 - p)


def main():
    data = load_diabetes()
    X = (data.data - data.data.mean(0)) / data.data.std(0)
    y = data.target
    n = len(y)
    rng = np.random.default_rng(2027)
    rows = []
    for beta in BETAS:
        for rep in range(REPS):
            perm = rng.permutation(n)
            tr, ca, po = perm[: n // 2], perm[n // 2: 3 * n // 4], perm[3 * n // 4:]
            model = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(X[tr], y[tr])
            p = np.exp(beta * X[po, BMI])
            te = rng.choice(po, size=N_TEST, replace=True, p=p / p.sum())
            s_cal = np.abs(y[ca] - model.predict(X[ca]))
            err = np.abs(y[te] - model.predict(X[te]))

            q_split = np.full(N_TEST, split_quantile(s_cal, ALPHA))
            q_oracle = weighted_quantiles(s_cal, np.exp(beta * X[ca, BMI]),
                                          np.exp(beta * X[te, BMI]), ALPHA)
            # estimated ratio: classifier sees calibration vs test inputs only
            w_c = logistic_ratio(X[ca], X[te], X[ca])
            w_t = logistic_ratio(X[ca], X[te], X[te])
            q_est = weighted_quantiles(s_cal, w_c, w_t, ALPHA)

            for name, q in [("split", q_split), ("weighted_oracle", q_oracle),
                            ("weighted_logistic", q_est)]:
                rows.append(dict(beta=beta, rep=rep, method=name,
                                 coverage=float(np.mean(err <= q)),
                                 width=float(finite_median(2 * q)),
                                 frac_inf=float(np.mean(~np.isfinite(q)))))

    summary = []
    for beta in BETAS:
        for name in ["split", "weighted_oracle", "weighted_logistic"]:
            r = [x for x in rows if x["beta"] == beta and x["method"] == name]
            cov = np.array([x["coverage"] for x in r])
            wid = np.array([x["width"] for x in r])
            summary.append(dict(beta=beta, method=name,
                                coverage=round(cov.mean(), 3),
                                coverage_se=round(cov.std(ddof=1) / np.sqrt(len(cov)), 3),
                                median_width=round(float(np.median(wid[np.isfinite(wid)])), 1),
                                frac_inf=round(float(np.mean([x["frac_inf"] for x in r])), 3)))

    with open(RAW / "results_real.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    with open(SUMMARY / "summary_real.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    for s in summary:
        print(s)

    labels = {"split": "Split conformal", "weighted_oracle": "Weighted (true ratio)",
              "weighted_logistic": "Weighted (logistic ratio)"}
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name, colour in [("split", "#c0392b"), ("weighted_oracle", "#2471a3"),
                         ("weighted_logistic", "#d68910")]:
        s = [x for x in summary if x["method"] == name]
        ax.errorbar([x["beta"] for x in s], [x["coverage"] for x in s],
                    yerr=[2 * x["coverage_se"] for x in s], marker="o",
                    capsize=3, label=labels[name], color=colour)
    ax.axhline(1 - ALPHA, ls="--", color="black", lw=1)
    ax.set_xlabel("Shift strength beta (test sampled with weight exp(beta * BMI))")
    ax.set_ylabel("Test coverage")
    ax.set_title("Diabetes data: coverage under a BMI shift")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "coverage_real.png", dpi=150)


if __name__ == "__main__":
    main()
