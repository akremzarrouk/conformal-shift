"""
Does the effective-sample-size rule of thumb survive other shift families?

Version 0.1 rule: infinite intervals fall below about 1.5% once the effective
calibration size n * exp(-shift^2) reaches 75 to 100. It was checked on a
Gaussian mean shift only.

Here four families are matched on the SAME theoretical effective size
n / E_test[w] (w is the normalised density ratio), so the rule predicts the
same behaviour for all of them:

    mean1d    test x0 ~ N(mu, 1)
    meand     same mean-shift length, spread over all 5 inputs
    variance  test x0 ~ N(0, s^2) with s < sqrt(2), otherwise E_test[w] = inf
    truncate  test x0 ~ N(0, 1) restricted to x0 > c (bounded weights)

Exact condition, from the definition of the weighted quantile: the interval at
a test point x is infinite iff w(x) > alpha / (1 - alpha) * sum_i w(x_i).
Replacing the sum by its mean, n, gives a closed-form prediction
P_test(w(X) > n * alpha / (1 - alpha)) which is also logged.

True ratios are used, so any difference is due to the family, not estimation.

Run:  python experiment_families.py     (a few minutes)
Out:  results/raw, results/summary, figures: results_families.csv, summary_families.csv, families.png
"""

import csv

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor

from experiment import FIGURES, RAW, SUMMARY
from experiment import ALPHA, DIM, N_TRAIN, split_quantile, true_function, weighted_quantiles

REPS = 100
N_TEST = 1000
CAL_SIZES = [200, 1000, 5000]
ESS_TARGETS = [25, 50, 100, 200]
FAMILIES = ["mean1d", "meand", "variance", "truncate"]
WIDE_SPREADS = [2.0, 2.5]  # theoretical effective size is zero here


def family_param(family, frac):
    """Shift parameter giving theoretical effective fraction n_eff / n = frac."""
    if family in ("mean1d", "meand"):
        return float(np.sqrt(-np.log(frac)))          # E_test[w] = exp(mu^2)
    if family == "variance":
        # E_test[w] = 1 / (s * sqrt(2 - s^2)) for s < sqrt(2)
        return float(np.sqrt(1.0 + np.sqrt(1.0 - frac ** 2)))
    return float(norm.ppf(1.0 - frac))                # truncate: E_test[w] = 1/p


def draw_test(family, a, n, rng):
    x = rng.standard_normal((n, DIM))
    if family == "mean1d":
        x[:, 0] += a
    elif family == "meand":
        x += a / np.sqrt(DIM)
    elif family == "variance":
        x[:, 0] *= a
    else:
        lo = norm.cdf(a)
        x[:, 0] = norm.ppf(lo + (1.0 - lo) * rng.random(n))
    return x


def ratio(family, a, x):
    if family == "mean1d":
        return np.exp(a * x[:, 0] - 0.5 * a * a)
    if family == "meand":
        return np.exp(a * x.sum(axis=1) / np.sqrt(DIM) - 0.5 * a * a)
    if family == "variance":
        return np.exp(0.5 * x[:, 0] ** 2 * (1.0 - 1.0 / a ** 2)) / a
    return np.where(x[:, 0] > a, 1.0 / norm.sf(a), 0.0)


def predicted_inf(family, a, n):
    t = n * ALPHA / (1 - ALPHA)
    if family in ("mean1d", "meand"):
        return float(norm.cdf((0.5 * a * a - np.log(t)) / a))
    if family == "variance":
        r2 = 2.0 * np.log(t * a) / (1.0 - 1.0 / a ** 2)
        return float(2.0 * norm.sf(np.sqrt(r2) / a))
    return float(1.0 / norm.sf(a) > t)


def outcome(x, rng):
    return true_function(x) + (0.3 + 0.4 * np.abs(x[:, 0])) * rng.standard_normal(len(x))


def scenarios():
    for n in CAL_SIZES:
        for fam in FAMILIES:
            for ess in ESS_TARGETS:
                if ess < n:
                    yield fam, n, ess, family_param(fam, ess / n)
        for s in WIDE_SPREADS:
            yield "variance", n, 0, s


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    rows = []
    todo = list(scenarios())
    for rep in range(REPS):
        rng = np.random.default_rng([11, rep])
        x_tr = rng.standard_normal((N_TRAIN, DIM))
        model = HistGradientBoostingRegressor(max_iter=200, random_state=rep)
        model.fit(x_tr, outcome(x_tr, rng))
        cal = {}
        for n in CAL_SIZES:
            x = rng.standard_normal((n, DIM))
            cal[n] = (x, np.abs(outcome(x, rng) - model.predict(x)))
        for k, (fam, n, ess, a) in enumerate(todo):
            r = np.random.default_rng([12, rep, k])
            x_cal, s_cal = cal[n]
            x_te = draw_test(fam, a, N_TEST, r)
            err = np.abs(outcome(x_te, r) - model.predict(x_te))
            w_cal, w_te = ratio(fam, a, x_cal), ratio(fam, a, x_te)
            q = weighted_quantiles(s_cal, w_cal, w_te, ALPHA)
            total = w_cal.sum()
            rows.append(dict(
                family=fam, n_cal=n, ess_theory=ess, param=round(a, 4), rep=rep,
                coverage=float(np.mean(err <= q)),
                coverage_split=float(np.mean(err <= split_quantile(s_cal, ALPHA))),
                frac_inf=float(np.mean(~np.isfinite(q))),
                pred_inf=predicted_inf(fam, a, n),
                kish_cal=float(total ** 2 / np.sum(w_cal ** 2)) if total > 0 else 0.0,
            ))
        if (rep + 1) % 20 == 0:
            print(f"rep {rep + 1}/{REPS}")
    write_csv(RAW / "results_families.csv", rows)

    summary = []
    for fam, n, ess, a in todo:
        r = [x for x in rows if x["family"] == fam and x["n_cal"] == n
             and x["ess_theory"] == ess and x["param"] == round(a, 4)]

        def mean(key):
            return float(np.mean([x[key] for x in r]))

        cov = np.array([x["coverage"] for x in r])
        summary.append(dict(
            family=fam, n_cal=n, ess_theory=ess, param=round(a, 4),
            coverage=round(mean("coverage"), 4),
            coverage_se=round(float(cov.std(ddof=1) / np.sqrt(len(cov))), 4),
            coverage_split=round(mean("coverage_split"), 4),
            frac_inf=round(mean("frac_inf"), 4),
            pred_inf=round(mean("pred_inf"), 4),
            kish_cal_median=round(float(np.median([x["kish_cal"] for x in r])), 1),
        ))
    write_csv(SUMMARY / "summary_families.csv", summary)
    plot(summary)
    for s in summary:
        print(s)


def plot(summary):
    colours = {"mean1d": "#2471a3", "meand": "#7d3c98", "variance": "#d68910", "truncate": "#229954"}
    labels = {"mean1d": "Mean shift, one input", "meand": "Mean shift, five inputs",
              "variance": "Variance shift", "truncate": "Truncation"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    for fam in FAMILIES:
        pts = [s for s in summary if s["family"] == fam and s["n_cal"] == 1000 and s["ess_theory"]]
        style = {"mean1d": dict(marker="o", ms=9, ls="-", lw=2.5),
                 "meand": dict(marker="o", ms=5, ls="--", lw=1.5, mfc="white"),
                 "variance": dict(marker="s", ms=6, ls="-", lw=1.5),
                 "truncate": dict(marker="^", ms=6, ls="-", lw=1.5)}[fam]
        axes[0].plot([s["ess_theory"] for s in pts], [100 * s["frac_inf"] for s in pts],
                     color=colours[fam], label=labels[fam], **style)
        pts = [s for s in summary if s["family"] == fam]
        axes[1].scatter([100 * s["pred_inf"] for s in pts], [100 * s["frac_inf"] for s in pts],
                        color=colours[fam], label=labels[fam], s=22)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Theoretical effective calibration size (n = 1000)")
    axes[0].set_ylabel("Infinite intervals (%)")
    axes[0].set_title("Same effective size, different outcomes")
    axes[0].legend(fontsize=8)
    axes[1].plot([0, 25], [0, 25], color="black", lw=1, ls="--")
    axes[1].set_xlim(-0.5, 25)
    axes[1].set_ylim(-0.5, 25)
    axes[1].set_xlabel("Predicted from the weight tail (%)")
    axes[1].set_ylabel("Observed (%)")
    axes[1].set_title("The tail formula, all settings")
    fig.tight_layout()
    fig.savefig(FIGURES / "families.png", dpi=150)


if __name__ == "__main__":
    import sys
    if "--plot-only" in sys.argv:      # redraw the figure from summary_families.csv
        saved = list(csv.DictReader(open(SUMMARY / "summary_families.csv")))
        for r in saved:
            for k in ("n_cal", "ess_theory"):
                r[k] = int(r[k])
            for k in ("frac_inf", "pred_inf"):
                r[k] = float(r[k])
        plot(saved)
    else:
        main()
