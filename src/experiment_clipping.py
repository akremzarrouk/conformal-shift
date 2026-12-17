"""
Ratio clipping: fewer infinite intervals, at what price in coverage?

Weights (calibration and test) are capped at a quantile of the calibration
weights. Clipping changes the distribution that weighted conformal targets, so
the finite-sample guarantee is lost. Overall coverage can hide where the loss
falls, so coverage is also reported on the "hard" test points: those whose
interval is infinite without clipping.

Settings:
    mean shift 2.0, true ratio, n = 200 and 1000
    variance shift s = 2.0, true ratio, n = 1000
    California income tilt beta = 1.5, misspecified logistic ratio, n = 1000

Run:  python experiment_clipping.py     (a few minutes)
Out:  results/raw, results/summary, figures: results_clipping.csv, summary_clipping.csv, clipping.png
"""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingRegressor

from experiment import FIGURES, RAW, SUMMARY
from experiment import ALPHA, DIM, N_TRAIN, weighted_quantiles
from experiment_california import ratio_fit
from experiment_families import draw_test, outcome, ratio, write_csv

CLIPS = ["none", 0.999, 0.995, 0.99, 0.95, 0.90, 0.50]
REPS = 100
REPS_REAL = 50
N_TEST = 1000
SYNTHETIC = [("mean shift 2, n=200", "mean1d", 2.0, 200),
             ("mean shift 2, n=1000", "mean1d", 2.0, 1000),
             ("variance s=2, n=1000", "variance", 2.0, 1000)]
REAL = "California, misspecified ratio, n=1000"


def clip_rows(rows, setting, rep, s_cal, err, w_cal, w_test):
    hard = None
    for clip in CLIPS:
        cap = np.inf if clip == "none" else np.quantile(w_cal, clip)
        q = weighted_quantiles(s_cal, np.minimum(w_cal, cap), np.minimum(w_test, cap), ALPHA)
        if hard is None:
            hard = ~np.isfinite(q)          # "none" comes first
        finite = q[np.isfinite(q)]
        rows.append(dict(
            setting=setting, clip=clip, rep=rep,
            coverage=float(np.mean(err <= q)),
            frac_inf=float(np.mean(~np.isfinite(q))),
            coverage_hard=float(np.mean(err[hard] <= q[hard])) if hard.any() else "",
            frac_hard=float(np.mean(hard)),
            median_width=float(2 * np.median(finite)) if finite.size else ""))


def synthetic(rows):
    for rep in range(REPS):
        rng = np.random.default_rng([41, rep])
        x_tr = rng.standard_normal((N_TRAIN, DIM))
        model = HistGradientBoostingRegressor(max_iter=200, random_state=rep)
        model.fit(x_tr, outcome(x_tr, rng))
        for setting, family, a, n in SYNTHETIC:
            x_ca = rng.standard_normal((n, DIM))
            s_cal = np.abs(outcome(x_ca, rng) - model.predict(x_ca))
            x_te = draw_test(family, a, N_TEST, rng)
            err = np.abs(outcome(x_te, rng) - model.predict(x_te))
            clip_rows(rows, setting, rep, s_cal, err,
                      ratio(family, a, x_ca), ratio(family, a, x_te))


def california(rows):
    data = fetch_california_housing()
    x, y = data.data, data.target
    z = np.clip((x[:, 0] - x[:, 0].mean()) / x[:, 0].std(), -3, 3)
    for rep in range(REPS_REAL):
        # same seeds and splits as experiment_california.py, part A
        rng = np.random.default_rng([31, rep])
        perm = rng.permutation(len(y))
        tr, ca, po = np.split(perm, [N_TRAIN, N_TRAIN + 5000])
        model = HistGradientBoostingRegressor(max_iter=200, random_state=rep).fit(x[tr], y[tr])
        p = np.exp(1.5 * z[po])
        te = rng.choice(po, size=N_TEST, replace=True, p=p / p.sum())
        c = ca[:1000]
        w = ratio_fit(x[c], x[te])
        clip_rows(rows, REAL, rep, np.abs(y[c] - model.predict(x[c])),
                  np.abs(y[te] - model.predict(x[te])), w(x[c]), w(x[te]))


def main():
    rows = []
    synthetic(rows)
    california(rows)
    write_csv(RAW / "results_clipping.csv", rows)

    settings = [s[0] for s in SYNTHETIC] + [REAL]
    summary = []
    for setting in settings:
        for clip in CLIPS:
            r = [v for v in rows if v["setting"] == setting and v["clip"] == clip]
            cov = np.array([v["coverage"] for v in r])
            hard = [v["coverage_hard"] for v in r if v["coverage_hard"] != ""]
            widths = [v["median_width"] for v in r if v["median_width"] != ""]
            summary.append(dict(
                setting=setting, clip=clip, coverage=round(float(cov.mean()), 4),
                coverage_se=round(float(cov.std(ddof=1) / np.sqrt(len(cov))), 4),
                frac_inf=round(float(np.mean([v["frac_inf"] for v in r])), 4),
                coverage_hard=round(float(np.mean(hard)), 4) if hard else "",
                frac_hard=round(float(np.mean([v["frac_hard"] for v in r])), 4),
                median_width=round(float(np.median(widths)), 3) if widths else ""))
    write_csv(SUMMARY / "summary_clipping.csv", summary)
    for s in summary:
        print(*s.values(), sep=" | ")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    for setting, colour in zip(settings, ["#c0392b", "#2471a3", "#d68910", "#229954"]):
        r = [s for s in summary if s["setting"] == setting]
        xs = range(len(CLIPS))
        axes[0].plot(xs, [s["coverage"] for s in r], marker="o", color=colour, label=setting)
        axes[1].plot(xs, [100 * s["frac_inf"] for s in r], marker="o", color=colour)
    axes[0].axhline(1 - ALPHA, color="black", ls="--", lw=1)
    axes[0].set_ylabel("Test coverage")
    axes[1].set_ylabel("Infinite intervals (%)")
    for ax in axes:
        ax.set_xticks(range(len(CLIPS)), [str(c) for c in CLIPS])
        ax.set_xlabel("Weights capped at this calibration quantile")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "clipping.png", dpi=150)


if __name__ == "__main__":
    main()
