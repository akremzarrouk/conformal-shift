"""
Conformalized quantile regression (CQR) versus absolute-residual scores.

Absolute-residual intervals have one half-width for everybody. CQR (Romano,
Patterson and Candes, 2019) starts from two quantile models and calibrates the
score max(lo(x) - y, y - hi(x)), so width follows the input. Both scores use
the same weights, so their infinite intervals are identical.

Two settings:
    synthetic mean shift (noise grows with |x0|), true ratio, n = 1000
    California income tilt, true ratio, n = 1000

Run:  python experiment_cqr.py     (a few minutes)
Out:  results/raw, results/summary, figures: results_cqr.csv, summary_cqr.csv, cqr.png
"""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingRegressor

from experiment import FIGURES, RAW, SUMMARY
from experiment import ALPHA, DIM, N_TRAIN, split_quantile, weighted_quantiles
from experiment_families import draw_test, outcome, ratio, write_csv

REPS = 50
N_CAL = 1000
N_TEST = 2000
SHIFTS = [0.0, 0.5, 1.0, 1.5, 2.0]
BETAS = [0.0, 0.5, 1.0, 1.5]


def fit(x, y, seed):
    mean = HistGradientBoostingRegressor(max_iter=200, random_state=seed).fit(x, y)
    low, high = [HistGradientBoostingRegressor(loss="quantile", quantile=level,
                                               max_iter=100, random_state=seed).fit(x, y)
                 for level in (ALPHA / 2, 1 - ALPHA / 2)]
    return mean, low, high


def evaluate(rows, part, level, rep, models, x_ca, y_ca, x_te, y_te, w_ca, w_te, groups):
    mean, low, high = models
    scores = {
        "residual": (np.abs(y_ca - mean.predict(x_ca)), mean.predict(x_te), mean.predict(x_te)),
        "cqr": (np.maximum(low.predict(x_ca) - y_ca, y_ca - high.predict(x_ca)),
                low.predict(x_te), high.predict(x_te)),
    }
    for score, (s, lo, hi) in scores.items():
        for weighting in ("split", "weighted"):
            q = (np.full(len(y_te), split_quantile(s, ALPHA)) if weighting == "split"
                 else weighted_quantiles(s, w_ca, w_te, ALPHA))
            finite = np.isfinite(q)
            covered = (y_te >= lo - q) & (y_te <= hi + q)
            width = np.maximum(hi - lo + 2 * q, 0.0)
            row = dict(part=part, level=level, rep=rep, score=score, weighting=weighting,
                       coverage=float(covered.mean()),
                       frac_inf=float(np.mean(~finite)),
                       mean_width_finite=float(width[finite].mean()) if finite.any() else "")
            for name, mask in groups.items():
                row["coverage_" + name] = float(covered[mask].mean()) if mask.any() else ""
            rows.append(row)


def synthetic(rows):
    for rep in range(REPS):
        rng = np.random.default_rng([51, rep])
        x_tr = rng.standard_normal((N_TRAIN, DIM))
        models = fit(x_tr, outcome(x_tr, rng), rep)
        x_ca = rng.standard_normal((N_CAL, DIM))
        y_ca = outcome(x_ca, rng)
        for shift in SHIFTS:
            x_te = draw_test("mean1d", shift, N_TEST, rng)
            y_te = outcome(x_te, rng)
            noise = np.abs(x_te[:, 0])
            groups = {"low": noise < 1, "mid": (noise >= 1) & (noise < 2), "high": noise >= 2}
            evaluate(rows, "synthetic", shift, rep, models, x_ca, y_ca, x_te, y_te,
                     ratio("mean1d", shift, x_ca), ratio("mean1d", shift, x_te), groups)


def california(rows):
    data = fetch_california_housing()
    x, y = data.data, data.target
    z = np.clip((x[:, 0] - x[:, 0].mean()) / x[:, 0].std(), -3, 3)
    for rep in range(REPS):
        rng = np.random.default_rng([52, rep])
        perm = rng.permutation(len(y))
        tr, ca, po = np.split(perm, [5000, 5000 + N_CAL])
        models = fit(x[tr], y[tr], rep)
        for beta in BETAS:
            p = np.exp(beta * z[po])
            te = rng.choice(po, size=N_TEST, replace=True, p=p / p.sum())
            # income groups in standard deviations from the mean
            groups = {"low": z[te] < 0, "mid": (z[te] >= 0) & (z[te] < 1), "high": z[te] >= 1}
            evaluate(rows, "california", beta, rep, models, x[ca], y[ca], x[te], y[te],
                     np.exp(beta * z[ca]), np.exp(beta * z[te]), groups)


def main():
    rows = []
    synthetic(rows)
    california(rows)
    write_csv(RAW / "results_cqr.csv", rows)

    summary = []
    keys = dict.fromkeys((r["part"], r["level"], r["score"], r["weighting"]) for r in rows)
    for part, level, score, weighting in keys:
        r = [v for v in rows if (v["part"], v["level"], v["score"], v["weighting"])
             == (part, level, score, weighting)]
        out = dict(part=part, level=level, score=score, weighting=weighting)
        for key in ["coverage", "frac_inf", "mean_width_finite",
                    "coverage_low", "coverage_mid", "coverage_high"]:
            values = [v[key] for v in r if v[key] != ""]
            out[key] = round(float(np.mean(values)), 4) if values else ""
        summary.append(out)
    write_csv(SUMMARY / "summary_cqr.csv", summary)
    for s in summary:
        print(*s.values())

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    names = ["low", "mid", "high"]
    for ax, part, level, labels, title in [
            (axes[0], "synthetic", 2.0, ["|x0| < 1", "1 to 2", "> 2"], "Synthetic, shift 2"),
            (axes[1], "california", 1.0, ["below mean", "0 to 1 sd", "> 1 sd"],
             "California, income tilt 1.0")]:
        for offset, score, colour in [(-0.2, "residual", "#c0392b"), (0.2, "cqr", "#2471a3")]:
            s = next(v for v in summary if (v["part"], v["level"], v["score"], v["weighting"])
                     == (part, level, score, "weighted"))
            ax.bar(np.arange(3) + offset, [s["coverage_" + n] for n in names],
                   width=0.38, color=colour, label=score)
        ax.axhline(1 - ALPHA, color="black", ls="--", lw=1)
        ax.set_xticks(range(3), labels)
        ax.set_ylim(0.5, 1.0)
        ax.set_title(title)
    axes[0].set_ylabel("Coverage by group (weighted conformal)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "cqr.png", dpi=150)


if __name__ == "__main__":
    main()
