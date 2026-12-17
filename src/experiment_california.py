"""
California housing (20,640 census blocks, target = median house value).

Part A, controlled shift: test blocks are resampled from a held-out pool with
probability proportional to exp(beta * z), z = standardised median income
(clipped to [-3, 3]). Only the inputs decide who is picked, so this is pure
covariate shift on real data. It also checks planning: from a pilot of 200
calibration inputs, can we predict the infinite share at larger sizes?

Part B, natural shift: train and calibrate on one part of the state, test on
the other (split at latitude 36). Nothing guarantees that the relation between
inputs and price is the same in both parts, so this is NOT pure covariate
shift. A random split is the reference.

Two linear logistic ratios are compared in part A. "weighted_logistic" sees
all raw inputs, so its log ratio keeps growing with income, while the true one
stops growing at 3 standard deviations. "weighted_logistic_capped" sees only
the capped income and is correctly specified.

Data is downloaded once by scikit-learn. This is not a time split: the dataset
has no dates.

Run:  python experiment_california.py     (several minutes)
Out:  results/raw, results/summary, figures: results_california.csv, summary_california.csv
"""

import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiment import FIGURES, RAW, SUMMARY
from experiment import ALPHA, split_quantile, weighted_quantiles
from experiment_families import write_csv

REPS = 50
N_TRAIN = 5000
N_TEST = 1000
CAL_SIZES = [200, 1000, 5000]
BETAS = [0.0, 0.5, 1.0, 1.5]
PILOT = 200
INCOME, LATITUDE, LONGITUDE = 0, 6, 7


def ratio_fit(x_cal, x_test):
    """Linear logistic ratio on standardised inputs; returns a function x -> w."""
    x = np.vstack([x_cal, x_test])
    label = np.r_[np.zeros(len(x_cal)), np.ones(len(x_test))]
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(x, label)

    def w(x_eval):
        p = np.clip(clf.predict_proba(x_eval)[:, 1], 1e-6, 1 - 1e-6)
        return p / (1 - p) * (len(x_cal) / len(x_test))

    return w


def evaluate(rows, part, setting, n, rep, method, q, err, pred="", w_cal=None):
    finite = q[np.isfinite(q)]
    rows.append(dict(part=part, setting=setting, n_cal=n, rep=rep, method=method,
                     coverage=float(np.mean(err <= q)),
                     frac_inf=float(np.mean(~np.isfinite(q))),
                     median_width=float(2 * np.median(finite)) if finite.size else "",
                     pred_inf_from_pilot=pred,
                     top_weight_share="" if w_cal is None else float(w_cal.max() / w_cal.sum())))


def controlled(x, y, rows):
    z = np.clip((x[:, INCOME] - x[:, INCOME].mean()) / x[:, INCOME].std(), -3, 3)
    for rep in range(REPS):
        rng = np.random.default_rng([31, rep])
        perm = rng.permutation(len(y))
        tr, ca, po = np.split(perm, [N_TRAIN, N_TRAIN + max(CAL_SIZES)])
        model = HistGradientBoostingRegressor(max_iter=200, random_state=rep).fit(x[tr], y[tr])
        for beta in BETAS:
            p = np.exp(beta * z[po])
            te = rng.choice(po, size=N_TEST, replace=True, p=p / p.sum())
            err = np.abs(y[te] - model.predict(x[te]))
            pilot = ratio_fit(x[ca[:PILOT]], x[te])
            pilot_cal, pilot_te = pilot(x[ca[:PILOT]]), pilot(x[te])
            for n in CAL_SIZES:
                c = ca[:n]
                s = np.abs(y[c] - model.predict(x[c]))
                q = np.full(N_TEST, split_quantile(s, ALPHA))
                evaluate(rows, "tilt", beta, n, rep, "split", q, err)
                q = weighted_quantiles(s, np.exp(beta * z[c]), np.exp(beta * z[te]), ALPHA)
                evaluate(rows, "tilt", beta, n, rep, "weighted_true", q, err)
                w = ratio_fit(x[c], x[te])
                q = weighted_quantiles(s, w(x[c]), w(x[te]), ALPHA)
                # planning estimate made before collecting n points
                pred = float(np.mean(pilot_te > n * ALPHA / (1 - ALPHA) * pilot_cal.mean()))
                evaluate(rows, "tilt", beta, n, rep, "weighted_logistic", q, err, pred, w(x[c]))
                # same classifier, but given the capped income that the truth uses
                w = ratio_fit(z[c][:, None], z[te][:, None])
                w_c = w(z[c][:, None])
                q = weighted_quantiles(s, w_c, w(z[te][:, None]), ALPHA)
                evaluate(rows, "tilt", beta, n, rep, "weighted_logistic_capped", q, err, w_cal=w_c)


def regional(x, y, rows):
    south = np.where(x[:, LATITUDE] < 36.0)[0]
    north = np.where(x[:, LATITUDE] >= 36.0)[0]
    both = np.arange(len(y))
    no_geo = [i for i in range(x.shape[1]) if i not in (LATITUDE, LONGITUDE)]
    n = 1000
    for setting, source, target in [("random_split", both, both),
                                    ("south_to_north", south, north),
                                    ("north_to_south", north, south)]:
        for rep in range(REPS):
            rng = np.random.default_rng([32, rep])
            src = rng.permutation(source)
            tr, ca = src[:N_TRAIN], src[N_TRAIN:N_TRAIN + n]
            rest = np.setdiff1d(target, np.r_[tr, ca])
            te = rng.choice(rest, size=N_TEST, replace=False)
            model = HistGradientBoostingRegressor(max_iter=200, random_state=rep).fit(x[tr], y[tr])
            s = np.abs(y[ca] - model.predict(x[ca]))
            err = np.abs(y[te] - model.predict(x[te]))
            evaluate(rows, "region", setting, n, rep, "split",
                     np.full(N_TEST, split_quantile(s, ALPHA)), err)
            for name, cols in [("weighted_all_inputs", list(range(x.shape[1]))),
                               ("weighted_without_location", no_geo)]:
                w = ratio_fit(x[ca][:, cols], x[te][:, cols])
                q = weighted_quantiles(s, w(x[ca][:, cols]), w(x[te][:, cols]), ALPHA)
                evaluate(rows, "region", setting, n, rep, name, q, err)


def main():
    data = fetch_california_housing()
    x, y = data.data, data.target
    z = (x[:, INCOME] - x[:, INCOME].mean()) / x[:, INCOME].std()
    write_csv(SUMMARY / "summary_california_income.csv",
              [dict(share_above_3sd=round(float(np.mean(z > 3)), 4), max_sd=round(float(z.max()), 2))])
    rows = []
    controlled(x, y, rows)
    regional(x, y, rows)
    write_csv(RAW / "results_california.csv", rows)

    summary = []
    keys = dict.fromkeys((r["part"], r["setting"], r["n_cal"], r["method"]) for r in rows)
    for part, setting, n, method in keys:
        r = [v for v in rows if (v["part"], v["setting"], v["n_cal"], v["method"])
             == (part, setting, n, method)]
        cov = np.array([v["coverage"] for v in r])
        widths = [v["median_width"] for v in r if v["median_width"] != ""]
        preds = [v["pred_inf_from_pilot"] for v in r if v["pred_inf_from_pilot"] != ""]
        tops = [v["top_weight_share"] for v in r if v["top_weight_share"] != ""]
        summary.append(dict(
            part=part, setting=setting, n_cal=n, method=method,
            coverage=round(float(cov.mean()), 4),
            coverage_se=round(float(cov.std(ddof=1) / np.sqrt(len(cov))), 4),
            frac_inf=round(float(np.mean([v["frac_inf"] for v in r])), 4),
            pred_inf_from_pilot=round(float(np.mean(preds)), 4) if preds else "",
            median_width=round(float(np.median(widths)), 3) if widths else "",
            top_weight_share=round(float(np.mean(tops)), 3) if tops else ""))
    write_csv(SUMMARY / "summary_california.csv", summary)
    for s in summary:
        print(*s.values())


if __name__ == "__main__":
    main()
