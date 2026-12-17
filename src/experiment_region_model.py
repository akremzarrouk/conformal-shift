"""
Does the California north/south failure show a changed price relation, or a
model that extrapolates in location?

experiment_california.py part B trains the model on ALL eight inputs, including
latitude and longitude, and only drops location from the density-ratio model.
A tree model trained on the south has never seen latitude above 36, so it may
simply extrapolate badly. Here the model itself is fitted with and without
location, with the same seeds and splits as that experiment.

Run:  python experiment_region_model.py   (a few minutes)
Out:  results/raw/results_region_model.csv, results/summary/summary_region_model.csv
"""

import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingRegressor

from experiment import RAW, SUMMARY
from experiment import ALPHA, split_quantile, weighted_quantiles
from experiment_california import ratio_fit, LATITUDE, LONGITUDE, N_TRAIN, N_TEST
from experiment_families import write_csv

REPS = 50
N_CAL = 1000


def main():
    x, y = fetch_california_housing(return_X_y=True)
    south = np.where(x[:, LATITUDE] < 36.0)[0]
    north = np.where(x[:, LATITUDE] >= 36.0)[0]
    all_cols = list(range(x.shape[1]))
    no_geo = [i for i in all_cols if i not in (LATITUDE, LONGITUDE)]
    rows = []
    for setting, source, target in [("south_to_north", south, north),
                                    ("north_to_south", north, south)]:
        for rep in range(REPS):
            rng = np.random.default_rng([32, rep])       # same draws as experiment_california.py
            src = rng.permutation(source)
            tr, ca = src[:N_TRAIN], src[N_TRAIN:N_TRAIN + N_CAL]
            rest = np.setdiff1d(target, np.r_[tr, ca])
            te = rng.choice(rest, size=N_TEST, replace=False)
            for model_name, cols in [("model_with_location", all_cols),
                                     ("model_without_location", no_geo)]:
                model = HistGradientBoostingRegressor(max_iter=200, random_state=rep)
                model.fit(x[tr][:, cols], y[tr])
                s = np.abs(y[ca] - model.predict(x[ca][:, cols]))
                err = np.abs(y[te] - model.predict(x[te][:, cols]))
                w = ratio_fit(x[ca][:, no_geo], x[te][:, no_geo])
                q = weighted_quantiles(s, w(x[ca][:, no_geo]), w(x[te][:, no_geo]), ALPHA)
                for method, qq in [("split", np.full(N_TEST, split_quantile(s, ALPHA))),
                                   ("weighted_without_location", q)]:
                    rows.append(dict(setting=setting, model=model_name, method=method, rep=rep,
                                     coverage=float(np.mean(err <= qq)),
                                     frac_inf=float(np.mean(~np.isfinite(qq))),
                                     median_abs_error=float(np.median(err))))
    write_csv(RAW / "results_region_model.csv", rows)

    summary = []
    for setting in ("south_to_north", "north_to_south"):
        for model_name in ("model_with_location", "model_without_location"):
            for method in ("split", "weighted_without_location"):
                r = [v for v in rows if v["setting"] == setting and v["model"] == model_name
                     and v["method"] == method]
                c = np.array([v["coverage"] for v in r])
                summary.append(dict(
                    setting=setting, model=model_name, method=method,
                    coverage=round(float(c.mean()), 4),
                    coverage_se=round(float(c.std(ddof=1) / np.sqrt(len(c))), 4),
                    frac_inf=round(float(np.mean([v["frac_inf"] for v in r])), 4),
                    median_abs_error=round(float(np.mean([v["median_abs_error"] for v in r])), 4)))
    write_csv(SUMMARY / "summary_region_model.csv", summary)
    for s in summary:
        print(*s.values(), sep=" | ")


if __name__ == "__main__":
    main()
