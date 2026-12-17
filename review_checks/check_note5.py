"""Note 5: does the north/south result show a changed price relation, or lack of overlap / model extrapolation?
Original design: model uses all 8 inputs incl. latitude/longitude; only the RATIO drops them.
New arms (fixed seeds [903,rep], 30 reps, n_cal=1000, 1000 test points, test = north only):
  M1 original south->north, model WITH location        (reproduces report: split ~0.66)
  M2 south->north, model WITHOUT location, ratio without location
  O1 overlap design: model trained on a random mix, calibration = random mix of whole state,
     test = north only. y|x is the same function by construction when location is in x.
     ratio on all inputs (valid by theory)
  O2 same, ratio WITHOUT location (covariate-shift assumption violated if y|x_noloc differs by region)
  O3 same but model without location, ratio without location
  O4 same but model without location, ratio with all inputs
Writes only to review_checks/out."""
import csv, sys
from pathlib import Path
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from experiment import ALPHA, split_quantile, weighted_quantiles
from experiment_california import ratio_fit, LATITUDE, LONGITUDE

REPS, NCAL, NTEST, NTRAIN = 30, 1000, 1000, 5000
x, y = fetch_california_housing(return_X_y=True)
south = np.where(x[:, LATITUDE] < 36.0)[0]; north = np.where(x[:, LATITUDE] >= 36.0)[0]
allc = list(range(x.shape[1])); noloc = [i for i in allc if i not in (LATITUDE, LONGITUDE)]
print("pool sizes south", len(south), "north", len(north))

def one(cols_model, tr, ca, te, cols_ratio, seed):
    m = HistGradientBoostingRegressor(max_iter=200, random_state=seed).fit(x[tr][:, cols_model], y[tr])
    s = np.abs(y[ca] - m.predict(x[ca][:, cols_model]))
    err = np.abs(y[te] - m.predict(x[te][:, cols_model]))
    sp = np.mean(err <= split_quantile(s, ALPHA))
    w = ratio_fit(x[ca][:, cols_ratio], x[te][:, cols_ratio])
    q = weighted_quantiles(s, w(x[ca][:, cols_ratio]), w(x[te][:, cols_ratio]), ALPHA)
    return sp, np.mean(err <= q), np.mean(~np.isfinite(q))

arms = {k: [] for k in ["M1", "M2", "O1", "O2", "O3", "O4"]}
for rep in range(REPS):
    rng = np.random.default_rng([903, rep])
    # south -> north
    src = rng.permutation(south); tr, ca = src[:NTRAIN], src[NTRAIN:NTRAIN + NCAL]
    te = rng.choice(north, NTEST, replace=False)
    arms["M1"].append(one(allc, tr, ca, te, noloc, rep))
    arms["M2"].append(one(noloc, tr, ca, te, noloc, rep))
    # overlap design: calibration drawn from the whole state, test = north only (disjoint indices)
    perm = rng.permutation(len(y))
    te = rng.choice(np.setdiff1d(north, perm[:NTRAIN + NCAL]), NTEST, replace=False)
    tr, ca = perm[:NTRAIN], perm[NTRAIN:NTRAIN + NCAL]
    arms["O1"].append(one(allc, tr, ca, te, allc, rep))
    arms["O2"].append(one(allc, tr, ca, te, noloc, rep))
    arms["O3"].append(one(noloc, tr, ca, te, noloc, rep))
    arms["O4"].append(one(noloc, tr, ca, te, allc, rep))
out = [("arm", "split_cov", "weighted_cov", "weighted_se", "frac_inf")]
for k, v in arms.items():
    a = np.array(v)
    out.append((k, round(a[:, 0].mean(), 4), round(a[:, 1].mean(), 4),
                round(a[:, 1].std(ddof=1) / np.sqrt(REPS), 4), round(a[:, 2].mean(), 4)))
for o in out: print(*o, sep=" | ")
with open(Path(__file__).parent / "out" / "note5_regions.csv", "w", newline="") as f:
    csv.writer(f).writerows(out)
