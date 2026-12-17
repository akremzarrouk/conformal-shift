"""Note 7: why 93.1% (Section 3) vs 95.2% (Section 6) at mean shift 2, n=200?
Section 3 = logistic (estimated) ratio, summary.csv, 50 reps, seeds 1000*n+rep.
Section 6 = TRUE ratio, summary_clipping.csv, 100 reps, seeds [41,rep].
Here: same data-generating process, fresh seeds [901,rep] / [902,rep], 400 reps each,
true ratio and logistic ratio side by side. Writes only to review_checks/out."""
import csv, sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from experiment import (ALPHA, DIM, N_TRAIN, N_TEST, sample, oracle_ratio, estimated_ratio,
                        weighted_quantiles)
from experiment_families import draw_test, outcome, ratio

N, SHIFT, R = 200, 2.0, 400
res = {"A_true": [], "A_logit": [], "B_true": [], "B_logit": []}
inf = {k: [] for k in res}
for rep in range(R):
    # scheme A: the experiment.py sampling path
    rng = np.random.default_rng([901, rep])
    x_tr, y_tr = sample(N_TRAIN, 0.0, rng)
    x_ca, y_ca = sample(N, 0.0, rng)
    m = HistGradientBoostingRegressor(max_iter=200, random_state=rep).fit(x_tr, y_tr)
    s = np.abs(y_ca - m.predict(x_ca))
    x_te, y_te = sample(N_TEST, SHIFT, rng)
    err = np.abs(y_te - m.predict(x_te))
    for name, wc, wt in [("A_true", oracle_ratio(x_ca, SHIFT), oracle_ratio(x_te, SHIFT)),
                         ("A_logit", estimated_ratio(x_ca, x_te, x_ca), estimated_ratio(x_ca, x_te, x_te))]:
        q = weighted_quantiles(s, wc, wt, ALPHA)
        res[name].append(np.mean(err <= q)); inf[name].append(np.mean(~np.isfinite(q)))
    # scheme B: the experiment_clipping.py sampling path
    rng = np.random.default_rng([902, rep])
    x_tr = rng.standard_normal((N_TRAIN, DIM))
    m = HistGradientBoostingRegressor(max_iter=200, random_state=rep).fit(x_tr, outcome(x_tr, rng))
    x_ca = rng.standard_normal((N, DIM))
    s = np.abs(outcome(x_ca, rng) - m.predict(x_ca))
    x_te = draw_test("mean1d", SHIFT, N_TEST, rng)
    err = np.abs(outcome(x_te, rng) - m.predict(x_te))
    for name, wc, wt in [("B_true", ratio("mean1d", SHIFT, x_ca), ratio("mean1d", SHIFT, x_te)),
                         ("B_logit", estimated_ratio(x_ca, x_te, x_ca), estimated_ratio(x_ca, x_te, x_te))]:
        q = weighted_quantiles(s, wc, wt, ALPHA)
        res[name].append(np.mean(err <= q)); inf[name].append(np.mean(~np.isfinite(q)))

out = [("scheme_ratio", "reps", "coverage", "se", "frac_inf")]
for k in res:
    c = np.array(res[k])
    out.append((k, R, round(c.mean(), 4), round(c.std(ddof=1) / np.sqrt(R), 4), round(np.mean(inf[k]), 4)))
for o in out: print(*o, sep=" | ")
with open(Path(__file__).parent / "out" / "note7_long_run.csv", "w", newline="") as f:
    csv.writer(f).writerows(out)
print("published: Sec3 logistic 0.9308 (se .0074, 50 reps); oracle 0.9330 (se .0076); Sec6 true 0.9515 (se .0042, 100 reps)")
d = 0.9515 - 0.9330
print("z of Sec6 true vs Sec3 oracle:", round(d / np.hypot(0.0042, 0.0076), 2))
print("z of Sec6 true vs Sec3 logistic:", round((0.9515 - 0.9308) / np.hypot(0.0042, 0.0074), 2))
