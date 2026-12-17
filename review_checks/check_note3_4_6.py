"""Notes 3, 4, 6: read-only look at existing CSVs. Plain ASCII."""
import csv
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parent.parent / "results"
rd = lambda p: list(csv.DictReader(open(R / p)))
print("== 3a: diabetes rows (summary_real.csv; src/experiment_real.py = load_diabetes) ==")
for r in rd("summary/summary_real.csv"):
    if r["method"] != "weighted_oracle":
        cov, inf = float(r["coverage"]), float(r["frac_inf"])
        fin = (cov - inf) / (1 - inf) if inf < 1 else float("nan")
        print(r["beta"], r["method"], "cov", cov, "inf", inf, "approx finite-part cov", round(fin, 3))
print("\n== 3b: California tilt: split coverage range ==")
t = [r for r in rd("summary/summary_california.csv") if r["part"] == "tilt" and r["method"] == "split"]
print("min split coverage over tilt/n:", min(float(r["coverage"]) for r in t))
print("\n== 4: misspecified, n_cal fixed in code = 1000, 30 reps, test sd 2.0 ==")
raw = rd("raw/results_misspecified.csv")
for m in ["weighted_oracle", "weighted_boosted", "weighted_boosted_crossfit"]:
    v = np.array([float(r["share_infinite"]) for r in raw if r["test_sd_x0"] == "2.0" and r["method"] == m])
    c = np.array([float(r["coverage"]) for r in raw if r["test_sd_x0"] == "2.0" and r["method"] == m])
    print(m, "reps", len(v), "inf mean", round(v.mean(), 4), "se", round(v.std(ddof=1) / np.sqrt(len(v)), 4),
          "cov", round(c.mean(), 4))
print("\n== 6: clipping table rows ==")
for r in rd("summary/summary_clipping.csv"):
    if r["clip"] in ("none", "0.99"):
        print(r["setting"], r["clip"], "cov", r["coverage"], "inf", r["frac_inf"], "hard cov", r["coverage_hard"])
