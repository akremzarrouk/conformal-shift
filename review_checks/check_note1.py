"""Note 1: ESS rule. Reads summary_families.csv, derives mean-shift share at ESS 75/100,
simulates the reviewer's two-weight counterexample, checks the Markov bound 9/ESS.
Plain ASCII. Fixed seed. Writes only to review_checks/out."""
import csv, sys
from pathlib import Path
import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from experiment import weighted_quantiles

ALPHA = 0.1
rows = list(csv.DictReader(open(ROOT / "results/summary/summary_families.csv")))
print("== 1a: all settings with theoretical ESS >= 75 ==")
hi = [r for r in rows if float(r["ess_theory"]) >= 75]
for r in sorted(hi, key=lambda r: -float(r["frac_inf"]))[:6]:
    print(r["family"], r["n_cal"], r["ess_theory"], "infinite", r["frac_inf"])
print("max infinite share with ESS>=75:", max(float(r["frac_inf"]) for r in hi), "over", len(hi), "settings")
print("ESS values in the grid:", sorted({int(r['ess_theory']) for r in rows}))

print("\n== 1a (extension): closed-form mean-shift share at fixed ESS, any n ==")
def share(ess, n):
    mu = np.sqrt(np.log(n / ess)); t = n * ALPHA / (1 - ALPHA)
    return norm.cdf((0.5 * mu * mu - np.log(t)) / mu)
for ess in (75, 100):
    print("ESS", ess, {n: round(100 * share(ess, n), 2) for n in (1000, 5000, 20000, 1e5, 1e6, 1e8)})

print("\n== 1c: two-weight counterexample ==")
n = 1000; q = 0.08
W = 1.05 * n / 9; p = q / W
w0 = (1 - q) / (1 - p)           # P-mean of w equals 1: p*W + (1-p)*w0 = 1
EQw = q * W + (1 - q) * w0
print("W", round(W, 2), "p", round(p, 6), "w0", round(w0, 4), "E_P[w]", p * W + (1 - p) * w0)
print("ESS = n/E_Q[w] =", round(n / EQw, 2), "  Markov ceiling 9/ESS =", round(9 * EQw / n, 4))
rng = np.random.default_rng(2024)
# exact-condition simulation
R = 200000
K = rng.binomial(n, p, size=R)
tot = (n - K) * w0 + K * W
inf_sub = W > ALPHA / (1 - ALPHA) * tot
print("simulated infinite share (exact condition):", round(q * inf_sub.mean(), 4),
      " P(K<=1)=", round((K <= 1).mean(), 3))
# cross-check with the repo's own weighted_quantiles, 300 calibration draws, 1000 test points each
shares = []
for rep in range(300):
    r = np.random.default_rng([5, rep])
    k = r.binomial(n, p)
    w_cal = np.r_[np.full(k, W), np.full(n - k, w0)]
    s_cal = r.random(n)
    w_te = np.where(r.random(1000) < q, W, w0)
    qq = weighted_quantiles(s_cal, w_cal, w_te, ALPHA)
    shares.append(np.mean(~np.isfinite(qq)))
print("repo weighted_quantiles, 300 reps: infinite share", round(float(np.mean(shares)), 4),
      "se", round(float(np.std(shares, ddof=1) / np.sqrt(300)), 4))

print("\n== 1d: Markov ceiling 9/ESS against every families row with ESS>0 ==")
viol = [(r["family"], r["n_cal"], r["ess_theory"], r["frac_inf"]) for r in rows
        if float(r["ess_theory"]) > 0 and float(r["frac_inf"]) > 9 / float(r["ess_theory"])]
print("violations:", viol)
print("tightest ratio observed/ceiling:",
      max((float(r["frac_inf"]) / (9 / float(r["ess_theory"])), r["family"], r["n_cal"], r["ess_theory"])
          for r in rows if float(r["ess_theory"]) > 0))
print("ESS needed for the ceiling to reach 1.5%:", 9 / 0.015)
