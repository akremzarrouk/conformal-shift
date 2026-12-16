"""
Pre-flight checks before trusting weighted conformal intervals.

    from diagnostics import shift_report
    print(shift_report(x_cal, x_test))

Three questions, answered from the inputs alone (no labels needed):
1. Is there a shift at all?  A classifier tries to tell calibration inputs
   from test inputs; cross-validated AUC near 0.5 means no detectable shift.
2. Is a linear ratio model enough?  If a boosted classifier separates the two
   sets clearly better than logistic regression, the linear ratio is
   misspecified (the failure shown in experiment_misspecified.py).
3. Is there enough calibration data?  Kish's effective sample size of the
   importance weights; below about 75 to 100, many intervals will be infinite
   (experiment_calsize.py).

Caveat: under strong shift, classifiers flatten extreme ratios, so the
estimated effective sample size is optimistic. In the demo, a mean shift of
2.0 with 1,000 calibration points gives an estimate of about 74, while the
true value is about 1000 x exp(-4) = 18. Treat a low value as a firm warning
and a high value as an upper bound.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score

ESS_WARN = 100


def _cv_proba(clf, x, label):
    return cross_val_predict(clf, x, label, cv=5, method="predict_proba")[:, 1]


def effective_sample_size(w: np.ndarray) -> float:
    """Kish's effective sample size: (sum w)^2 / sum w^2."""
    w = np.asarray(w, dtype=float)
    return float(w.sum() ** 2 / np.sum(w ** 2))


def shift_report(x_cal: np.ndarray, x_test: np.ndarray, seed: int = 0) -> dict:
    x = np.vstack([x_cal, x_test])
    label = np.r_[np.zeros(len(x_cal)), np.ones(len(x_test))]
    p_lin = _cv_proba(LogisticRegression(max_iter=1000), x, label)
    p_gbm = _cv_proba(HistGradientBoostingClassifier(max_iter=200, random_state=seed), x, label)
    auc_lin = roc_auc_score(label, p_lin)
    auc_gbm = roc_auc_score(label, p_gbm)

    # weights for calibration points from the better classifier (out-of-fold)
    best = p_gbm if auc_gbm > auc_lin + 0.02 else p_lin
    pc = np.clip(best[: len(x_cal)], 1e-6, 1 - 1e-6)
    w = pc / (1 - pc) * (len(x_cal) / len(x_test))
    ess = effective_sample_size(w)

    warnings = []
    shifted = max(auc_lin, auc_gbm) > 0.55
    if shifted and auc_gbm > auc_lin + 0.05:
        warnings.append("Linear ratio model looks misspecified: use a flexible classifier "
                        f"(AUC {auc_lin:.2f} linear vs {auc_gbm:.2f} boosted).")
    if shifted and ess < ESS_WARN:
        warnings.append(f"Effective calibration size is only {ess:.0f}: expect many infinite "
                        "intervals; collect calibration data closer to the test inputs.")
    return {
        "shift_detected": bool(shifted),
        "auc_linear": round(float(auc_lin), 3),
        "auc_boosted": round(float(auc_gbm), 3),
        "ratio_model": "boosted" if best is p_gbm else "linear",
        "effective_sample_size": round(ess, 1),
        "n_cal": len(x_cal),
        "warnings": warnings,
    }


if __name__ == "__main__":
    # Demo on the three situations studied in this project.
    rng = np.random.default_rng(0)
    d = 5
    cal = rng.standard_normal((1000, d))
    cases = {
        "no shift": rng.standard_normal((1000, d)),
        "mean shift 1.0": rng.standard_normal((1000, d)) + np.eye(d)[0] * 1.0,
        "mean shift 2.0": rng.standard_normal((1000, d)) + np.eye(d)[0] * 2.0,
        "spread x2 (linear ratio fails)": rng.standard_normal((1000, d)) * np.r_[2.0, np.ones(d - 1)],
    }
    for name, test in cases.items():
        r = shift_report(cal, test)
        print(f"{name:32s} AUC lin {r['auc_linear']:.2f} gbm {r['auc_boosted']:.2f}  "
              f"ESS {r['effective_sample_size']:7.1f}  ratio={r['ratio_model']}")
        for w in r["warnings"]:
            print("    !", w)
