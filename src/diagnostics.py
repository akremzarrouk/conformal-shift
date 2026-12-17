"""
Pre-flight checks before trusting weighted conformal intervals.

    from diagnostics import shift_report
    print(shift_report(x_cal, x_test))

Questions answered from the inputs alone (no labels needed):
1. Is there a shift?  A classifier tries to tell calibration inputs from test
   inputs; cross-validated AUC near 0.5 means no detectable shift.
2. Is a linear ratio model enough?  If a boosted classifier separates the two
   sets clearly better than logistic regression, it is not.
3. How many intervals will be infinite?  An interval is infinite exactly when
   the test weight exceeds alpha / (1 - alpha) times the sum of calibration
   weights, so the share follows directly from the fitted weights.
4. How many calibration points would bring that share down to 1%?
5. Does one calibration point dominate?  A sign of a bad ratio tail or of too
   little calibration data.

About the effective sample size. Kish's formula on calibration weights
(version 0.1) is optimistic when weights are heavy-tailed, even with the true
ratio, because a finite calibration set rarely contains the large weights that
drive it. The test inputs do contain them, so the estimate reported here is
n * mean_cal(w) / mean_test(w). See experiment_diagnostics.py. It is still an
estimate, and it does not by itself determine the infinite share
(experiment_families.py), so the warnings use the predicted share instead.

None of this detects a change in the relation between inputs and outcome.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

INF_WARN = 0.05        # warn above this predicted share of infinite intervals
DOMINANCE_WARN = 0.05  # warn if one calibration point holds more than this


def _cv_proba(clf, x, label):
    return cross_val_predict(clf, x, label, cv=5, method="predict_proba")[:, 1]


def effective_sample_size(w: np.ndarray) -> float:
    """Kish's effective sample size: (sum w)^2 / sum w^2."""
    w = np.asarray(w, dtype=float)
    return float(w.sum() ** 2 / np.sum(w ** 2))


def effective_sample_size_from_test(w_cal, w_test) -> float:
    """n * E_cal[w] / E_test[w], the same quantity estimated from both sides."""
    return float(len(w_cal) * np.mean(w_cal) / np.mean(w_test))


def infinite_share(w_cal, w_test, alpha: float = 0.1) -> float:
    """Share of test points whose weighted conformal interval is infinite."""
    total = np.sum(w_cal) + np.asarray(w_test, dtype=float)
    return float(np.mean(np.sum(w_cal) / total < 1 - alpha))


def required_calibration_size(w_cal, w_test, alpha: float = 0.1,
                              max_infinite: float = 0.01) -> int:
    """
    Calibration size at which about max_infinite of test points would still get
    an infinite interval, assuming the calibration weights average the same.
    Only as good as the upper tail of the fitted weights.
    """
    tail = np.quantile(w_test, 1 - max_infinite)
    return int(np.ceil((1 - alpha) / alpha * tail / np.mean(w_cal)))


def shift_report(x_cal: np.ndarray, x_test: np.ndarray, seed: int = 0,
                 alpha: float = 0.1) -> dict:
    x = np.vstack([x_cal, x_test])
    label = np.r_[np.zeros(len(x_cal)), np.ones(len(x_test))]
    linear = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    p_lin = _cv_proba(linear, x, label)
    p_gbm = _cv_proba(HistGradientBoostingClassifier(max_iter=100, max_depth=3,
                                                     random_state=seed), x, label)
    auc_lin = roc_auc_score(label, p_lin)
    auc_gbm = roc_auc_score(label, p_gbm)

    # out-of-fold weights from the better classifier
    best = p_gbm if auc_gbm > auc_lin + 0.02 else p_lin
    p = np.clip(best, 1e-6, 1 - 1e-6)
    w = p / (1 - p) * (len(x_cal) / len(x_test))
    w_cal, w_test = w[: len(x_cal)], w[len(x_cal):]

    shifted = max(auc_lin, auc_gbm) > 0.55
    share = infinite_share(w_cal, w_test, alpha)
    needed = required_calibration_size(w_cal, w_test, alpha)
    largest = float(w_cal.max() / w_cal.sum())

    warnings = []
    if shifted and auc_gbm > auc_lin + 0.05:
        warnings.append("Linear ratio model looks misspecified: use a flexible classifier "
                        f"(AUC {auc_lin:.2f} linear vs {auc_gbm:.2f} boosted).")
    if shifted and share > INF_WARN:
        warnings.append(f"About {100 * share:.0f}% of intervals will be infinite; roughly "
                        f"{needed} calibration points would bring this to 1%.")
    if shifted and largest > DOMINANCE_WARN:
        warnings.append(f"One calibration point holds {100 * largest:.0f}% of the weight: "
                        "check the ratio model in its tail before trusting coverage.")
    return {
        "shift_detected": bool(shifted),
        "auc_linear": round(float(auc_lin), 3),
        "auc_boosted": round(float(auc_gbm), 3),
        "ratio_model": "boosted" if best is p_gbm else "linear",
        "effective_sample_size": round(effective_sample_size_from_test(w_cal, w_test), 1),
        "effective_sample_size_kish": round(effective_sample_size(w_cal), 1),
        "predicted_infinite_share": round(share, 4),
        "n_cal_for_1pct_infinite": needed,
        "largest_weight_share": round(largest, 4),
        "n_cal": len(x_cal),
        "warnings": warnings,
    }


if __name__ == "__main__":
    # Demo on the situations studied in this project.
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
              f"ESS {r['effective_sample_size']:6.1f} (Kish {r['effective_sample_size_kish']:6.1f})  "
              f"inf {100 * r['predicted_infinite_share']:4.1f}%  ratio={r['ratio_model']}")
        for w in r["warnings"]:
            print("    !", w)
