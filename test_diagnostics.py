import numpy as np

from diagnostics import (effective_sample_size, effective_sample_size_from_test, infinite_share,
                         required_calibration_size, shift_report)
from experiment import weighted_quantiles


def test_ess_bounds():
    assert effective_sample_size(np.ones(50)) == 50
    assert effective_sample_size(np.r_[1.0, np.zeros(49)]) == 1


def test_report_flags():
    rng = np.random.default_rng(1)
    cal = rng.standard_normal((800, 3))
    same = shift_report(cal, rng.standard_normal((800, 3)))
    assert not same["shift_detected"] and not same["warnings"]
    spread = shift_report(cal, rng.standard_normal((800, 3)) * np.r_[2.0, 1.0, 1.0])
    assert spread["ratio_model"] == "boosted"
    assert any("misspecified" in w for w in spread["warnings"])


def test_predicted_infinite_share_matches_weighted_conformal():
    rng = np.random.default_rng(2)
    w_cal, w_test = rng.lognormal(0, 2, 300), rng.lognormal(2, 2, 500)
    q = weighted_quantiles(rng.random(300), w_cal, w_test, 0.1)
    assert infinite_share(w_cal, w_test, 0.1) == np.mean(np.isinf(q))


def test_required_n_reaches_the_target():
    rng = np.random.default_rng(3)
    w_cal, w_test = rng.lognormal(0, 1, 20000), rng.lognormal(1, 1, 20000)
    n = required_calibration_size(w_cal, w_test, 0.1, max_infinite=0.01)
    assert abs(np.mean(w_test > n * 0.1 / 0.9 * w_cal.mean()) - 0.01) < 0.002


def test_test_side_ess_is_less_optimistic():
    rng = np.random.default_rng(4)
    ratio = lambda x: np.exp(2 * x - 2)          # N(2,1) over N(0,1)
    w_cal, w_test = ratio(rng.standard_normal(1000)), ratio(rng.standard_normal(1000) + 2)
    assert effective_sample_size_from_test(w_cal, w_test) < effective_sample_size(w_cal)


def test_report_has_new_fields():
    rng = np.random.default_rng(5)
    r = shift_report(rng.standard_normal((500, 3)),
                     rng.standard_normal((500, 3)) + np.array([2.0, 0, 0]))
    assert 0 < r["predicted_infinite_share"] < 1
    assert r["n_cal_for_1pct_infinite"] > 500
    assert any("infinite" in w for w in r["warnings"])
