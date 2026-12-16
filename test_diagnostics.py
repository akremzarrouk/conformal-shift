import numpy as np

from diagnostics import effective_sample_size, shift_report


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
